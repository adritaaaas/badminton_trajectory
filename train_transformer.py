import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from train_lstm import TrajectoryDataset, FEATURES_PER_FRAME

class TrajectoryTransformer(nn.Module):
    def __init__(self, input_dim=113, d_model=128, nhead=4, num_layers=2, pred_len=10, output_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.output_dim = output_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, pred_len * output_dim)

    def forward(self, x):
        x = self.input_proj(x)          # (batch, seq, d_model)
        x = self.encoder(x)              # (batch, seq, d_model)
        x = x.mean(dim=1)                # pool across time -> (batch, d_model)
        out = self.fc(x)
        return out.view(-1, self.pred_len, self.output_dim)


if __name__ == "__main__":
    INPUT_LEN, PRED_LEN, BATCH_SIZE, EPOCHS, LR = 20, 10, 8, 20, 1e-3

    dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TrajectoryTransformer(input_dim=FEATURES_PER_FRAME, pred_len=PRED_LEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                val_loss += criterion(model(x), y).item()

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {total_loss/len(train_loader):.6f} - Val Loss: {val_loss/len(val_loader):.6f}")

    torch.save(model.state_dict(), "trajectory_transformer.pt")
    print("Saved trained model to trajectory_transformer.pt")