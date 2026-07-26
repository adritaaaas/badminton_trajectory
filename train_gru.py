import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from train_lstm import TrajectoryDataset, FEATURES_PER_FRAME

class TrajectoryGRU(nn.Module):
    def __init__(self, input_dim=113, hidden_dim=128, pred_len=10, output_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.output_dim = output_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, pred_len * output_dim)

    def forward(self, x):
        _, h_n = self.gru(x)
        h = h_n[-1]
        out = self.fc(h)
        return out.view(-1, self.pred_len, self.output_dim)


if __name__ == "__main__":
    INPUT_LEN = 20
    PRED_LEN = 10
    BATCH_SIZE = 8
    EPOCHS = 20
    LR = 1e-3

    dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TrajectoryGRU(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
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
                pred = model(x)
                val_loss += criterion(pred, y).item()

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {total_loss/len(train_loader):.6f} - Val Loss: {val_loss/len(val_loader):.6f}")

    torch.save(model.state_dict(), "trajectory_gru.pt")
    print("Saved trained model to trajectory_gru.pt")