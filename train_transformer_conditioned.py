import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset_conditioned import ConditionedTrajectoryDataset


class TrajectoryTransformer(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2, pred_len=10, output_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.output_dim = output_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, pred_len * output_dim)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        out = self.fc(x)
        return out.view(-1, self.pred_len, self.output_dim)


def train_one_model(include_hit_flag, save_path, seed=42):
    torch.manual_seed(seed)

    INPUT_LEN, PRED_LEN, BATCH_SIZE, EPOCHS, LR = 20, 10, 8, 20, 1e-3
    input_dim = 114 if include_hit_flag else 113

    dataset = ConditionedTrajectoryDataset(
        "final_frame_tensor_v2.pt", input_len=INPUT_LEN, pred_len=PRED_LEN, include_hit_flag=include_hit_flag
    )
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    model = TrajectoryTransformer(input_dim=input_dim, d_model=64, nhead=4, pred_len=PRED_LEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    label = "CONDITIONED" if include_hit_flag else "BASELINE"
    print(f"\n===== Training {label} model (input_dim={input_dim}) =====")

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

        print(f"[{label}] Epoch {epoch+1}/{EPOCHS} - Train Loss: {total_loss/len(train_loader):.6f} - Val Loss: {val_loss/len(val_loader):.6f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved {label} model to {save_path}")


if __name__ == "__main__":
    train_one_model(include_hit_flag=False, save_path="transformer_baseline.pt")
    train_one_model(include_hit_flag=True, save_path="transformer_conditioned.pt")