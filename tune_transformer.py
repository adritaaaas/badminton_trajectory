import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset_conditioned import ConditionedTrajectoryDataset
from train_transformer_conditioned import TrajectoryTransformer

INPUT_LEN, PRED_LEN, BATCH_SIZE, EPOCHS = 20, 10, 8, 15

configs = [
    {"lr": 1e-3, "d_model": 128, "nhead": 4},
    {"lr": 5e-4, "d_model": 128, "nhead": 4},
    {"lr": 1e-3, "d_model": 64,  "nhead": 4},
    {"lr": 1e-3, "d_model": 128, "nhead": 8},
]

dataset = ConditionedTrajectoryDataset("final_frame_tensor_v2.pt", input_len=INPUT_LEN, pred_len=PRED_LEN, include_hit_flag=False)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

criterion = nn.MSELoss()
results = []

for cfg in configs:
    torch.manual_seed(42)
    model = TrajectoryTransformer(input_dim=113, d_model=cfg["d_model"], nhead=cfg["nhead"], pred_len=PRED_LEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    print(f"\n===== Config: {cfg} =====")
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x, y in val_loader:
            val_loss += criterion(model(x), y).item()
    val_loss /= len(val_loader)
    print(f"Config {cfg} -> Final Val Loss: {val_loss:.6f}")
    results.append((cfg, val_loss))

print("\n===== Summary =====")
for cfg, vl in sorted(results, key=lambda r: r[1]):
    print(f"{cfg} -> Val Loss: {vl:.6f}")