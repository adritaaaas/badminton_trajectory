import numpy as np
import torch
from torch.utils.data import DataLoader
from train_lstm import TrajectoryDataset, FEATURES_PER_FRAME
from train_gru import TrajectoryGRU

INPUT_LEN = 20
PRED_LEN = 10

dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
_, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

model = TrajectoryGRU(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
model.load_state_dict(torch.load("trajectory_gru.pt", map_location="cpu"))
model.eval()

all_ade, all_fde = [], []
with torch.no_grad():
    for x, y in val_loader:
        pred = model(x)
        pred_px = pred.clone(); pred_px[:, :, 0] *= 1280; pred_px[:, :, 1] *= 720
        y_px = y.clone(); y_px[:, :, 0] *= 1280; y_px[:, :, 1] *= 720
        dist = torch.sqrt(((pred_px - y_px) ** 2).sum(dim=2))
        all_ade.extend(dist.mean(dim=1).tolist())
        all_fde.extend(dist[:, -1].tolist())

print(f"GRU ADE: {np.mean(all_ade):.2f} pixels")
print(f"GRU FDE: {np.mean(all_fde):.2f} pixels")