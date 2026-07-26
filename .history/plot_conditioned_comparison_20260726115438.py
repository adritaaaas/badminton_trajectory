import torch
import numpy as np
import matplotlib.pyplot as plt
from dataset_conditioned import ConditionedTrajectoryDataset
from train_transformer_conditioned import TrajectoryTransformer

INPUT_LEN, PRED_LEN = 20, 10

def load_model(path, include_hit_flag):
    input_dim = 114 if include_hit_flag else 113
    model = TrajectoryTransformer(input_dim=input_dim, pred_len=PRED_LEN)
    model.load_state_dict(torch.load(path))
    model.eval()
    return model

hit_labels = np.load("hit_labels_v2.npy")

ds_base = ConditionedTrajectoryDataset("final_frame_tensor_v2.pt", input_len=INPUT_LEN, pred_len=PRED_LEN, include_hit_flag=False)
ds_cond = ConditionedTrajectoryDataset("final_frame_tensor_v2.pt", input_len=INPUT_LEN, pred_len=PRED_LEN, include_hit_flag=True)

model_base = load_model("transformer_baseline.pt", include_hit_flag=False)
model_cond = load_model("transformer_conditioned.pt", include_hit_flag=True)

# Find a validation window whose prediction range contains a hit frame
train_size = int(0.8 * len(ds_base))
val_size = len(ds_base) - train_size
_, val_ds = torch.utils.data.random_split(ds_base, [train_size, val_size], generator=torch.Generator().manual_seed(42))
val_indices = val_ds.indices

chosen_idx = None
for i in val_indices:
    start = ds_base.starts[i]
    target_range = range(start + INPUT_LEN, start + INPUT_LEN + PRED_LEN)
    if any(hit_labels[f] == 1 for f in target_range if f < len(hit_labels)):
        chosen_idx = i
        break

if chosen_idx is None:
    raise RuntimeError("No hit-containing window found in validation set")

x_base, y_true = ds_base[chosen_idx]
x_cond, _ = ds_cond[chosen_idx]

with torch.no_grad():
    pred_base = model_base(x_base.unsqueeze(0)).squeeze(0).numpy()
    pred_cond = model_cond(x_cond.unsqueeze(0)).squeeze(0).numpy()

y_true = y_true.numpy()

def to_px(arr):
    arr = arr.copy()
    arr[:, 0] *= 1280.0
    arr[:, 1] *= 720.0
    return arr

y_true_px = to_px(y_true)
pred_base_px = to_px(pred_base)
pred_cond_px = to_px(pred_cond)

plt.figure(figsize=(8, 6))
plt.plot(y_true_px[:, 0], y_true_px[:, 1], 'go-', label="Ground Truth", linewidth=2)
plt.plot(pred_base_px[:, 0], pred_base_px[:, 1], 'ro--', label="Baseline (no hit signal)")
plt.plot(pred_cond_px[:, 0], pred_cond_px[:, 1], 'bo--', label="Conditioned (with hit signal)")
plt.gca().invert_yaxis()  # image coords: y increases downward
plt.xlabel("X (pixels)")
plt.ylabel("Y (pixels)")
plt.title("Predicted Shuttle Trajectory Near a Hit Event")
plt.legend()
plt.tight_layout()
plt.savefig("hit_comparison_plot.png", dpi=150)
print("Saved hit_comparison_plot.png")