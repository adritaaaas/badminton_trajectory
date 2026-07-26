import torch
import matplotlib.pyplot as plt
from train_lstm import TrajectoryDataset, TrajectoryLSTM, FEATURES_PER_FRAME

INPUT_LEN = 20
PRED_LEN = 10

dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)

model = TrajectoryLSTM(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
model.load_state_dict(torch.load("trajectory_lstm.pt", map_location="cpu"))
model.eval()

# Pick a sample from the dataset to visualize
sample_idx = len(dataset) // 2  # middle of the video
x, y_true = dataset[sample_idx]

with torch.no_grad():
    y_pred = model(x.unsqueeze(0)).squeeze(0)  # (pred_len, 2)

# Denormalize to pixel coordinates
y_true_px = y_true.numpy().copy()
y_true_px[:, 0] *= 1280; y_true_px[:, 1] *= 720

y_pred_px = y_pred.numpy().copy()
y_pred_px[:, 0] *= 1280; y_pred_px[:, 1] *= 720

past_x = x[:, 0].numpy() * 1280
past_y = x[:, 1].numpy() * 720

plt.figure(figsize=(8, 6))
plt.plot(past_x, past_y, 'o-', color='gray', label='Past (input) trajectory')
plt.plot(y_true_px[:, 0], y_true_px[:, 1], 'o-', color='green', label='Actual future trajectory')
plt.plot(y_pred_px[:, 0], y_pred_px[:, 1], 'o--', color='red', label='Predicted future trajectory')
plt.gca().invert_yaxis()  # image coordinates: y increases downward
plt.xlabel("X (pixels)")
plt.ylabel("Y (pixels)")
plt.title("Shuttlecock Trajectory: Actual vs Predicted (LSTM)")
plt.legend()
plt.savefig("trajectory_visualization.png")
print("Saved plot to trajectory_visualization.png")
plt.show()