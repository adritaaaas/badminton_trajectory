import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------- Load and prepare data ----------

FEATURES_PER_PLAYER = 4 + 17 * 3
FEATURES_PER_FRAME = 3 + FEATURES_PER_PLAYER * 2  # 113


def build_frame_vector(frame_entry):
    vec = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
    shuttle = frame_entry["shuttle"]
    if shuttle["x"] is not None:
        vec[0] = shuttle["x"]
        vec[1] = shuttle["y"]
    vec[2] = shuttle["visibility"]

    offset = 3
    players = frame_entry["players"]
    for i in range(2):
        if i < len(players):
            vec[offset:offset + 4] = players[i]["box"][:4]
        offset += 4
        if i < len(players) and players[i]["pose"] is not None:
            pose = np.array(players[i]["pose"], dtype=np.float32).flatten()
            vec[offset:offset + 51] = pose
        offset += 51
    return vec


class TrajectoryDataset(Dataset):
    """
    Each sample: input = past `input_len` frames (full 113-dim features)
                 target = next `pred_len` frames' shuttle (x, y) only
    """
    def __init__(self, json_path, input_len=20, pred_len=10):
        with open(json_path, "r") as f:
            data = json.load(f)
        data.sort(key=lambda e: e["frame_num"])

        frame_vectors = [build_frame_vector(e) for e in data]
        self.frame_matrix = np.stack(frame_vectors)  # (N, 113)

        # Normalize shuttle x,y by dividing by image size (assumes 1280x720 frames)
        self.frame_matrix[:, 0] /= 1280.0
        self.frame_matrix[:, 1] /= 720.0

        self.input_len = input_len
        self.pred_len = pred_len
        total_window = input_len + pred_len
        self.starts = list(range(0, len(self.frame_matrix) - total_window + 1))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        input_seq = self.frame_matrix[start : start + self.input_len]
        target_seq = self.frame_matrix[start + self.input_len : start + self.input_len + self.pred_len, 0:2]
        return torch.from_numpy(input_seq), torch.from_numpy(target_seq)


# ---------- LSTM Model ----------

class TrajectoryLSTM(nn.Module):
    def __init__(self, input_dim=113, hidden_dim=128, pred_len=10, output_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.output_dim = output_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, pred_len * output_dim)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)   # h_n: (1, batch, hidden_dim)
        h = h_n[-1]                   # (batch, hidden_dim)
        out = self.fc(h)              # (batch, pred_len * output_dim)
        return out.view(-1, self.pred_len, self.output_dim)


# ---------- Training ----------

if __name__ == "__main__":
    INPUT_LEN = 20
    PRED_LEN = 10
    BATCH_SIZE = 8
    EPOCHS = 20
    LR = 1e-3

    dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
    print(f"Total training samples: {len(dataset)}")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TrajectoryLSTM(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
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

    torch.save(model.state_dict(), "trajectory_lstm.pt")
    print("Saved trained model to trajectory_lstm.pt")