import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

FEATURES_PER_PLAYER = 4 + 17 * 3  # box(4) + pose(17 keypoints * [x,y,visibility]) = 55
FEATURES_PER_FRAME = 3 + FEATURES_PER_PLAYER * 2  # shuttle(3) + 2 players = 113


def build_frame_vector(frame_entry):
    vec = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)

    # Shuttle: x, y, visibility
    shuttle = frame_entry["shuttle"]
    if shuttle["x"] is not None:
        vec[0] = shuttle["x"]
        vec[1] = shuttle["y"]
    vec[2] = shuttle["visibility"]

    # Players
    offset = 3
    players = frame_entry["players"]
    for i in range(2):  # always 2 player slots, zero-padded if missing
        if i < len(players):
            box = players[i]["box"][:4]
            vec[offset:offset + 4] = box
        offset += 4

        if i < len(players) and players[i]["pose"] is not None:
            pose = np.array(players[i]["pose"], dtype=np.float32).flatten()
            vec[offset:offset + 51] = pose
        offset += 51

    return vec


class BadmintonSequenceDataset(Dataset):
    def __init__(self, merged_json_path, window_size=30, stride=15):
        with open(merged_json_path, "r") as f:
            data = json.load(f)

        # Sort by frame_num to guarantee correct temporal order
        data.sort(key=lambda e: e["frame_num"])

        frame_vectors = [build_frame_vector(entry) for entry in data]
        self.frame_matrix = np.stack(frame_vectors)  # (num_frames, FEATURES_PER_FRAME)

        self.window_size = window_size
        self.stride = stride
        self.starts = list(range(0, len(self.frame_matrix) - window_size + 1, stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        window = self.frame_matrix[start:start + self.window_size]
        return torch.from_numpy(window)


if __name__ == "__main__":
    dataset = BadmintonSequenceDataset("merged_dataset.json", window_size=30, stride=15)

    print(f"Feature vector length per frame: {FEATURES_PER_FRAME}")
    print(f"Total frames loaded: {len(dataset.frame_matrix)}")
    print(f"Number of temporal windows: {len(dataset)}")
    print(f"One window shape: {dataset[0].shape}")

    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print(f"Batch shape from DataLoader: {batch.shape}")

    torch.save(dataset.frame_matrix, "final_frame_tensor.pt")
    print("Saved full frame tensor to final_frame_tensor.pt")