import torch
from torch.utils.data import Dataset


class ConditionedTrajectoryDataset(Dataset):
    """
    Loads final_frame_tensor_v2.pt (114 features: 113 original + hit_label).
    input_len frames -> pred_len frames of shuttle (x, y).
    Set include_hit_flag=False to drop the 114th column (baseline, 113-dim input).
    Set include_hit_flag=True to keep it (conditioned, 114-dim input).
    """
    def __init__(self, tensor_path, input_len=20, pred_len=10, include_hit_flag=True):
        full_tensor = torch.load(tensor_path).float()  # (N, 114)

        # Normalize shuttle x,y (same convention as train_lstm.py: 1280x720 frames)
        full_tensor[:, 0] /= 1280.0
        full_tensor[:, 1] /= 720.0

        if include_hit_flag:
            self.frame_matrix = full_tensor  # (N, 114)
        else:
            self.frame_matrix = full_tensor[:, :113]  # (N, 113)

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
        return input_seq, target_seq


if __name__ == "__main__":
    ds_conditioned = ConditionedTrajectoryDataset("final_frame_tensor_v2.pt", include_hit_flag=True)
    ds_baseline = ConditionedTrajectoryDataset("final_frame_tensor_v2.pt", include_hit_flag=False)
    x, y = ds_conditioned[0]
    print(f"Conditioned dataset: {len(ds_conditioned)} samples, input shape {x.shape}, target shape {y.shape}")
    x2, y2 = ds_baseline[0]
    print(f"Baseline dataset: {len(ds_baseline)} samples, input shape {x2.shape}, target shape {y2.shape}")