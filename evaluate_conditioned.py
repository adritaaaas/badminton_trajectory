import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_conditioned import ConditionedTrajectoryDataset
from train_transformer_conditioned import TrajectoryTransformer

INPUT_LEN, PRED_LEN, BATCH_SIZE = 20, 10, 8

def compute_ade_fde(preds, targets):
    # preds, targets: (N, pred_len, 2) in normalized [0,1] coords -> scale back to pixels
    preds_px = preds.copy()
    targets_px = targets.copy()
    preds_px[..., 0] *= 1280.0; preds_px[..., 1] *= 720.0
    targets_px[..., 0] *= 1280.0; targets_px[..., 1] *= 720.0

    dist = np.linalg.norm(preds_px - targets_px, axis=-1)  # (N, pred_len)
    ade = dist.mean()
    fde = dist[:, -1].mean()
    return ade, fde


def evaluate_model(model_path, include_hit_flag, hit_labels):
    input_dim = 114 if include_hit_flag else 113
    dataset = ConditionedTrajectoryDataset(
        "final_frame_tensor_v2.pt", input_len=INPUT_LEN, pred_len=PRED_LEN, include_hit_flag=include_hit_flag
    )
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    val_indices = val_ds.indices  # indices into dataset.starts

    model = TrajectoryTransformer(input_dim=input_dim, d_model=64, nhead=4, pred_len=PRED_LEN)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_preds, all_targets, is_near_hit = [], [], []

    with torch.no_grad():
        for i in val_indices:
            start = dataset.starts[i]
            x, y = dataset[i]
            pred = model(x.unsqueeze(0)).squeeze(0).numpy()
            all_preds.append(pred)
            all_targets.append(y.numpy())

            # window covers frames [start, start+input_len+pred_len)
            target_frame_range = range(start + INPUT_LEN, start + INPUT_LEN + PRED_LEN)
            near_hit = any(hit_labels[f] == 1 for f in target_frame_range if f < len(hit_labels))
            is_near_hit.append(near_hit)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    is_near_hit = np.array(is_near_hit)

    ade_all, fde_all = compute_ade_fde(all_preds, all_targets)
    if is_near_hit.sum() > 0:
        ade_hit, fde_hit = compute_ade_fde(all_preds[is_near_hit], all_targets[is_near_hit])
    else:
        ade_hit, fde_hit = float("nan"), float("nan")

    return ade_all, fde_all, ade_hit, fde_hit, is_near_hit.sum(), len(is_near_hit)


if __name__ == "__main__":
    hit_labels = np.load("hit_labels_v2.npy")

    print("Evaluating BASELINE (113-dim, no hit signal)...")
    b_ade, b_fde, b_ade_hit, b_fde_hit, n_hit, n_total = evaluate_model(
        "transformer_baseline.pt", include_hit_flag=False, hit_labels=hit_labels
    )

    print("Evaluating CONDITIONED (114-dim, with hit signal)...")
    c_ade, c_fde, c_ade_hit, c_fde_hit, _, _ = evaluate_model(
        "transformer_conditioned.pt", include_hit_flag=True, hit_labels=hit_labels
    )

    print(f"\nValidation samples: {n_total} total, {n_hit} contain a hit frame in the prediction window\n")
    print(f"{'Model':<15}{'ADE (all)':<12}{'FDE (all)':<12}{'ADE (near-hit)':<16}{'FDE (near-hit)':<16}")
    print(f"{'Baseline':<15}{b_ade:<12.3f}{b_fde:<12.3f}{b_ade_hit:<16.3f}{b_fde_hit:<16.3f}")
    print(f"{'Conditioned':<15}{c_ade:<12.3f}{c_fde:<12.3f}{c_ade_hit:<16.3f}{c_fde_hit:<16.3f}")