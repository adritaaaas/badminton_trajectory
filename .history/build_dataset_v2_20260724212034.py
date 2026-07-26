import json
import numpy as np
import torch

FEATURES_PER_PLAYER = 4 + 17 * 3
FEATURES_PER_FRAME = 3 + FEATURES_PER_PLAYER * 2  # 113
TOTAL_FEATURES = FEATURES_PER_FRAME + 1  # 114, +1 for hit label

LEFT_WRIST = 9
RIGHT_WRIST = 10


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
            box = players[i]["box"][:4]
            vec[offset:offset + 4] = box
        offset += 4
        if i < len(players) and players[i]["pose"] is not None:
            pose = np.array(players[i]["pose"], dtype=np.float32).flatten()
            vec[offset:offset + 51] = pose
        offset += 51
    return vec


def get_wrist_positions(frame_entry):
    wrists = []
    for player in frame_entry.get("players", []):
        pose = player.get("pose")
        if not pose:
            continue
        for idx in [LEFT_WRIST, RIGHT_WRIST]:
            if idx < len(pose):
                wrists.append((pose[idx][0], pose[idx][1]))
    return wrists


def normalize(x):
    x = np.nan_to_num(x, nan=0.0)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


# --- Load and sort exactly like build_dataset.py does ---
with open("merged_dataset.json", "r") as f:
    data = json.load(f)
data.sort(key=lambda e: e["frame_num"])

n = len(data)

# --- Build the original 113-dim vectors ---
frame_vectors = np.stack([build_frame_vector(entry) for entry in data])

# --- Recompute shuttle speed/accel + wrist speed in THIS exact sorted order ---
shuttle_xy = np.full((n, 2), np.nan)
for i, entry in enumerate(data):
    s = entry["shuttle"]
    if s.get("visibility", 0) == 1:
        shuttle_xy[i] = (s["x"], s["y"])

# short-gap interpolation (<=5 frames), same rule as before
is_nan = np.isnan(shuttle_xy[:, 0])
i = 0
while i < n:
    if is_nan[i]:
        start = i
        while i < n and is_nan[i]:
            i += 1
        gap_len = i - start
        if gap_len <= 5 and start > 0 and i < n:
            for dim in range(2):
                shuttle_xy[start:i, dim] = np.interp(
                    np.arange(start, i), [start - 1, i], [shuttle_xy[start - 1, dim], shuttle_xy[i, dim]]
                )
    else:
        i += 1

shuttle_vel = np.diff(shuttle_xy, axis=0, prepend=shuttle_xy[:1])
shuttle_speed = np.nan_to_num(np.linalg.norm(shuttle_vel, axis=1), nan=0.0)
shuttle_accel = np.diff(shuttle_speed, prepend=shuttle_speed[0])

wrist_lists = [get_wrist_positions(e) for e in data]
max_wrist_speed = np.zeros(n)
for i in range(1, n):
    prev_w, curr_w = wrist_lists[i - 1], wrist_lists[i]
    if not prev_w or not curr_w:
        continue
    m = min(len(prev_w), len(curr_w))
    speeds = [((curr_w[j][0]-prev_w[j][0])**2 + (curr_w[j][1]-prev_w[j][1])**2) ** 0.5 for j in range(m)]
    if speeds:
        max_wrist_speed[i] = max(speeds)

accel_norm = normalize(np.abs(shuttle_accel))
wrist_norm = normalize(max_wrist_speed)
combined_score = accel_norm * 0.6 + wrist_norm * 0.4
threshold = np.percentile(combined_score, 95)
hit_labels = (combined_score >= threshold).astype(np.float32)

# --- Sanity check against your earlier saved labels ---
old_labels = np.load("hit_labels_v2.npy")
match_pct = 100 * (hit_labels == old_labels).sum() / n
print(f"Match with previously saved hit_labels_v2.npy: {match_pct:.1f}%")

# --- Append hit label as feature 114 ---
final_tensor_np = np.concatenate([frame_vectors, hit_labels.reshape(-1, 1)], axis=1)
final_tensor = torch.from_numpy(final_tensor_np)

print(f"Final tensor shape: {final_tensor.shape}  (expected: [{n}, {TOTAL_FEATURES}])")
torch.save(final_tensor, "final_frame_tensor_v2.pt")
print("Saved final_frame_tensor_v2.pt")