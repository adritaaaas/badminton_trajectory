import json
import numpy as np

with open("merged_dataset.json", "r") as f:
    data = json.load(f)

frames = data if isinstance(data, list) else data["frames"]
n = len(frames)

shuttle_xy = np.full((n, 2), np.nan)
for i, f in enumerate(frames):
    shuttle = f.get("shuttle")
    if shuttle and shuttle.get("visibility", 0) == 1:
        shuttle_xy[i] = (shuttle["x"], shuttle["y"])

# Find contiguous NaN gaps and their lengths
is_nan = np.isnan(shuttle_xy[:, 0])
gap_lengths = []
i = 0
while i < n:
    if is_nan[i]:
        start = i
        while i < n and is_nan[i]:
            i += 1
        gap_lengths.append(i - start)
    else:
        i += 1

gap_lengths = np.array(gap_lengths)
print(f"Total NaN frames: {is_nan.sum()} / {n}")
print(f"Number of gaps: {len(gap_lengths)}")
print(f"Gap length stats: min={gap_lengths.min()}, max={gap_lengths.max()}, mean={gap_lengths.mean():.1f}")
print(f"Gaps <= 5 frames: {(gap_lengths <= 5).sum()}")
print(f"Gaps > 5 frames: {(gap_lengths > 5).sum()}")
print(f"Frames covered by gaps > 5: {gap_lengths[gap_lengths > 5].sum()}")
