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
# Interpolate only short gaps (<=5 frames)
shuttle_xy_clean = shuttle_xy.copy()
i = 0
while i < n:
    if is_nan[i]:
        start = i
        while i < n and is_nan[i]:
            i += 1
        gap_len = i - start
        if gap_len <= 5 and start > 0 and i < n:
            for dim in range(2):
                shuttle_xy_clean[start:i, dim] = np.interp(
                    np.arange(start, i), [start - 1, i], [shuttle_xy[start - 1, dim], shuttle_xy[i, dim]]
                )
    else:
        i += 1

print("Remaining NaNs after short-gap interpolation:", np.isnan(shuttle_xy_clean[:, 0]).sum())
np.save("shuttle_xy_clean.npy", shuttle_xy_clean)
print("Saved shuttle_xy_clean.npy")