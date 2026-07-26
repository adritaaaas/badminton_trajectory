import numpy as np

shuttle_speed = np.load("shuttle_speed.npy")
shuttle_accel = np.load("shuttle_accel.npy")
max_wrist_speed = np.load("max_wrist_speed.npy")

n = len(shuttle_speed)

# Normalize each signal to 0-1 range so thresholds are comparable
def normalize(x):
    x = np.nan_to_num(x, nan=0.0)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)

accel_norm = normalize(np.abs(shuttle_accel))
wrist_norm = normalize(max_wrist_speed)

# A "hit" = both a sudden shuttle acceleration spike AND a fast wrist nearby
combined_score = accel_norm * 0.6 + wrist_norm * 0.4

# Threshold: top 5% of frames flagged as hits (tune this later)
threshold = np.percentile(combined_score, 95)
hit_labels = (combined_score >= threshold).astype(int)

print(f"Total frames: {n}")
print(f"Frames labeled as hits: {hit_labels.sum()} ({100*hit_labels.sum()/n:.1f}%)")
print("Combined score stats: min={:.3f}, max={:.3f}, mean={:.3f}".format(
    combined_score.min(), combined_score.max(), combined_score.mean()))
print("First 20 hit labels:", hit_labels[:20])
print("Indices of hit frames (first 15):", np.where(hit_labels == 1)[0][:15])

np.save("hit_labels.npy", hit_labels)
print("Saved hit_labels.npy")