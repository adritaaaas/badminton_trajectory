import numpy as np

shuttle_xy = np.load("shuttle_xy_clean.npy")
max_wrist_speed = np.load("max_wrist_speed.npy")
n = len(shuttle_xy)

# Recompute speed/accel from cleaned positions
shuttle_vel = np.diff(shuttle_xy, axis=0, prepend=shuttle_xy[:1])
shuttle_speed = np.linalg.norm(shuttle_vel, axis=1)
shuttle_speed = np.nan_to_num(shuttle_speed, nan=0.0)
shuttle_accel = np.diff(shuttle_speed, prepend=shuttle_speed[0])

def normalize(x):
    x = np.nan_to_num(x, nan=0.0)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)

accel_norm = normalize(np.abs(shuttle_accel))
wrist_norm = normalize(max_wrist_speed)
combined_score = accel_norm * 0.6 + wrist_norm * 0.4

threshold = np.percentile(combined_score, 95)
hit_labels = (combined_score >= threshold).astype(int)

print(f"Total frames: {n}")
print(f"Frames labeled as hits: {hit_labels.sum()} ({100*hit_labels.sum()/n:.1f}%)")
print("Indices of hit frames (first 15):", np.where(hit_labels == 1)[0][:15])

np.save("hit_labels_v2.npy", hit_labels)
print("Saved hit_labels_v2.npy")