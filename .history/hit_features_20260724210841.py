import json
import numpy as np

with open("merged_dataset.json", "r") as f:
    data = json.load(f)

frames = data if isinstance(data, list) else data["frames"]

LEFT_WRIST = 9
RIGHT_WRIST = 10

def get_wrist_positions(frame):
    wrists = []
    for player in frame.get("players", []):
        pose = player.get("pose")
        if not pose:
            continue
        for idx in [LEFT_WRIST, RIGHT_WRIST]:
            if idx < len(pose):
                kp = pose[idx]
                wrists.append((kp[0], kp[1]))
    return wrists

def get_shuttle_pos(frame):
    shuttle = frame.get("shuttle")
    if shuttle and shuttle.get("visibility", 0) == 1:
        return (shuttle["x"], shuttle["y"])
    return None

# --- Build per-frame arrays ---
n = len(frames)
shuttle_xy = np.full((n, 2), np.nan)
max_wrist_speed = np.zeros(n)  # fastest wrist in that frame, computed after we have positions

wrist_lists = [get_wrist_positions(f) for f in frames]

for i, f in enumerate(frames):
    pos = get_shuttle_pos(f)
    if pos is not None:
        shuttle_xy[i] = pos

# --- Shuttle velocity & acceleration (frame-to-frame, NaN where missing) ---
shuttle_vel = np.diff(shuttle_xy, axis=0, prepend=shuttle_xy[:1])
shuttle_speed = np.linalg.norm(shuttle_vel, axis=1)
shuttle_accel = np.diff(shuttle_speed, prepend=shuttle_speed[0])

# --- Max wrist speed per frame (use closest-matching wrist between consecutive frames by simple pairing) ---
for i in range(1, n):
    prev_wrists = wrist_lists[i - 1]
    curr_wrists = wrist_lists[i]
    if not prev_wrists or not curr_wrists:
        continue
    speeds = []
    m = min(len(prev_wrists), len(curr_wrists))
    for j in range(m):
        dx = curr_wrists[j][0] - prev_wrists[j][0]
        dy = curr_wrists[j][1] - prev_wrists[j][1]
        speeds.append((dx**2 + dy**2) ** 0.5)
    if speeds:
        max_wrist_speed[i] = max(speeds)

print("Shuttle speed sample (frames 0-10):", shuttle_speed[:10])
print("Shuttle accel sample (frames 0-10):", shuttle_accel[:10])
print("Max wrist speed sample (frames 0-10):", max_wrist_speed[:10])
print("NaN count in shuttle_xy:", np.isnan(shuttle_xy).sum())

# Save for next step
np.save("shuttle_speed.npy", shuttle_speed)
np.save("shuttle_accel.npy", shuttle_accel)
np.save("max_wrist_speed.npy", max_wrist_speed)
print("Saved shuttle_speed.npy, shuttle_accel.npy, max_wrist_speed.npy")