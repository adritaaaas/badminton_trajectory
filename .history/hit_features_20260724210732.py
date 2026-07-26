import json
import numpy as np

with open("merged_dataset.json", "r") as f:
    data = json.load(f)

frames = data if isinstance(data, list) else data["frames"]

LEFT_WRIST = 9
RIGHT_WRIST = 10

def get_wrist_positions(frame):
    """Return list of (x, y) wrist positions for all players in this frame."""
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

print(f"Total frames loaded: {len(frames)}")
print("Frame 0 wrists:", get_wrist_positions(frames[0]))
print("Frame 0 shuttle:", get_shuttle_pos(frames[0]))
print("Frame 1 wrists:", get_wrist_positions(frames[1]))
print("Frame 1 shuttle:", get_shuttle_pos(frames[1]))