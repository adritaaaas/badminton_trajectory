import json
import numpy as np

# Load merged dataset (has shuttle x,y + player poses per frame)
with open("merged_dataset.json", "r") as f:
    data = json.load(f)

frames = data if isinstance(data, list) else data["frames"]

def get_wrist_positions(frame):
    """Return list of (x, y) wrist positions for both players in this frame."""
    wrists = []
    for player_key in ["player1", "player2"]:
        player = frame.get(player_key)
        if player and "pose" in player and player["pose"]:
            keypoints = player["pose"]
            # COCO keypoint indices: 9 = left_wrist, 10 = right_wrist
            for idx in [9, 10]:
                if idx < len(keypoints):
                    kp = keypoints[idx]
                    wrists.append((kp[0], kp[1]))
    return wrists

def get_shuttle_pos(frame):
    shuttle = frame.get("shuttle")
    if shuttle and shuttle.get("visibility", 0) == 1:
        return (shuttle["x"], shuttle["y"])
    return None

import json as _json
print(f"Total frames loaded: {len(frames)}")
print("Frame 0 top-level keys:", list(frames[0].keys()))

player0 = frames[0]["players"][0]
print("Player 0 keys:", list(player0.keys()))
for key, val in player0.items():
    if isinstance(val, list):
        print(f"  '{key}': list of length {len(val)}, first item: {val[0] if val else None}")
    else:
        print(f"  '{key}': {val}")