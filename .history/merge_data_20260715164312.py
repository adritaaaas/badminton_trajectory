import json
import csv

# Load player + pose data
with open("pipeline_output.json", "r") as f:
    pipeline_data = json.load(f)

# Load shuttle data into a lookup by frame number
shuttle_lookup = {}
with open("match1_ball.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        frame_num = int(row["Frame"])
        shuttle_lookup[frame_num] = {
            "visibility": int(row["Visibility"]),
            "x": float(row["X"]),
            "y": float(row["Y"]),
        }

# Merge: for each frame in pipeline_data, attach matching shuttle data
merged = []
for entry in pipeline_data:
    frame_name = entry["frame"]  # e.g. "frame_000123.jpg"
    frame_num = int(frame_name.replace("frame_", "").replace(".jpg", ""))

    shuttle = shuttle_lookup.get(frame_num, {"visibility": 0, "x": None, "y": None})

    merged.append({
        "frame": frame_name,
        "frame_num": frame_num,
        "shuttle": shuttle,
        "players": entry["players"],
    })

# Save combined result
with open("merged_dataset.json", "w") as f:
    json.dump(merged, f)

print(f"Merged {len(merged)} frames into merged_dataset.json")