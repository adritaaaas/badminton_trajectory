import cv2
import os
import torch
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from matplotlib.path import Path as MplPath

COCO_PERSON_LABEL = 1
MODEL_PATH = "pose_landmarker_lite.task"
# ===== CHANGE THESE FOR EACH NEW VIDEO =====
VIDEO_FILENAME = "videos/match1.mp4"
COURT_POLYGON = [(330, 220), (980, 220), (1180, 700), (140, 700)]
# ============================================

def extract_frames(video_path, output_dir, resize_to=(1280, 720)):
    os.makedirs(output_dir, exist_ok=True)

    existing_frames = [f for f in os.listdir(output_dir) if f.endswith(".jpg")]
    if len(existing_frames) > 0:
        print(f"Frames already exist in {output_dir} ({len(existing_frames)} files). Skipping extraction.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps}, Total frames: {total_frames}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, resize_to)
        out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(out_path, frame)
        frame_idx += 1

    cap.release()
    print(f"Done. Saved {frame_idx} frames to {output_dir}")


def load_player_detector():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.eval()
    preprocess = weights.transforms()
    return model, preprocess


def detect_persons(model, preprocess, frame_bgr, score_thresh=0.6):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(torch.from_numpy(frame_rgb).permute(2, 0, 1))

    with torch.no_grad():
        prediction = model([tensor])[0]

    boxes = prediction["boxes"].numpy()
    labels = prediction["labels"].numpy()
    scores = prediction["scores"].numpy()

    person_boxes = []
    for box, label, score in zip(boxes, labels, scores):
        if label == COCO_PERSON_LABEL and score >= score_thresh:
            person_boxes.append([*box, score])

    return person_boxes


def filter_to_court_players(person_boxes, court_polygon, max_players=2):
    if not person_boxes:
        return []

    polygon_path = MplPath(court_polygon)
    on_court = []
    for box in person_boxes:
        x1, y1, x2, y2, score = box
        cx, cy = (x1 + x2) / 2, y2
        if polygon_path.contains_point((cx, cy)):
            area = (x2 - x1) * (y2 - y1)
            on_court.append((area, box))

    on_court.sort(key=lambda t: t[0], reverse=True)
    return [box for _, box in on_court[:max_players]]


# --- New Tasks API setup (replaces mp.solutions.pose) ---
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
pose_options = mp_vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
)

COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

MEDIAPIPE_TO_COCO = {
    "nose": 0, "left_eye": 2, "right_eye": 5, "left_ear": 7, "right_ear": 8,
    "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
}


def crop_player(frame_bgr, box):
    x1, y1, x2, y2, score = box
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
    return frame_bgr[y1:y2, x1:x2], (x1, y1)


def estimate_pose_mediapipe(pose_estimator, frame_bgr, player_box):
    crop, (offset_x, offset_y) = crop_player(frame_bgr, player_box)
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
    result = pose_estimator.detect(mp_image)

    if not result.pose_landmarks:
        return None

    ch, cw = crop.shape[:2]
    landmarks = result.pose_landmarks[0]  # first detected person

    coco_pose = np.zeros((17, 3), dtype=np.float32)
    for i, name in enumerate(COCO_KEYPOINTS):
        mp_idx = MEDIAPIPE_TO_COCO[name]
        lm = landmarks[mp_idx]
        abs_x = lm.x * cw + offset_x
        abs_y = lm.y * ch + offset_y
        coco_pose[i] = [abs_x, abs_y, lm.visibility]

    return coco_pose
def process_all_frames(frames_dir, model, preprocess, pose_estimator, court_polygon, max_players=2):
    frame_files = sorted(os.listdir(frames_dir))
    all_data = []

    for frame_name in frame_files:
        frame_path = os.path.join(frames_dir, frame_name)
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        people = detect_persons(model, preprocess, frame)
        players = filter_to_court_players(people, court_polygon, max_players=max_players)

        frame_entry = {"frame": frame_name, "players": []}
        for box in players:
            pose = estimate_pose_mediapipe(pose_estimator, frame, box)
            frame_entry["players"].append({
                "box": [float(x) for x in box],
                "pose": pose.tolist() if pose is not None else None
            })

        all_data.append(frame_entry)
        print(f"Processed {frame_name}: {len(players)} players")

    return all_data

if __name__ == "__main__":
    import json

    OUTPUT_FILE = "pipeline_output.json"

    extract_frames(VIDEO_FILENAME, "frames")

    if os.path.exists(OUTPUT_FILE):
        print(f"{OUTPUT_FILE} already exists. Skipping detection+pose — using cached results.")
        with open(OUTPUT_FILE, "r") as f:
            results = json.load(f)
    else:
        model, preprocess = load_player_detector()
        court_polygon = COURT_POLYGON

        with mp_vision.PoseLandmarker.create_from_options(pose_options) as pose_estimator:
            results = process_all_frames("frames", model, preprocess, pose_estimator, court_polygon)

        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f)

        print(f"Saved structured data for {len(results)} frames to {OUTPUT_FILE}")

    print(f"Loaded/processed {len(results)} frames total.")