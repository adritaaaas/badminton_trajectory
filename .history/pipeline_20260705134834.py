import cv2
import os
import torch
import mediapipe as mp
import numpy as np
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

COCO_PERSON_LABEL = 1


def extract_frames(video_path, output_dir, resize_to=(1280, 720)):
    os.makedirs(output_dir, exist_ok=True)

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


if __name__ == "__main__":
    extract_frames("videos/match1.mp4", "frames")

    model, preprocess = load_player_detector()
    test_frame = cv2.imread("frames/frame_000000.jpg")
    people = detect_persons(model, preprocess, test_frame)

    print(f"Detected {len(people)} people in frame 0")
    for p in people:
        print(p)

def filter_to_court_players(person_boxes, court_polygon, max_players=2):
    from matplotlib.path import Path as MplPath

    if not person_boxes:
        return []

    polygon_path = MplPath(court_polygon)
    on_court = []
    for box in person_boxes:
        x1, y1, x2, y2, score = box
        cx, cy = (x1 + x2) / 2, y2  # bottom-center = feet position
        if polygon_path.contains_point((cx, cy)):
            area = (x2 - x1) * (y2 - y1)
            on_court.append((area, box))

    on_court.sort(key=lambda t: t[0], reverse=True)
    return [box for _, box in on_court[:max_players]]


if __name__ == "__main__":
    extract_frames("videos/match1.mp4", "frames")

    model, preprocess = load_player_detector()
    test_frame = cv2.imread("frames/frame_000000.jpg")
    people = detect_persons(model, preprocess, test_frame)
    print(f"Detected {len(people)} people in frame 0")

    court_polygon = [(330, 220), (980, 220), (1180, 700), (140, 700)]
    players = filter_to_court_players(people, court_polygon, max_players=2)

    print(f"Filtered down to {len(players)} on-court players")
    for p in players:
        print(p)