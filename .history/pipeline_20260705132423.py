import cv2
import os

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

if __name__ == "__main__":
    extract_frames("videos/match1.mp4", "frames")
    