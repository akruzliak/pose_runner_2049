"""
Runs MMPose inference on a video and produces:
  - data/outputs/<stem>_overlay.mp4   — skeleton overlay video
  - data/outputs/<stem>_keypoints.npy — (n_frames, 17, 3) float32 [x, y, score]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

OUTPUTS_DIR = Path(__file__).parent.parent / "data" / "outputs"

# COCO-17 skeleton connections (index pairs)
SKELETON = [
    (0, 1), (0, 2),           # nose → eyes
    (1, 3), (2, 4),           # eyes → ears
    (0, 5), (0, 6),           # nose → shoulders
    (5, 6),                   # shoulders
    (5, 7), (7, 9),           # left arm
    (6, 8), (8, 10),          # right arm
    (5, 11), (6, 12),         # shoulders → hips
    (11, 12),                 # hips
    (11, 13), (13, 15),       # left leg
    (12, 14), (14, 16),       # right leg
]

SCORE_THRESHOLD = 0.3


def _pick_primary(persons: list) -> dict | None:
    """Return the person with the highest mean keypoint confidence."""
    if not persons:
        return None
    return max(persons, key=lambda p: float(np.mean(p["keypoint_scores"])))


def _draw_skeleton(frame: np.ndarray, kpts: np.ndarray, scores: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()

    # Draw limb connections first (under the dots)
    for i, j in SKELETON:
        if scores[i] >= SCORE_THRESHOLD and scores[j] >= SCORE_THRESHOLD:
            pt1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            pt2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(out, pt1, pt2, (0, 200, 255), 2, cv2.LINE_AA)

    # Draw keypoint dots
    for k in range(len(kpts)):
        if scores[k] >= SCORE_THRESHOLD:
            cx, cy = int(kpts[k, 0]), int(kpts[k, 1])
            cv2.circle(out, (cx, cy), 4, (0, 255, 100), -1, cv2.LINE_AA)

    return out


def run(video_path: Path) -> None:
    from mmpose.apis import MMPoseInferencer  # imported late — heavy init

    stem = video_path.stem
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    overlay_path = OUTPUTS_DIR / f"{stem}_overlay.mp4"
    keypoints_path = OUTPUTS_DIR / f"{stem}_keypoints.npy"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {video_path}")

    fps = cap.read() and cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    # Re-read FPS cleanly
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"Video: {video_path.name}  {width}x{height} @ {fps:.1f} fps")
    print("Loading MMPoseInferencer …")

    inferencer = MMPoseInferencer("human")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(overlay_path), fourcc, fps, (width, height))

    all_keypoints: list[np.ndarray] = []  # one (17, 3) per frame

    print("Running inference …")
    for frame_idx, result in enumerate(
        inferencer(str(video_path), return_vis=True, show=False)
    ):
        persons = result["predictions"][0]  # list of person dicts for this frame
        vis_frame = result["visualization"][0]  # BGR numpy array (already drawn by mmpose)

        primary = _pick_primary(persons)

        if primary is not None:
            kpts = np.array(primary["keypoints"], dtype=np.float32)    # (17, 2)
            scores = np.array(primary["keypoint_scores"], dtype=np.float32)  # (17,)
            kpts_with_score = np.concatenate(
                [kpts, scores[:, None]], axis=1
            )  # (17, 3)
        else:
            kpts_with_score = np.zeros((17, 3), dtype=np.float32)

        all_keypoints.append(kpts_with_score)

        # Use mmpose visualization directly (it already drew the skeleton)
        frame_bgr = vis_frame if vis_frame.shape[2] == 3 else vis_frame[:, :, :3]
        writer.write(frame_bgr)

        if (frame_idx + 1) % 30 == 0:
            print(f"  … {frame_idx + 1} frames")

    writer.release()

    keypoints_arr = np.stack(all_keypoints, axis=0).astype(np.float32)  # (N, 17, 3)
    np.save(str(keypoints_path), keypoints_arr)

    print(f"\nDone — {len(all_keypoints)} frames processed")
    print(f"  overlay  → {overlay_path}")
    print(f"  keypoints→ {keypoints_path}  shape={keypoints_arr.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose analysis: overlay + keypoints")
    parser.add_argument("video", type=Path, help="Path to input video")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"File not found: {video_path}")

    run(video_path)


if __name__ == "__main__":
    main()
