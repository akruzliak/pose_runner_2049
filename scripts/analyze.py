"""
Runs MMPose inference on a video and produces:
  - data/outputs/<stem>_overlay.mp4   — skeleton overlay video
  - data/outputs/<stem>_keypoints.npy — (n_frames, 17, 3) float32 [x, y, score]
  - data/outputs/<stem>_com.npy       — (n_frames, 3) float32 [com_x, com_y, mass_coverage]
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

OUTPUTS_DIR = Path(__file__).parent.parent / "data" / "outputs"

# COCO-17 skeleton connections (index pairs)
SKELETON = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (0, 5), (0, 6),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

SCORE_THRESHOLD = 0.3
LINE_THICKNESS = 4
KEYPOINT_RADIUS = 8
ANKLE_TRAIL_LEN = 30

LEFT_ANKLE = 15
RIGHT_ANKLE = 16

# De Leva (1996) anthropometric segment COM positions.
# Format: (k1, k2, distal_fraction, mass_fraction)
#   k1 == -1 → trunk: COM at distal_fraction from shoulder-mid toward hip-mid
#   k1 == k2 → single keypoint used directly
#   else     → COM at distal_fraction from k1 toward k2
_SEGMENTS_RAW = [
    (0,   0,   0.000, 0.0810),   # head
    (-1, -1,   0.567, 0.4684),   # trunk
    (5,   7,   0.572, 0.0280),   # l_upper_arm
    (6,   8,   0.572, 0.0280),   # r_upper_arm
    (7,   9,   0.456, 0.0160),   # l_forearm
    (8,  10,   0.456, 0.0160),   # r_forearm
    (9,   9,   0.000, 0.0061),   # l_hand
    (10, 10,   0.000, 0.0061),   # r_hand
    (11, 13,   0.400, 0.1000),   # l_thigh
    (12, 14,   0.400, 0.1000),   # r_thigh
    (13, 15,   0.404, 0.0465),   # l_shank
    (14, 16,   0.404, 0.0465),   # r_shank
    (15, 15,   0.000, 0.0145),   # l_foot
    (16, 16,   0.000, 0.0145),   # r_foot
]
_TOTAL_MASS = sum(s[3] for s in _SEGMENTS_RAW)
SEGMENTS = [(k1, k2, f, m / _TOTAL_MASS) for k1, k2, f, m in _SEGMENTS_RAW]

COM_MIN_COVERAGE = 0.5  # require at least 50% of body mass to be visible


def _pick_primary(persons: list) -> dict | None:
    """Return the person with the highest mean keypoint confidence."""
    if not persons:
        return None
    return max(persons, key=lambda p: float(np.mean(p["keypoint_scores"])))


def _compute_com(kpts: np.ndarray, scores: np.ndarray) -> tuple | None:
    """
    Weighted 2D center of mass using anthropometric segment masses.
    Returns (com_x, com_y, mass_coverage) or None if < COM_MIN_COVERAGE visible.
    """
    total_mass = 0.0
    cx_sum = cy_sum = 0.0

    for k1, k2, frac, mass in SEGMENTS:
        if k1 == -1:  # trunk
            if any(scores[k] < SCORE_THRESHOLD for k in [5, 6, 11, 12]):
                continue
            shoulder_mid = kpts[[5, 6]].mean(axis=0)
            hip_mid = kpts[[11, 12]].mean(axis=0)
            seg_pos = shoulder_mid * (1 - frac) + hip_mid * frac
        elif k1 == k2:
            if scores[k1] < SCORE_THRESHOLD:
                continue
            seg_pos = kpts[k1]
        else:
            if scores[k1] < SCORE_THRESHOLD or scores[k2] < SCORE_THRESHOLD:
                continue
            seg_pos = kpts[k1] * (1 - frac) + kpts[k2] * frac

        cx_sum += mass * float(seg_pos[0])
        cy_sum += mass * float(seg_pos[1])
        total_mass += mass

    if total_mass < COM_MIN_COVERAGE:
        return None
    return (cx_sum / total_mass, cy_sum / total_mass, total_mass)


def _draw_frame(
    frame: np.ndarray,
    kpts: np.ndarray,
    scores: np.ndarray,
    left_trail: deque,
    right_trail: deque,
    com: tuple | None,
) -> np.ndarray:
    out = frame.copy()

    # Ankle trails drawn at alpha 0.5, newer positions larger
    if left_trail or right_trail:
        overlay = out.copy()
        for trail, color in [
            (left_trail, (255, 80, 0)),
            (right_trail, (0, 80, 255)),
        ]:
            n = max(len(trail), 1)
            for i, (tx, ty, tc) in enumerate(trail):
                if tc < SCORE_THRESHOLD:
                    continue
                radius = max(3, KEYPOINT_RADIUS * (i + 1) // n)
                cv2.circle(overlay, (int(tx), int(ty)), radius, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.5, out, 0.5, 0, out)

    for i, j in SKELETON:
        if scores[i] >= SCORE_THRESHOLD and scores[j] >= SCORE_THRESHOLD:
            pt1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            pt2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(out, pt1, pt2, (0, 200, 255), LINE_THICKNESS, cv2.LINE_AA)

    for k in range(len(kpts)):
        if scores[k] >= SCORE_THRESHOLD:
            cv2.circle(out, (int(kpts[k, 0]), int(kpts[k, 1])), KEYPOINT_RADIUS, (0, 255, 100), -1, cv2.LINE_AA)

    if com is not None:
        cx, cy, _ = com
        x, y = int(cx), int(cy)
        cv2.circle(out, (x, y), 12, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (x, y), 4, (0, 255, 255), -1, cv2.LINE_AA)

    return out


def run(video_path: Path) -> None:
    from mmpose.apis import MMPoseInferencer

    stem = video_path.stem
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    overlay_path = OUTPUTS_DIR / f"{stem}_overlay.mp4"
    keypoints_path = OUTPUTS_DIR / f"{stem}_keypoints.npy"
    com_path = OUTPUTS_DIR / f"{stem}_com.npy"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"Video: {video_path.name}  {width}x{height} @ {fps:.1f} fps")
    print("Loading MMPoseInferencer …")
    inferencer = MMPoseInferencer("human")

    # Pass 1: collect keypoints via MMPose (no visualization overhead)
    print("Running inference …")
    all_kpts: list[np.ndarray] = []
    for frame_idx, result in enumerate(
        inferencer(str(video_path), return_vis=False, show=False)
    ):
        persons = result["predictions"][0]
        primary = _pick_primary(persons)
        if primary is not None:
            kpts = np.array(primary["keypoints"], dtype=np.float32)
            scores = np.array(primary["keypoint_scores"], dtype=np.float32)
            all_kpts.append(np.concatenate([kpts, scores[:, None]], axis=1))
        else:
            all_kpts.append(np.zeros((17, 3), dtype=np.float32))
        if (frame_idx + 1) % 30 == 0:
            print(f"  … {frame_idx + 1} frames")

    # Pass 2: render with custom drawing over original frames
    print("Rendering overlay …")
    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(overlay_path), fourcc, fps, (width, height))

    left_trail: deque = deque(maxlen=ANKLE_TRAIL_LEN)
    right_trail: deque = deque(maxlen=ANKLE_TRAIL_LEN)
    all_com: list[np.ndarray] = []

    for frame_idx, kpts_s in enumerate(all_kpts):
        ret, frame = cap.read()
        if not ret:
            break

        kpts = kpts_s[:, :2]
        scores = kpts_s[:, 2]

        left_trail.append((float(kpts[LEFT_ANKLE, 0]), float(kpts[LEFT_ANKLE, 1]), float(scores[LEFT_ANKLE])))
        right_trail.append((float(kpts[RIGHT_ANKLE, 0]), float(kpts[RIGHT_ANKLE, 1]), float(scores[RIGHT_ANKLE])))

        com = _compute_com(kpts, scores)
        all_com.append(
            np.array(com[:3], dtype=np.float32)
            if com else np.zeros(3, dtype=np.float32)
        )

        writer.write(_draw_frame(frame, kpts, scores, left_trail, right_trail, com))

    cap.release()
    writer.release()

    keypoints_arr = np.stack(all_kpts).astype(np.float32)
    com_arr = np.stack(all_com).astype(np.float32)
    np.save(str(keypoints_path), keypoints_arr)
    np.save(str(com_path), com_arr)

    print(f"\nDone — {len(all_kpts)} frames processed")
    print(f"  overlay   → {overlay_path}")
    print(f"  keypoints → {keypoints_path}  shape={keypoints_arr.shape}")
    print(f"  COM       → {com_path}  shape={com_arr.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose analysis: overlay + keypoints + COM")
    parser.add_argument("video", type=Path, help="Path to input video")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"File not found: {video_path}")

    run(video_path)


if __name__ == "__main__":
    main()
