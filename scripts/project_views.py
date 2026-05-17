"""
Generates normalized canonical projection views from 2D keypoints.

    Left panel  — Canonical front view: skeleton normalized to body height and
                  centered at hip midpoint. Removes camera shake and scale drift.
    Right panel — Estimated side (sagittal) view: uses bilateral symmetry of
                  torso keypoints to estimate the camera yaw angle α, then back-
                  projects each keypoint into lateral (X) and sagittal (Z) coordinates.
                  Reliable when α > ~20°. A quality badge is overlaid.

Usage:
    python scripts/project_views.py data/outputs/<stem>_keypoints.npy [video.mp4]
    make project VIDEO=data/raw_videos/run.mp4

Outputs: data/outputs/<stem>_projection.mp4
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

OUTPUTS_DIR = Path(__file__).parent.parent / "data" / "outputs"
SCRIPTS_DIR = Path(__file__).parent

# Reuse SKELETON and SCORE_THRESHOLD from analyze.py constants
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
LINE_THICKNESS = 3
KEYPOINT_RADIUS = 6

PANEL_H = 480
PANEL_W = 340
MARGIN = 36
LABEL_H = 36

# Expected lateral positions as fraction of body height (De Leva 1996 / Dempster)
# Keys are the keypoint indices where we have an anatomical prior.
# Body-left is negative, body-right is positive.
# For a person FACING the camera, their left appears on our right (+) in the image.
_ANATOMICAL_LATERAL = {
    1: +0.04,  2: -0.04,   # eyes
    3: +0.07,  4: -0.07,   # ears
    5: +0.125, 6: -0.125,  # shoulders
    11: +0.075, 12: -0.075, # hips
}
# Parent joints for limb keypoints (used to inherit lateral estimate)
_LIMB_PARENT_LATERAL = {
    7: 5, 9: 5,    # l_elbow, l_wrist → l_shoulder
    8: 6, 10: 6,   # r_elbow, r_wrist → r_shoulder
    13: 11, 15: 11, # l_knee, l_ankle → l_hip
    14: 12, 16: 12, # r_knee, r_ankle → r_hip
    0: None,        # nose → midline
}


def _body_height_px(kpts: np.ndarray, scores: np.ndarray) -> float:
    """
    Estimate body height in image pixels.
    Primary: nose → ankle midpoint. Falls back through progressively shorter proxies
    with a scale factor to recover approximate full-height.
    """
    # Candidate "top" keypoints with their height-fraction relative to full body
    top_candidates = [(0, 1.0), (3, 0.97), (4, 0.97), (1, 0.98), (2, 0.98),
                      (5, 0.87), (6, 0.87)]
    # Candidate "bottom" keypoints with their height-fraction
    bot_candidates = [(15, 0.0), (16, 0.0), (13, 0.27), (14, 0.27),
                      (11, 0.52), (12, 0.52)]

    top_y = top_frac = None
    for idx, frac in top_candidates:
        if scores[idx] >= SCORE_THRESHOLD:
            top_y, top_frac = float(kpts[idx, 1]), frac
            break

    bot_y = bot_frac = None
    for idx, frac in bot_candidates:
        if scores[idx] >= SCORE_THRESHOLD:
            bot_y, bot_frac = float(kpts[idx, 1]), frac
            break

    if top_y is None or bot_y is None:
        return 0.0

    measured = abs(bot_y - top_y)
    span_fraction = top_frac - bot_frac  # e.g. 1.0 - 0.0 = 1.0
    if span_fraction < 0.1:
        return 0.0
    return measured / span_fraction


def _estimate_camera_angles(kpts_arr: np.ndarray, smooth_frames: int = 15) -> np.ndarray:
    """
    Estimate camera yaw angle α per frame using bilateral shoulder symmetry.

    For a person facing the camera at yaw α:
        observed_half_shoulder_width = expected_half_shoulder_width × cos(α)

    Expected half shoulder width ≈ 12.5% of body height (De Leva 1996 prior).
    Returns array of shape (N,) with angles in radians; NaN where estimate fails.
    """
    N = len(kpts_arr)
    angles = np.full(N, np.nan)

    for i, ks in enumerate(kpts_arr):
        kpts, scores = ks[:, :2], ks[:, 2]
        bh = _body_height_px(kpts, scores)
        if bh < 50:
            continue
        if any(scores[k] < SCORE_THRESHOLD for k in [5, 6]):
            continue

        # Use shoulder width as primary estimate; blend hip width when available
        expected_hsw = 0.125 * bh
        observed_hsw = abs(kpts[6, 0] - kpts[5, 0]) / 2

        ratio = observed_hsw / expected_hsw
        if ratio > 1.0:
            ratio = 1.0  # numerical noise — clamp to frontal
        angles[i] = np.arccos(ratio)

    # Interpolate over missing frames then smooth
    valid = np.where(~np.isnan(angles))[0]
    if len(valid) == 0:
        return np.zeros(N)
    angles = np.where(
        ~np.isnan(angles),
        angles,
        np.interp(np.arange(N), valid, angles[valid]),
    )
    if smooth_frames >= 3:
        angles = uniform_filter1d(angles, size=smooth_frames, mode="nearest")
    return angles


def _reconstruct_3d(kpts: np.ndarray, scores: np.ndarray, alpha: float) -> np.ndarray:
    """
    Reconstruct 3D coordinates (X_lateral, Y_vertical, Z_sagittal) for each keypoint
    given the estimated camera yaw angle α.

    Camera model (simplified, yaw-only rotation):
        u_image = X × cos(α) + Z × sin(α)

    Solving for Z:
        Z = (u_image − X_prior × cos(α)) / sin(α)

    X_prior comes from anatomical lateral positions; limb keypoints inherit their
    parent joint's lateral as a first approximation (valid for near-sagittal gait).
    All coordinates are normalised by body height.
    """
    bh = _body_height_px(kpts, scores)
    if bh < 1:
        return np.zeros((17, 3))

    # Hip midpoint as origin in image space
    hip_vis = [k for k in [11, 12] if scores[k] >= SCORE_THRESHOLD]
    if hip_vis:
        hip_u = float(np.mean([kpts[k, 0] for k in hip_vis]))
        hip_v = float(np.mean([kpts[k, 1] for k in hip_vis]))
    else:
        hip_u = float(kpts[:, 0].mean())
        hip_v = float(kpts[:, 1].mean())

    ca, sa = np.cos(alpha), np.sin(alpha)
    kpts3d = np.zeros((17, 3))

    for idx in range(17):
        if scores[idx] < SCORE_THRESHOLD:
            continue

        # Normalised image coords centred on hip
        u = (float(kpts[idx, 0]) - hip_u) / bh
        v = -(float(kpts[idx, 1]) - hip_v) / bh  # image Y is down; body Y is up

        kpts3d[idx, 1] = v  # Y = vertical (unchanged)

        # Lateral prior
        if idx in _ANATOMICAL_LATERAL:
            x_prior = _ANATOMICAL_LATERAL[idx]
        elif idx in _LIMB_PARENT_LATERAL:
            ref = _LIMB_PARENT_LATERAL[idx]
            x_prior = _ANATOMICAL_LATERAL.get(ref, 0.0) if ref is not None else 0.0
        else:
            x_prior = 0.0

        kpts3d[idx, 0] = x_prior

        # Sagittal depth from image equation
        if abs(sa) > 0.05:  # only meaningful when α > ~3°
            z = (u - x_prior * ca) / sa
            kpts3d[idx, 2] = float(np.clip(z, -1.5, 1.5))
        # else Z stays 0 — frontal view, depth unresolvable

    return kpts3d


def _render_panel(
    kpts3d: np.ndarray,
    scores: np.ndarray,
    view: str,  # "front" or "side"
) -> np.ndarray:
    """Draw a skeleton stick-figure on a dark canvas from the given projection view."""
    canvas = np.full((PANEL_H, PANEL_W, 3), 28, dtype=np.uint8)

    visible = [i for i in range(17) if scores[i] >= SCORE_THRESHOLD]
    if not visible:
        return canvas

    if view == "front":
        get_uv = lambda kp: (kp[0], kp[1])   # X_lateral vs Y_vertical
    else:
        get_uv = lambda kp: (kp[2], kp[1])   # Z_sagittal vs Y_vertical

    # Fixed canonical scale: body height ≈ 1.0 unit, hip at origin
    # Vertical range: -0.7 (below hips) to +0.65 (above hips / head)
    v_lo, v_hi = -0.70, 0.65
    u_half = (v_hi - v_lo) * PANEL_W / PANEL_H / 2   # keep aspect ratio

    def to_px(kp3d):
        u, v = get_uv(kp3d)
        px = int(MARGIN + (u + u_half) / (2 * u_half) * (PANEL_W - 2 * MARGIN))
        py = int(MARGIN + (v_hi - v) / (v_hi - v_lo) * (PANEL_H - 2 * MARGIN))
        return px, py

    for i, j in SKELETON:
        if scores[i] >= SCORE_THRESHOLD and scores[j] >= SCORE_THRESHOLD:
            cv2.line(canvas, to_px(kpts3d[i]), to_px(kpts3d[j]),
                     (0, 200, 255), LINE_THICKNESS, cv2.LINE_AA)

    for k in visible:
        cv2.circle(canvas, to_px(kpts3d[k]), KEYPOINT_RADIUS,
                   (0, 255, 100), -1, cv2.LINE_AA)

    return canvas


def _quality_badge(alpha_deg: float) -> tuple[str, tuple]:
    """Return (label, bgr_color) quality badge for the estimated camera angle."""
    if alpha_deg < 15:
        return f"LOW  a={alpha_deg:.0f}deg", (0, 80, 220)
    elif alpha_deg < 30:
        return f"FAIR a={alpha_deg:.0f}deg", (0, 180, 255)
    else:
        return f"GOOD a={alpha_deg:.0f}deg", (0, 220, 100)


def run(keypoints_path: Path, original_video: Path | None = None) -> None:
    kpts_arr = np.load(str(keypoints_path))  # (N, 17, 3)
    N = len(kpts_arr)

    fps = 30.0
    if original_video and original_video.exists():
        cap = cv2.VideoCapture(str(original_video))
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        cap.release()

    stem = keypoints_path.stem.replace("_keypoints", "")
    output_path = OUTPUTS_DIR / f"{stem}_projection.mp4"

    print(f"Keypoints: {keypoints_path.name}  ({N} frames)")
    angles = _estimate_camera_angles(kpts_arr)
    mean_alpha = float(np.mean(angles))
    print(f"Mean estimated camera yaw: {np.degrees(mean_alpha):.1f}°")

    out_w = PANEL_W * 2 + 20
    out_h = PANEL_H + LABEL_H
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

    print("Rendering projection …")
    for i in range(N):
        ks = kpts_arr[i]
        kpts, scores = ks[:, :2], ks[:, 2]
        alpha = float(angles[i])

        kpts3d = _reconstruct_3d(kpts, scores, alpha)

        front_panel = _render_panel(kpts3d, scores, "front")
        side_panel = _render_panel(kpts3d, scores, "side")

        frame = np.full((out_h, out_w, 3), 18, dtype=np.uint8)
        frame[LABEL_H:LABEL_H + PANEL_H, 0:PANEL_W] = front_panel
        frame[LABEL_H:LABEL_H + PANEL_H, PANEL_W + 20:] = side_panel

        # Labels
        cv2.putText(frame, "Front (normalized)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        badge_text, badge_color = _quality_badge(np.degrees(alpha))
        cv2.putText(frame, f"Side est. | {badge_text}", (PANEL_W + 28, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, badge_color, 1, cv2.LINE_AA)

        writer.write(frame)

        if (i + 1) % 60 == 0:
            print(f"  … {i + 1}/{N} frames")

    writer.release()
    print(f"\nDone → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate front + side projection views from keypoints .npy"
    )
    parser.add_argument("keypoints", type=Path, help="Path to *_keypoints.npy")
    parser.add_argument("--video", type=Path, default=None,
                        help="Original video (used only for FPS)")
    args = parser.parse_args()

    kp_path = Path(args.keypoints)
    if not kp_path.exists():
        sys.exit(f"File not found: {kp_path}")

    run(kp_path, original_video=args.video)


if __name__ == "__main__":
    main()
