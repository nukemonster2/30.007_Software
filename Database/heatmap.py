"""
heatmap.py

Generates a tension heatmap: the session's back photo with a colored
marker drawn at each muscle-group landmark, colored by how asymmetric
that landmark's readings were (green = low AI, red = high/flagged).

Reuses get_pose_points() / compute_targets() from targeting.py so the
landmark pixel positions match exactly what was computed live during
probe alignment (same MediaPipe pose model, same MUSCLE_GROUP_RATIOS).
"""

import os
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

import targeting_config as cfg
import os
import sys
# Ensure repo root (parent of this Database folder) is on sys.path so
# sibling package `new_Aruco` can be imported when running this file.
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from new_Aruco.targeting import get_pose_points, compute_targets
from Database.db import get_connection

FLAG_THRESHOLD = 15.0
SEVERITY_CAP = 40.0  # AI% at which the color maxes out fully red


def _severity_color(ai_value):
    """
    Map an AI percentage to a BGR color on a green -> yellow -> red scale.
    None / missing AI -> grey (no data).
    """
    if ai_value is None:
        return (160, 160, 160)  # grey

    t = max(0.0, min(1.0, ai_value / SEVERITY_CAP))
    if t < 0.5:
        # green -> yellow
        local_t = t / 0.5
        b, g, r = 0, 200, int(200 * local_t)
    else:
        # yellow -> red
        local_t = (t - 0.5) / 0.5
        b, g, r = 0, int(200 * (1 - local_t)), 200
    return (b, g, r)


def _fetch_landmark_ai(session_id):
    """Returns {landmark: {'ai_freq':.., 'ai_stiff':.., 'flagged':..}}."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT landmark, asymmetry_idx_frequency, asymmetry_idx_stiffness, flagged
            FROM readings
            WHERE session_id = ?
        """, (session_id,))
        rows = cur.fetchall()
    finally:
        conn.close()

    result = {}
    for landmark, ai_freq, ai_stiff, flagged in rows:
        # readings table has one row per (landmark, side); both L/R rows
        # carry the same computed AI values, so just take the latest seen.
        result[landmark] = {
            "ai_freq": ai_freq,
            "ai_stiff": ai_stiff,
            "flagged": bool(flagged),
        }
    return result


_pose_landmarker = None


def _get_pose_landmarker(model_path):
    global _pose_landmarker
    if _pose_landmarker is None:
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
        )
        _pose_landmarker = PoseLandmarker.create_from_options(options)
    return _pose_landmarker


def generate_heatmap(
    session_id,
    model_path="pose_landmarker.task",
    output_dir="heatmaps",
    mirror=False,
    marker_radius=22,
):
    """
    Build the tension heatmap PNG for a session and return its path.
    Returns None if the session has no photo_path recorded (report.py
    will fall back to its placeholder box).
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT photo_path FROM sessions WHERE session_id = ?",
            (session_id,)
        ).fetchone()
    finally:
        conn.close()

    if row is None or not row[0] or not Path(row[0]).exists():
        return None

    photo_path = row[0]
    frame = cv2.imread(photo_path)
    if frame is None:
        return None

    height, width = frame.shape[:2]

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    landmarker = _get_pose_landmarker(model_path)
    pose_result = landmarker.detect(mp_image)
    pose_points = get_pose_points(pose_result, width, height)

    if pose_points is None:
        return None  # no person detected in the stored photo

    targets = compute_targets(pose_points, mirror=mirror)
    landmark_ai = _fetch_landmark_ai(session_id)

    overlay = frame.copy()
    for (muscle, side), (x, y) in targets.items():
        info = landmark_ai.get(muscle)
        ai_value = None
        if info is not None:
            # worse of the two metrics drives the color, matching the
            # "flag on either" rule used in compute.py
            candidates = [v for v in (info["ai_freq"], info["ai_stiff"]) if v is not None]
            ai_value = max(candidates) if candidates else None

        color = _severity_color(ai_value)
        cv2.circle(overlay, (int(x), int(y)), marker_radius, color, -1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    os.makedirs(output_dir, exist_ok=True)
    out_path = str(Path(output_dir) / f"{session_id}_heatmap.png")
    cv2.imwrite(out_path, blended)
    return out_path