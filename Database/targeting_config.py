
SIDES = ("L", "R")

# Each muscle group's position, expressed relative to a spine-aligned frame
# built from the shoulders and hips (see targeting.compute_targets):
#   t             : 0.0 = shoulder line, 1.0 = hip line, along the spine
#   lateral_frac  : how far off the spine midline, as a fraction of the
#                   reference width (1.0 would be exactly at the
#                   shoulder/hip tip)
#   width_ref     : "shoulder" or "hip" -- which width lateral_frac scales by
#
# Starting-point clinical estimates, not measured facts. If a point looks
# consistently off for a given body type, adjust the numbers here.
MUSCLE_GROUP_RATIOS = {
    "latissimus_dorsi_lower":   (0.50, 0.40, "shoulder"),
    "longissimus_thoracis":     (0.55, 0.18, "hip"),
    "quadratus_lumborum":       (0.60, 0.25, "hip"),
    "erector_spinae_lumbar":    (0.65, 0.15, "hip"),
    "iliocostalis_lumborum":    (0.68, 0.22, "hip"),
    "thoracolumbar_fascia":     (0.72, 0.12, "hip"),
    "multifidus":               (0.78, 0.08, "hip"),
    "gluteus_medius":           (0.95, 0.30, "hip"),
}

# ---------------------------------------------------------------------------
# MediaPipe Pose
# ---------------------------------------------------------------------------
# Landmark indices (subject-relative left/right, not image left/right).
# ASSUMPTION: camera is behind the patient, facing the same direction they
# are, so image-left = the patient's own left. Pass --mirror if your setup
# is reversed (e.g. camera facing the patient).
POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER = 11, 12
POSE_LEFT_HIP, POSE_RIGHT_HIP = 23, 24

# ---------------------------------------------------------------------------
# ArUco (probe only — muscle groups have no physical markers)
# ---------------------------------------------------------------------------
ARUCO_DICTIONARY = "DICT_5X5_50"
PROBE_MARKER_ID = 1

# ---------------------------------------------------------------------------
# Targeting behavior
# ---------------------------------------------------------------------------
CAPTURE_RADIUS_PX = 28   # base radius; scaled per muscle group below
DWELL_SECONDS = 0.5      # how long the probe must stay there, continuously, to confirm

# Bigger/more superficial muscles are easier to land on and don't need
# pinpoint accuracy, so they get a larger capture radius (more forgiving);
# smaller or deeper muscles need the probe closer to the real anatomical
# point, so they get a smaller radius (less forgiving). These are relative
# size judgments, not measurements — adjust if a particular group feels
# too easy or too fussy in practice.
MUSCLE_GROUP_RADIUS_SCALE = {
    "latissimus_dorsi_lower":   1.4,   # large, superficial
    "gluteus_medius":           1.3,   # large
    "longissimus_thoracis":     1.1,   # broad
    "thoracolumbar_fascia":     1.1,   # broad connective sheet
    "erector_spinae_lumbar":    1.0,   # medium (baseline)
    "iliocostalis_lumborum":    1.0,   # medium
    "quadratus_lumborum":       0.8,   # smaller, deep
    "multifidus":               0.7,   # small, narrow, deep
}

# ---------------------------------------------------------------------------
# Colors (BGR, for OpenCV)
# ---------------------------------------------------------------------------
COLOR_PROBE = (255, 120, 0)     # X
COLOR_TARGET = (0, 200, 255)    # O, untouched
COLOR_DWELLING = (0, 165, 255)  # O, probe currently holding inside
COLOR_CONFIRMED = (0, 220, 0)   # O, just confirmed (green flash before it disappears)