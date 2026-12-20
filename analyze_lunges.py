"""
Fencing Feedback Engine - Step 1: Lunge analysis
------------------------------------------------
Reads a side-view video of lunges, runs MediaPipe Pose on every frame, and:
  1. saves a copy of the video with your skeleton drawn on it
  2. saves a CSV of joint angles for every frame
  3. saves a plot of knee angles and stance width over time
  4. finds each lunge and prints a summary with simple feedback flags

Usage (from a terminal in this folder):
    python analyze_lunges.py lunges5.MOV
    python analyze_lunges.py lunges5.MOV --model heavy     # slower, more accurate
    python analyze_lunges.py lunges5.MOV --no-video        # skip the skeleton video (faster)

The pose model file (~10-30 MB) downloads automatically on the first run.
"""

import argparse
import csv
import math
import os
import sys
import urllib.request

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save plots to file without opening a window
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def get_model(name):
    os.makedirs("models", exist_ok=True)
    path = os.path.join("models", f"pose_landmarker_{name}.task")
    if not os.path.exists(path):
        print(f"Downloading {name} pose model (one time only)...")
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return path


# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe's 33-point body model)
# ---------------------------------------------------------------------------
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30

SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
    (L_ANKLE, 29), (29, 31), (L_ANKLE, 31),   # left foot
    (R_ANKLE, 30), (30, 32), (R_ANKLE, 32),   # right foot
]
LEFT_COLOR = (255, 160, 0)    # BGR: blue-ish for the left side
RIGHT_COLOR = (0, 140, 255)   # BGR: orange for the right side


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def angle(a, b, c):
    """Angle at point b (degrees) formed by a-b-c. Points are (x, y) in pixels."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return float("nan")
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def smooth(values, window=5):
    """Moving average that ignores NaNs (frames where no pose was found)."""
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan)
    half = window // 2
    for i in range(len(arr)):
        chunk = arr[max(0, i - half): i + half + 1]
        chunk = chunk[~np.isnan(chunk)]
        if len(chunk):
            out[i] = chunk.mean()
    return out


# ---------------------------------------------------------------------------
# Step 1: run pose estimation on every frame
# ---------------------------------------------------------------------------
def process_video(video_path, model_path, out_video_path=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {w}x{h} @ {fps:.1f} fps, {total} frames")

    writer = None
    if out_video_path:
        writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames = []  # one dict per frame
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = int(idx * 1000 / fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
            )

            row = {"frame": idx, "time": idx / fps, "pts": None, "vis": None}
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                row["pts"] = [(lm.x * w, lm.y * h) for lm in lms]   # pixel coords
                row["vis"] = [lm.visibility for lm in lms]
                if writer:
                    draw_skeleton(frame, row["pts"])
            frames.append(row)

            if writer:
                cv2.putText(frame, f"t={idx / fps:5.2f}s", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(frame)

            idx += 1
            if idx % 60 == 0:
                print(f"  processed {idx}/{total} frames", end="\r")

    cap.release()
    if writer:
        writer.release()
    found = sum(1 for f in frames if f["pts"])
    print(f"\nPose found in {found}/{len(frames)} frames ({100 * found / max(1, len(frames)):.0f}%)")
    return frames, fps


def draw_skeleton(frame, pts):
    for a, b in SKELETON:
        color = LEFT_COLOR if a % 2 == 1 else RIGHT_COLOR  # odd indices = left side
        pa = tuple(int(v) for v in pts[a])
        pb = tuple(int(v) for v in pts[b])
        cv2.line(frame, pa, pb, color, 4, cv2.LINE_AA)
    for i in range(11, 33):
        cv2.circle(frame, tuple(int(v) for v in pts[i]), 6, (255, 255, 255), -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Step 2: turn keypoints into fencing measurements
# ---------------------------------------------------------------------------
def facing_direction(frames):
    """+1 if the fencer faces the right of the frame, -1 if left (from nose vs hips)."""
    votes = []
    for f in frames:
        if f["pts"]:
            p = f["pts"]
            hip_x = (p[L_HIP][0] + p[R_HIP][0]) / 2
            votes.append(np.sign(p[NOSE][0] - hip_x))
    if not votes:
        return 1
    return 1 if np.median(votes) >= 0 else -1


def compute_metrics(frames):
    facing = facing_direction(frames)
    # one fixed body-size scale for the whole video (median leg length in pixels),
    # so foot positions in different frames can be compared directly
    legs = [(dist(f["pts"][L_HIP], f["pts"][L_KNEE]) + dist(f["pts"][L_KNEE], f["pts"][L_ANKLE]) +
             dist(f["pts"][R_HIP], f["pts"][R_KNEE]) + dist(f["pts"][R_KNEE], f["pts"][R_ANKLE])) / 2
            for f in frames if f["pts"]]
    scale = float(np.median(legs)) if legs else 1.0
    rows = []
    for f in frames:
        r = {"frame": f["frame"], "time": f["time"]}
        p = f["pts"]
        if p is None:
            rows.append({**r, **{k: float("nan") for k in METRIC_KEYS}})
            continue

        # Which leg / arm is in front? The one further in the facing direction.
        left_front = (p[L_ANKLE][0] - p[R_ANKLE][0]) * facing > 0
        fh, fk, fa = (L_HIP, L_KNEE, L_ANKLE) if left_front else (R_HIP, R_KNEE, R_ANKLE)
        bh, bk, ba = (R_HIP, R_KNEE, R_ANKLE) if left_front else (L_HIP, L_KNEE, L_ANKLE)
        left_arm_front = (p[L_WRIST][0] - p[R_WRIST][0]) * facing > 0
        s, e, w_ = (L_SHOULDER, L_ELBOW, L_WRIST) if left_arm_front else (R_SHOULDER, R_ELBOW, R_WRIST)

        leg_len = (dist(p[L_HIP], p[L_KNEE]) + dist(p[L_KNEE], p[L_ANKLE]) +
                   dist(p[R_HIP], p[R_KNEE]) + dist(p[R_KNEE], p[R_ANKLE])) / 2
        shin_len = dist(p[fk], p[fa])

        shoulder_mid = ((p[L_SHOULDER][0] + p[R_SHOULDER][0]) / 2, (p[L_SHOULDER][1] + p[R_SHOULDER][1]) / 2)
        hip_mid = ((p[L_HIP][0] + p[R_HIP][0]) / 2, (p[L_HIP][1] + p[R_HIP][1]) / 2)
        # torso lean: 0 = upright, positive = leaning forward (toward the target)
        lean = math.degrees(math.atan2((shoulder_mid[0] - hip_mid[0]) * facing, hip_mid[1] - shoulder_mid[1]))

        rows.append({
            **r,
            "front_knee_angle": angle(p[fh], p[fk], p[fa]),
            "back_knee_angle": angle(p[bh], p[bk], p[ba]),
            # how far the front knee is ahead of the front ankle, as a fraction of shin length
            "knee_over_ankle": ((p[fk][0] - p[fa][0]) * facing) / shin_len if shin_len else float("nan"),
            # distance between ankles relative to leg length (bigger = longer lunge)
            "stance_width": abs(p[L_ANKLE][0] - p[R_ANKLE][0]) / leg_len if leg_len else float("nan"),
            "front_elbow_angle": angle(p[s], p[e], p[w_]),
            "torso_lean": lean,
            # heel positions in leg lengths. x is measured toward the target, y is UP
            # (so a heel lifting off the floor makes y go up)
            "l_heel_x": p[L_HEEL][0] * facing / scale,
            "l_heel_y": -p[L_HEEL][1] / scale,
            "r_heel_x": p[R_HEEL][0] * facing / scale,
            "r_heel_y": -p[R_HEEL][1] / scale,
        })
    return rows, facing


METRIC_KEYS = ["front_knee_angle", "back_knee_angle", "knee_over_ankle",
               "stance_width", "front_elbow_angle", "torso_lean",
               "l_heel_x", "l_heel_y", "r_heel_x", "r_heel_y"]


# ---------------------------------------------------------------------------
# Step 3: find the lunges
# ---------------------------------------------------------------------------
# A lunge shows up as a stretch of time where the stance width is much wider
# than en garde. For each stretch we find three moments:
#   start   - the front foot starts moving forward (stance begins to widen)
#   kick    - widest stance, usually the front foot still in the air, leg straight
#   landing - the deepest point after the kick (smallest front knee angle).
#             This is the "full lunge" position, so we measure form here.
def find_lunges(sm, fps, merge_gap_s=0.3):
    stance = sm["stance_width"]
    valid = stance[~np.isnan(stance)]
    if len(valid) == 0:
        return []
    baseline = np.percentile(valid, 30)     # roughly your en garde width
    top = np.percentile(valid, 98)          # roughly a full lunge
    threshold = baseline + 0.5 * (top - baseline)

    # 1) contiguous stretches above the threshold (one stretch = one lunge)
    above = np.nan_to_num(stance, nan=0) >= threshold
    segments, i, n = [], 0, len(stance)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            segments.append([i, j])
            i = j + 1
        else:
            i += 1
    # merge stretches separated by a tiny dip (tracking noise)
    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= merge_gap_s * fps:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    # ignore very short blips (less than 0.2 s)
    merged = [s for s in merged if s[1] - s[0] >= 0.2 * fps]

    lunges = []
    for a, b in merged:
        kick = a + int(np.nanargmax(stance[a:b + 1]))
        knee = sm["front_knee_angle"][kick:b + 1]
        landing = kick + int(np.nanargmin(knee)) if np.any(~np.isnan(knee)) else kick
        # foot starts moving = last frame (in the 0.6 s before the kick) where the
        # stance was still at its pre-lunge minimum
        lo = max(0, kick - int(0.6 * fps))
        window = stance[lo:kick + 1]
        floor = np.nanmin(window)
        start = lo + max(k for k, v in enumerate(window) if not np.isnan(v) and v <= floor + 0.05)
        lunges.append({"start": start, "kick": kick, "landing": landing, "end": b})
    return lunges


def arm_timing(sm, lunge, fps, extended=150):
    """Seconds between the front foot starting to move and the arm reaching full extension.
    Negative = arm extended before the foot moved (hand before foot, the goal)."""
    elbow = sm["front_elbow_angle"]
    lo = max(0, lunge["start"] - int(0.6 * fps))
    # last moment the arm was clearly bent before the front foot kicked out
    bent = [i for i in range(lo, lunge["kick"] + 1) if not np.isnan(elbow[i]) and elbow[i] < 120]
    if not bent:
        return (lo - lunge["start"]) / fps   # arm was already extended well before the foot moved
    # first moment after that the arm is extended
    for i in range(bent[-1], lunge["landing"] + 1):
        if not np.isnan(elbow[i]) and elbow[i] >= extended:
            return (i - lunge["start"]) / fps
    return float("nan")


def back_foot(sm, lunge):
    """How much the back foot moved between the start of the lunge and the landing.
    slide = how far the back heel moved toward the target (dragged forward)
    lift  = how far the back heel rose off the floor at its highest point
    Both are in leg lengths (0.05 of a leg length is roughly 4-5 cm for most people)."""
    s, land = lunge["start"], lunge["landing"]
    # back foot = the heel further from the target at landing
    side = "l" if sm["l_heel_x"][land] < sm["r_heel_x"][land] else "r"
    hx, hy = sm[f"{side}_heel_x"], sm[f"{side}_heel_y"]
    slide = hx[land] - hx[s]
    lift = np.nanmax(hy[s:land + 1]) - hy[s]
    return slide, lift


# ---------------------------------------------------------------------------
# Step 4: simple rule-based feedback (starting thresholds - tune these!)
# ---------------------------------------------------------------------------
RULES = {
    "knee_past_ankle": 0.30,     # front knee more than 30% of shin length ahead of the ankle (heading over the toes)
    "shallow_lunge": 120,        # front knee angle above this at landing = not much depth
    "back_leg_straight": 160,    # back knee angle should be at least this (degrees)
    "arm_extended": 155,         # front elbow angle should be at least this at landing (degrees)
    "max_lean": 20,              # torso lean forward more than this (degrees)
    "arm_late": 0.05,
    "back_slide": 0.05,          # back heel slides forward more than this (leg lengths) = back foot not planted
    "heel_lift": 0.04,           # back heel rises more than this (leg lengths) = heel came off the floor            # arm reaches extension this many seconds AFTER the foot starts = foot before hand
}


def feedback_for(m):
    notes = []
    if m["arm_lead"] > RULES["arm_late"]:
        notes.append("foot before hand")
    if m["knee_over_ankle"] > RULES["knee_past_ankle"]:
        notes.append("front knee past ankle")
    if m["front_knee_angle"] > RULES["shallow_lunge"]:
        notes.append("shallow lunge")
    if m["back_knee_angle"] < RULES["back_leg_straight"]:
        notes.append("back leg not straight")
    if m["front_elbow_angle"] < RULES["arm_extended"]:
        notes.append("arm bent at landing")
    if m["torso_lean"] > RULES["max_lean"]:
        notes.append("leaning forward")
    if m["back_slide"] > RULES["back_slide"]:
        notes.append("back foot slid")
    if m["heel_lift"] > RULES["heel_lift"]:
        notes.append("back heel lifted")
    return notes


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_csv(rows, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["frame", "time"] + METRIC_KEYS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def save_plot(times, sm, lunges, path):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax1.plot(times, sm["front_knee_angle"], label="Front knee angle")
    ax1.plot(times, sm["back_knee_angle"], label="Back knee angle")
    ax1.axhline(RULES["back_leg_straight"], color="gray", ls="--", lw=1)
    for n, L in enumerate(lunges, 1):
        ax1.plot(times[L["landing"]], sm["front_knee_angle"][L["landing"]], "o", color="red")
    ax1.set_ylabel("Knee (deg)")
    ax1.legend(loc="lower left", fontsize=8)

    ax2.plot(times, sm["front_elbow_angle"], color="green", label="Front elbow angle")
    ax2.axhline(150, color="gray", ls="--", lw=1)
    ax2.set_ylabel("Elbow (deg)")
    ax2.legend(loc="lower left", fontsize=8)

    ax3.plot(times, sm["stance_width"], color="purple", label="Stance width (x leg length)")
    ax3.set_ylabel("Stance width")
    ax3.set_xlabel("Time (s)")
    ax3.legend(loc="upper left", fontsize=8)

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
        for n, L in enumerate(lunges, 1):
            ax.axvspan(times[L["start"]], times[L["end"]], color="red", alpha=0.08)
            ax.axvline(times[L["landing"]], color="red", alpha=0.4, lw=1)
    for n, L in enumerate(lunges, 1):
        ax3.annotate(str(n), (times[L["landing"]], sm["stance_width"][L["kick"]]),
                     ha="center", va="bottom", color="red")

    fig.suptitle("Lunge analysis (shaded = lunge, red line = landing where form is measured)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(times, sm, lunges, fps):
    print(f"\nFound {len(lunges)} lunges\n")
    header = (f"{'#':>2} {'landing':>7} {'front knee':>10} {'back knee':>9} {'knee/ankle':>10} "
              f"{'arm':>5} {'lean':>5} {'hand-foot':>9} {'slide':>6} {'heel':>5}  feedback")
    print(header)
    print("-" * len(header))
    flag_counts, leads = {}, []
    for n, L in enumerate(lunges, 1):
        i = L["landing"]
        m = {k: sm[k][i] for k in METRIC_KEYS}
        m["arm_lead"] = arm_timing(sm, L, fps)
        m["back_slide"], m["heel_lift"] = back_foot(sm, L)
        if not np.isnan(m["arm_lead"]):
            leads.append(m["arm_lead"])
        notes = feedback_for(m)
        for note in notes:
            flag_counts[note] = flag_counts.get(note, 0) + 1
        print(f"{n:>2} {times[i]:>6.1f}s {m['front_knee_angle']:>9.0f}° {m['back_knee_angle']:>8.0f}° "
              f"{m['knee_over_ankle']:>+10.2f} {m['front_elbow_angle']:>4.0f}° {m['torso_lean']:>4.0f}° "
              f"{m['arm_lead']:>+8.2f}s {m['back_slide']:>+6.2f} {m['heel_lift']:>+5.2f}  "
              f"{', '.join(notes) if notes else 'looks good'}")

    if lunges:
        print("\nhand-foot = seconds from front foot starting to move until the arm is extended")
        print("            (negative = arm first, which is what you want)")
        print("slide/heel = how far the back heel slid forward / rose, in leg lengths (0 = planted)")
        print("\nSummary:")
        if leads:
            print(f"  Average hand-foot timing: {np.mean(leads):+.2f}s")
        if not flag_counts:
            print("  No issues flagged with the current thresholds.")
        for note, count in sorted(flag_counts.items(), key=lambda x: -x[1]):
            print(f"  {note}: {count} of {len(lunges)} lunges")


def main():
    ap = argparse.ArgumentParser(description="Analyze fencing lunges from a side-view video.")
    ap.add_argument("video", help="path to the video file")
    ap.add_argument("--model", choices=MODEL_URLS.keys(), default="full")
    ap.add_argument("--no-video", action="store_true", help="don't write the skeleton video")
    args = ap.parse_args()

    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs("output", exist_ok=True)
    out_video = None if args.no_video else os.path.join("output", f"{name}_skeleton.mp4")

    frames, fps = process_video(args.video, get_model(args.model), out_video)
    rows, facing = compute_metrics(frames)
    print(f"Fencer faces the {'right' if facing > 0 else 'left'} side of the frame")

    times = np.array([r["time"] for r in rows])
    sm = {k: smooth([r[k] for r in rows]) for k in METRIC_KEYS}
    lunges = find_lunges(sm, fps)

    save_csv(rows, os.path.join("output", f"{name}_angles.csv"))
    save_plot(times, sm, lunges, os.path.join("output", f"{name}_plot.png"))
    report(times, sm, lunges, fps)
    print(f"\nSaved results to the 'output' folder.")


if __name__ == "__main__":
    main()
