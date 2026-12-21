# Fencing Feedback Engine

A computer vision tool that analyzes video of a foil fencer's lunges and gives technique feedback, measured frame by frame.

Film yourself from the side, run the script, and it finds every lunge and reports:

- **Hand before foot:** whether your arm extends before your front foot moves (a core foil fundamental)
- **Back foot stability:** whether your back foot slides forward or your heel lifts off the floor
- **Front knee position:** whether your knee drifts past your ankle at full extension
- **Depth, back leg straightness, arm extension and torso lean** at the moment of landing

![Back foot sliding during a lunge](examples/back_foot_slide_lunge1.png)

## How it works

1. **Pose estimation.** Each frame goes through [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker), which finds 33 body keypoints (hips, knees, ankles, heels, wrists, etc).
2. **Fencing measurements.** The script works out which way the fencer is facing and which leg and arm are in front, then computes joint angles and positions. Distances are measured in *leg lengths*, so results don't depend on camera distance or the fencer's height.
3. **Lunge detection.** A lunge shows up as a stretch where the stance is much wider than en garde position. For each one the script finds three moments:
   - **start:** the front foot begins to move
   - **kick:** widest stance, with the front leg still in the air
   - **landing:** the deepest point, where form is measured
4. **Rule-based feedback.** Measurements are compared against thresholds (in `RULES` in the script) to flag common faults.

![Lunge analysis plot](examples/lunges5_plot.png)

## Example findings

From two of my own practice sessions:

| Metric | Session 1 (30fps) | Session 2 (60fps) |
|---|---|---|
| Lunges detected | 18 | 13 |
| Avg. hand-foot timing (negative = arm first) | +0.30s | +0.12s |
| Back leg straight at landing | 18/18 | 12/13 |
| Back foot slid forward | not measured yet | 13/13 |

Adding the back-foot check turned up a habit that hadn't been flagged before: the back foot slides forward 20–45 cm as I land and sometimes my heel comes off the ground. This marks an overextended lunge. It is worth noting that in Session 2 I was much more focused on getting my arm extended before the kick and push of the lunge. 

![Heel lift on an overextended lunge](examples/lunge12_heel_lift.png)

## Setup

Requires Python 3.9–3.12.

```
pip install -r requirements.txt
```

## Usage

Film from the side, with the camera roughly perpendicular to the direction you lunge, your whole body in frame, and 60fps if your phone supports it. Also ensure your body is well lit and do not wear baggy clothes that obscure your joint locations. 

```
python analyze_lunges.py my_lunges.mov
python analyze_lunges.py my_lunges.mov --model heavy    # slower, more accurate
python analyze_lunges.py my_lunges.mov --no-video       # skip the skeleton video
```

The pose model downloads automatically on the first run. Results are saved to `output/`:

- `*_skeleton.mp4`: the video with the detected skeleton drawn on
- `*_plot.png`: knee angles, elbow angle and stance width over time
- `*_angles.csv`: every measurement for every frame

A per-lunge table and summary print in the terminal.

## Development notes

- **Measuring at the right moment.** The first version measured each lunge at its widest stance, which turned out to be the kick, when the front foot is still in the air. Checking the numbers against the actual video frames showed this, and the fix was to measure at the deepest point after the kick.
- **Validating against video.** When the back-foot check flagged all 13 lunges, I confirmed it on the video frames before trusting it.

## Limitations

- A single side-view camera can't see sideways motion, such as the back foot rolling onto its edge.
- The blade isn't tracked. The analysis covers body mechanics only.
- The thresholds in `RULES` are starting estimates and need validating with a coach.

## Roadmap

- [ ] Streamlit web app: upload a video, see the feedback in the browser
- [ ] Track progress across sessions
- [ ] Validate against coach-labeled lunges and report agreement
- [ ] Detect other actions (advance, retreat, recovery)
