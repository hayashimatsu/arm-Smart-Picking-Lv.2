# Smart Picking Arm: Sorting a Random Pile of 26 Parts

**English** | [繁體中文](README-zh.md) | [日本語](README-ja.md)

---

## 1. From 8 upright parts to a random pile of 26: what changed

A 6-axis arm with a depth camera on its wrist faces a basket of **26 pipe fittings of three kinds, dropped in at random, overlapping and tilted in any direction**. Using **only the wrist depth camera, joint angles, and the gripper's own feedback (no part CAD models, no simulator ground truth)**, it decides the picking order, switches grasp poses, avoids the basket walls and neighbouring parts, and sorts every part into the red, blue, or yellow bin until the basket is empty.

<p align="center">
  <img src="outputs/demo/scene_compare.png" width="760" alt="Scene comparison: Lv.1 (Previous version) with 8 upright parts on the left, Lv.2 (This version) with a random pile of 26 parts on the right">
</p>

| | Lv.1 (Previous version) | Lv.2 (This version) |
|---|---|---|
| **Source basket** | **8 parts** per basket, upright and well-spaced | **26 parts** per basket, dropped in waves into a random 3D pile |
| **Part poses** | Almost upright, with little occlusion or crowding | Any tilt, upside-down, pressed together, against the wall, or partly hidden |
| **Grasping** | Mostly a single top-down grasp | Switches grasps by part and pose: gripping the tube, gripping both tube ends, placing one finger in the bore, gripping the plate sides, or approaching with a tilted wrist |
| **Sensing and collision limits** | Basic clearance check | **Real sensors only, no CAD**; 3D collision checking for the whole hand and arm links; the camera's view of its own fingers is filtered out of the depth image |
| **Error handling** | On any failure, return to the start and rescan; skip after repeated failures | Re-check before descending, perform a short tug test when lifting, and **lift in place and look again** after a failure or drop; a part that keeps failing moves to the back of the queue and is never abandoned |
| **Placing in the bin** | Places parts at a fixed spot in an empty bin | Scans the bin height while carrying and places the part on a free spot on the bin floor |

| Item | Specification |
|---|---|
| **Arm** | Yaskawa Motoman NEXT NHC12 (6 axes) |
| **Gripper** | Robotiq 2F-85 (85 mm max opening; finger position and contact/slip read through a realistic feedback layer) |
| **Wrist camera** | Intel RealSense D455 (left side of the wrist, 640 × 480 RGB + depth) |
| **Parts and bins** | Three pipe fittings (half black, half galvanised, 26 per basket): `flange_round` → red bin, `bracket_mid` → blue bin, `bracket_end` → yellow bin |
| **Simulation and detection** | NVIDIA Isaac Sim 6.0 (`scenes/lab_cell_g1.usda`); instance segmentation uses an existing frozen model (this page focuses on grasp decisions and motion) |

---

## 2. A full run, seen through the wrist camera

The video below shows one complete run of 26 parts, **viewed entirely through the wrist depth camera** — the only image the arm has when making decisions. The caption at the bottom labels every attempt: attempt number, part type, detected pose, chosen grasp, and outcome (successes, drops, and deliberate "don't grasp, look again" decisions are all shown as they happened).

The initial pile is generated with `layout_pile(seed=12, n=26)` (`seed` is the random seed: it determines which parts appear, where they land, and how they fall; the same `seed` reproduces the exact same pile). The video plays at 1.5× simulation time; the results of this run are reported in section 5.

<p align="center">
  <a href="https://drive.google.com/file/d/1SrwaMMzeLtHaNsU-UM9c840whW8KOrlr/view?usp=sharing">
    <img src="outputs/demo/sort_s12_wrist_thumb.jpg" width="760" alt="Click to play: full run of 26 parts, seed=12 (wrist camera, 1.5x)">
  </a>
  <br><sub>Click to watch on <a href="https://drive.google.com/file/d/1SrwaMMzeLtHaNsU-UM9c840whW8KOrlr/view?usp=sharing">Google Drive</a> (640×508, 100 s, 1.5×, 18 MB; local file: <a href="outputs/demo/sort_s12_wrist.mp4"><code>outputs/demo/sort_s12_wrist.mp4</code></a>)</sub>
</p>

---

## 3. Picking flow

Every part goes through the same five-step loop; if anything goes wrong at any step, the arm lifts in place and looks again instead of returning to the start:

<p align="center">
  <img src="outputs/demo/flow_simple.png" width="900" alt="Picking flow: look, plan, check, grasp, place; on failure, lift in place and look again">
</p>

| Step | What it does | If something is wrong |
|---|---|---|
| **1. Look** | Scan the basket from above and estimate each part's pose from the point cloud | — |
| **2. Plan** | Choose the easiest part and its grasp; check that the fingers and arm links will not hit the basket wall or neighbouring parts | If the top candidates are all blocked, keep evaluating the remaining parts |
| **3. Check** | Hover 6 cm above the target and re-check with the depth camera: is it still there at the expected height? | If not, abort the descent; lift in place and look again |
| **4. Grasp** | Descend slowly, close the gripper, and perform a short tug test while lifting | If not held securely, release, lift in place, and look again; the part moves to the back of the queue |
| **5. Place** | Carry the part to the matching bin, scanning the bin height along the way, and place it on a free spot on the bin floor | If it drops on the way (the gripper reports a sudden change in finger position), stop carrying, lift in place, and look again |

**Four decision rules:**
1. **Easy parts first, but never give up on hard ones**: prioritise unobstructed, uncrowded parts to clear space; parts that fail move to the back of the queue and are retried once their surroundings are clear.
2. **Check for collisions before reaching in**: not just the fingertips — the entire gripper and arm links are checked against the basket walls in 3D; if a neighbour is in the way, rotate the wrist to find a gap.
3. **Look again before descending; no blind grasps**: if the target was just bumped or was a false detection, do not descend and close.
4. **Real sensors only**: pose estimation, width checks, and slip/drop detection all come from the wrist depth camera, joint angles, and gripper feedback — no simulator ground truth and no part CAD models.

---

## 4. Choosing a grasp from the pose: examples from a real pile

The same part can appear in many different poses within a pile. The arm switches grasps based on what the point cloud shows: which way the tube points, whether the plate faces up or down, and how much clearance is available around it. The table below summarises the 22 first-try grasps from the run in section 2:

| Part | Pose seen in the point cloud | Grasp used | Count in this run |
|---|---|---|---:|
| **flange_round** (red bin) | Tube pointing up | Grip the outside of the tube | 2 |
| | Tilted | Tilt the wrist and approach along the tube | 2 |
| | Upside-down (disc up, tube hidden) | One finger in the centre bore, one on the rim | 3 |
| **bracket_mid** (blue bin) | On its side or lying flat | Grip across the centre tube (changing direction if needed) | 6 |
| | Upside-down (plate up) | Grip both ends of the tube | 2 |
| **bracket_end** (yellow bin) | Tube up, lying flat, or tilted | Grip the tube (tilted wrist when the part is tilted) | 6 |
| | Upside-down (plate up) | Grip both sides of the plate | 1 |

### Three parts × three poses (9 clips from the real pile)

All nine clips show **grasps that actually occurred while sorting the 26-part pile**, rather than a single part staged and filmed separately. They are wrist-camera footage at 1× simulation time. Each clip starts as the arm arrives above the target, shows the gripper closing and lifting, and ends with the part held above its matching bin. The clips are taken from two runs with the same `seed=12` initial pile, so the part poses are similar.

| Part | Pose 1 | Pose 2 | Pose 3 |
|---|:---:|:---:|:---:|
| **flange_round**<br>(red bin) | **Tube up → grip the tube**<br>![flange_round, tube up](outputs/demo/s12_flange_upright.gif) | **Tilted → wrist follows the tube**<br>![flange_round, tilted](outputs/demo/s12_flange_tilted.gif) | **Upside-down → finger in bore + rim**<br>![flange_round, upside-down](outputs/demo/s12_flange_bore.gif) |
| **bracket_mid**<br>(blue bin) | **Lying flat → grip across the tube**<br>![bracket_mid, lying flat](outputs/demo/s12_mid_flat_cross.gif) | **On its side → grip across the tube**<br>![bracket_mid, on its side](outputs/demo/s12_mid_side.gif) | **Upside-down → grip both tube ends**<br>![bracket_mid, upside-down](outputs/demo/s12_mid_ends.gif) |
| **bracket_end**<br>(yellow bin) | **Tube up → grip the tube**<br>![bracket_end, tube up](outputs/demo/s12_end_upright.gif) | **Tilted → wrist tilted 18°, grip the tube**<br>![bracket_end, tilted](outputs/demo/s12_end_tilted.gif) | **Upside-down → grip the plate sides**<br>![bracket_end, upside-down](outputs/demo/s12_end_plate.gif) |

### The hand turns to match the part: 3D view from the depth point cloud

As the gripper closes, its fingers often block the wrist camera's view, so the 3D geometry of each grasp is visualised from the depth point cloud instead. The nine cells match the nine clips above: coloured dots are the points observed on that part by the depth camera during the top-down scan (colour = height above the basket floor), orange boxes are the two closed fingers, the red double arrow is the closing direction, and the dashed black arrow is the gripper's final approach path. As the tube orientation changes, the gripper's tilt and closing direction adapt accordingly. Each cell uses its own viewing angle so the grasp is easy to see (noted in each subtitle). The figure uses only the camera point cloud and the arm's own joint pose — no part CAD and no simulator ground truth.

<p align="center">
  <img src="outputs/demo/s12_grasp_3d.png" width="900" alt="3D view of the nine grasps: part point cloud, finger positions, closing direction and approach path">
</p>

One more typical decision — when the tube faces away from the arm, approach from the opposite side:

<p align="center">
  <img src="outputs/demo/s12_flange_reverse.gif" width="320" alt="flange_round with its tube facing away from the arm, gripped from the opposite side and placed into the red bin">
  <br><sub>When the flange's tube points away from the arm, the wrist moves around to the opposite side, tilts 29° the other way, grips the tube, and places the part in the red bin.</sub>
</p>

---

## 5. Current results and what still needs work

Results for the run in section 2 (initial pile: `layout_pile(seed=12, n=26)`, measured in simulation time):

| Correct bin | Average per part | Left in basket | Wall hits | Dropped in carry | Empty grasps | Bad placements |
|---:|---:|---:|---:|---:|---:|---:|
| **26 / 26** | **6.29 s** (wall-clock time: 9.88 s) | **0** | 1 | 4 | **0** | **0** |

There were 29 attempts in total: 22 succeeded on the first try, 4 were dropped during carry, 1 was released after a failed tug test, and 2 were deliberately aborted because the pre-descent check did not match. Here is how the current picking routine responds (numbers in parentheses correspond to the attempt numbers in the video captions):

| Situation | Current response and effect |
|---|---|
| **Target moved or height mismatch** (attempts 5, 18) | Re-check at hover height; if it does not match, abort the descent, lift in place, look again, and move on to the next part. Skipped parts are retried later (the part from attempt 5 was picked on attempt 16). **0 empty grasps** across the entire run. |
| **Gripped but not secure** (attempt 8) | If the tug test fails while lifting, release it instead of risking a drop during carry; the same part was picked on attempt 22. |
| **Dropped during carry** (attempts 4, 13, 20, 27) | When the gripper reports a sudden change in finger position, stop carrying and lift in place to look again, without flying back to the start. All 4 parts fell into the correct bin, but they are still counted as errors. |
| **Placing in the bin** | Scan the bin height while carrying and place the part on an open spot on the bin floor; all 22 placements landed cleanly on free floor space (**0 bad placements**). |
| **Parts against the wall or facing away** | Parts against the wall are pulled away from the wall before lifting; when the tube faces away, the wrist moves around and approaches from the opposite side (see clip in section 4). |

**Still to improve:**
- **Cycle time**: 6.29 s per part on average; the target is 5.0 s, leaving about 1.3 s to shave off.
- **Drops during carry**: 4, all occurring on tilted grasps (wrist tilted 29°–47°); this is the top priority for the next fix.
- **Wall hits**: 1 light wall contact remains.
- **Consistency across initial piles**: the table above reflects a single seed; meeting all targets consistently across multiple different `seed` piles has not yet been achieved.

---

## 6. Usage and project layout

### Prerequisites & YOLO environment setup

- **Environment**: Linux (uses `/dev/shm` for low-latency frame transfer), an NVIDIA GPU with CUDA, **NVIDIA Isaac Sim 6.0**, and internet access on first launch (the scene loads Isaac Sim online assets for the D455 camera, packing table, and container textures).
- **Build the standalone YOLO inference environment** once before running `sort()` (requires [`uv`](https://docs.astral.sh/uv/)):

```bash
LOCK=requirements.basket.lock.txt bash features/yolo/setup_yolo_env.sh
```

This creates `features/yolo/.venv` (configured in `features/config.json`) without modifying Isaac Sim's built-in Python.

### Running in Isaac Sim

Open the scene `scenes/lab_cell_g1.usda` in Isaac Sim 6.0 and load the entry script in the Script Editor:

```python
exec(open("/path/to/project/demo_start.py").read())
```

| Command | Description |
|---|---|
| `layout_pile(seed=12, n=26)` | Drop 26 parts in waves to build a reproducible random 3D pile from the given `seed` |
| `sort()` | Start autonomous scanning, grasping, verification, and sorting until the source basket is empty |

### Main folders

| Path | Contents |
|---|---|
| `demo_start.py` | Isaac Sim entry point; loads `layout_pile()`, `sort()`, and other commands |
| `features/` | Runtime modules: `camera/` (D455 capture, self-masking, tracking), `yolo/` (detection server and env setup), `grasp/` (closed-loop grasp execution), `motion/` (IK, trajectories, Robotiq feedback layer), `sort/` (whole-basket scheduling) |
| `lab/` | Core planning: `cloud_grasp.py` (multi-mode grasp planning and safety checks), `pose_from_cloud.py` (CAD-free pose estimation from the point cloud), `place_lowest.py` (free-spot placing), `pile_layout.py` (26-part pile generation), `arm_fk.py` (FK/IK and link clearance) |
| `scenes/`, `assets/`, `parts/` | Isaac Sim scene, robot/work-cell assets, and USD models of the three parts |
| `yolo/` | Frozen YOLO instance-segmentation weights (`last.pt`) |
| `outputs/demo/` | Images, GIFs, and video used on this page |
