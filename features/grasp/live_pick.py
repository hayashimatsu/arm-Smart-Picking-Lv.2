"""features/grasp/live_pick.py -- phase 2: video-mode perception + continuous pick-and-place.

  * No detect() photo stops: the wrist D455 streams (lab/live_perception.py); the arm goes to view A once, the tracker fills in
    within ~1 s, then every pick uses the CURRENT tracks.
  * While the arm flies to the next object, the end point is corrected live from the track (retarget), so a stale or biased
    first estimate does not matter.
  * While an object is held (grasp -> release) the tracker is paused (a lifted object would look like a new object).
  * Records an annotated wrist video (class, confidence, world xyz, distance) -> outputs/lab/live/<run>/wrist.mp4.

    exec fast_pick.py, live_perception.py, live_pick.py ; start_live("sphere")
Result: outputs/lab/live/<time>/result.json
"""
import asyncio, builtins, collections, datetime, json, math, os, subprocess, threading, time, traceback
import numpy as np

LROOT = ROOT
_LP_DIR = os.path.dirname(os.path.abspath(__file__))     # 11/13 features/: this file's own folder, taken at load time (the shared namespace __file__ later becomes sort_parts.py)
LOUT = os.path.join(LROOT, "outputs", "lab", "live")


def _lab_yaws(fp, _orig=None):
    """Wrist angles to try (lab only; the original planner keeps its own list): circle as before; rectangle: across the short side, then every 10 deg around it
    (nearest first, up to +-80), then across the long side. The width across the fingers must still be <= 70 mm, so a long block only allows small angles."""
    if fp[0] == "circle":
        return _orig(fp)
    n = fp[3] + 90.0
    return [n] + [n + s * a for a in range(10, 81, 10) for s in (1, -1)] + [n + 90.0]


def finger_span_neighbors(planner, xy, yaw_deg, gap_m, others, margin=None):
    """11/10. Neighbours (track ids) inside the area the two OPEN fingers span at view A planning: one rectangle over both finger boxes and the
    gap between them (+ margin, the planner's clearance), tested with the planner's own blocked_by on the view-A objects."""
    m = planner.CLEARANCE_M if margin is None else margin
    span = planner._rect_corners(np.asarray(xy, float), (gap_m + 2 * planner.FINGER_THICK_M + 2 * m, planner.FINGER_WIDTH_M + 2 * m), yaw_deg)
    return planner.blocked_by([span], others)


def approach_va(cfg, part):
    """W15 (pure; Lin 11/17 "the three at task-07's top level"): (vmax, amax) of one slow approach part from P["approach"]: "descent" (straight down
    to the grasp) uses descent_v / descent_a, "place" (straight down to the place) uses place_v / place_a; a part without its own keys (lift_slow,
    extract, lift_slow_tug) and a cfg without them use v / a as before."""
    cfg = cfg or {}
    return cfg.get(part + "_v", cfg.get("v")), cfg.get(part + "_a", cfg.get("a"))


def approach_legs(cur_p, end_p, transit_z, top_z, q_end, fillet, fillet_down, cfg=None, rotate=False, part="descent"):
    """11/10 E (pure): the legs from the IK target cur_p down to end_p (a grasp point or a place point).
    cfg None and rotate False -> ONE leg, exactly the path of before: (up to transit_z if lower) -> above end_p at transit_z (corner rounded by fillet_down) -> end_p,
    the hand turning to q_end along the whole path (so it is still turning on the way down).
    Else -> leg 1 'fast': the same corner path but ending at pre_z = top_z + pre_above_m above end_p, with the full turn to q_end;
            leg 2 'slow': straight down to end_p, no turn, its own trapezoid (W15: approach_va(cfg, part): part "descent" for a grasp, "place" for a
            place; None = the normal speed)."""
    pts, rad = [], []
    if cur_p[2] < transit_z - 0.02:
        pts.append([cur_p[0], cur_p[1], transit_z]); rad.append(fillet)
    pts.append([end_p[0], end_p[1], transit_z]); rad.append(fillet_down)
    if not cfg and not rotate:
        pts.append(list(end_p)); return [dict(pts=pts, radii=rad, q=q_end, vmax=None, amax=None, part="all")]
    cfg = cfg or {}
    pre_z = min(transit_z, max(float(top_z) + cfg.get("pre_above_m", 0.04), float(end_p[2])))
    pts.append([end_p[0], end_p[1], pre_z])
    v_, a_ = approach_va(cfg, part)
    return [dict(pts=pts, radii=rad, q=q_end, vmax=None, amax=None, part="fast", pre_z=pre_z),
            dict(pts=[list(end_p)], radii=[], q=q_end, vmax=v_, amax=a_, part="slow", pre_z=pre_z)]


# S2c-2 (Lin 2026-12-15 DECISIONS head point 9 (b), point 12 (b)(c)): before the slow descent the hand stands at the pre height (part top + pre_above_m) and
# looks once more with the wrist camera's depth: is there still a part under the grasp point? Numbers measured offline in tests/test_s2c2_pre_confirm.py
# (finger mask over the target's top face at pre_above_m 0.06, finger >= 30 deg) and in the seed 12 smoke; no CAD, no truth, no blob_near (a neighbour passes it).
PRE_CONFIRM_RADIUS_M = 0.030       # circle round the real descent point; Lin 2026-12-15 point 12 (c) window 20-30 mm, its upper end (S2c-2c): the three part classes carry a tube (outer r 30-30.7 mm, inner r 25 mm, grasped with the TCP on the tube axis, top face at top_z), and a 20 mm circle sat inside the empty bore (0 of 39 near-axis checks passed). Known trade-off: a neighbour reaching into the 20-30 mm ring can count as the target
PRE_CONFIRM_BAND_M = (0.020, 0.020)  # counted heights: target top_z - 0.020 .. top_z + 0.020 (the table / basket floor and lower parts are below, taller neighbours above)
PRE_CONFIRM_MIN_PTS = 300          # depth points in that circle and band (about 85 mm2 of top face at 0.168 m); the finger mask at >= 30 deg leaves >= 920 of them on an 8 mm wide top face, a bare floor / lower part / nothing leaves 0
PRE_CONFIRM_WAIT_S = 0.3           # sim seconds the sim keeps running for one new still frame (never paused); none -> "no frame" counts as not confirmed
PRE_CONFIRM_LIFT_CAM_H_M = (0.40, 0.62)    # the lift ends with the camera in the detection gate's view heights (live_perception.detection_gate view_h)
PRE_CONFIRM_LIFT_CAM_TOP_M = 0.545         # S2c-2b: first (highest) camera height over the table tried for the lift = view A (TCP z 1.0419)
PRE_CONFIRM_LIFT_CAM_LOW_M = 0.42          # lowest tried; inside the gate (0.40) with a 2 cm margin
PRE_CONFIRM_LIFT_INWARD_STEP_M = 0.01      # no height reachable over the descent xy: move toward the arm base this much per step
PRE_CONFIRM_LIFT_INWARD_MAX_M = 0.30       # ... at most this far; then RuntimeError (no other fallback)
PRE_CONFIRM_LIFT_IK_POS_M = 0.001          # reachable = IK residual <= 1 mm and <= 0.5 deg (the S2 rule, lab/cloud_grasp._s2_pick)
PRE_CONFIRM_LIFT_IK_ROT_DEG = 0.5
PRE_CONFIRM_CAM_ABOVE_TCP_M = 0.108        # camera height over the table = TCP z + 0.108 - table_z (view A: 1.0419 -> 0.545 m with table_z 0.6047)
PRE_CONFIRM_LIFT_CORNER_M = 0.03           # corner radius between the straight-up and the sideways part of a lift leg


def pre_confirm_center(cur_t, g_, tilt_pre=None):
    """S2c-2 (pure): the xy the slow descent will really go to. Straight down: the IK target after the fast leg (cur_t xy, not the planned end_xy);
    tilted hand: g_ + (cur_t - tilt pre point), the same shift run_live uses for the tilted slow leg."""
    if tilt_pre is None:
        return [float(cur_t[0]), float(cur_t[1])]
    return [float(g_[0]) + float(cur_t[0]) - float(tilt_pre[0]), float(g_[1]) + float(cur_t[1]) - float(tilt_pre[1])]


def pre_confirm_decide(stats, min_pts=PRE_CONFIRM_MIN_PTS):
    """S2c-2 (pure): stats = Live.fg_query(...) or None. -> (ok, reason): ok only with >= min_pts depth points inside the circle AND the height band;
    otherwise the reason names what was missing (no frame / nothing in the circle / points only outside the band / too few)."""
    if stats is None:
        return False, "no frame"
    if stats["n_band"] >= min_pts:
        return True, "target depth points present"
    if stats["n_in"] == 0:
        return False, "no depth points in the circle"
    if stats["n_band"] == 0:
        return False, "depth points in the circle, none at the target height"
    return False, "too few depth points at the target height"


# M2a-fresh (Lin 2026-12-17 GOAL section 2 point 3 + section 1.2 point 4; DECISIONS #14(d): the comparison height must be one the newest depth confirmed; #20(b) Lin: a plan made
# before the carry is kept unless that part was touched). A grasp plan whose points were seen BEFORE the last grasp / carry drop / failed grasp near it is stale: the pile
# slumped, the part may sit lower or elsewhere. It is never descended on: the hand looks again (in place, over the part) and plans again. Looking again is not a failure and no part
# is skipped or given up because of it.
FRESH_NEAR_M = 0.10                # DECISIONS #24(f) Lin 2026-12-17: a disturbance (grasp close, carry drop, failed grasp) within this xy distance of the target makes older points stale
TOPZ_DRIFT_MAX_M = 0.010           # DECISIONS #24(f) Lin 2026-12-17: at the pre height the measured top face (median z of the depth points in the circle and band) may differ from what the plan's own points
                                   # show in that same circle and band by at most 1 cm; more -> look again. Basis (tests/m2a_fresh_replay.py, S3-final 5 runs, 132 pre-confirms with fresh points): p99 = 8.2 mm, below 1 cm.
                                   # (Against the bare top_z the p99 is 17.5 mm: a tilted top face sits lower than its highest point, so that is geometry, not noise; the reference is therefore the plan's own circle median)
FRESH_RELOOK_MAX = 2               # looks per choice (stale-points rule): after 2 looks the next step is taken anyway (recorded), so the loop can never spin; not a give-up rule
NOTHING_RELOOK_MAX = 2             # M2b (GOAL section 3 points 1-3): parts are still tracked in the basket but no plan exists -> before the run may end, look again in place from another
                                   # lift point over a still-tracked part and plan every part again, at most this many rounds in a row (reset by any chosen plan). Not a give-up rule: a run that
                                   # is still stuck after the rounds ends with the residue and the reason recorded (nothing_graspable event, result["nothing_relook"])
CORNER_PUSH_SAME_PART_M = 0.12     # M2b-r3 (DECISIONS #24(m)): a bracket_end seen within this xy distance of an earlier push / of the pre-push tube centre is the same part (the push moves it <= ~0.105 m)
DRIFT_RELOOK_MAX_PER_SPOT = 2     # looks caused by the top_z drift rule per spot (2 cm cells); then the descent goes on (recorded)


def nothing_relook_pick(tracks, done_ids, n_done, max_n=None):
    """M2b (pure; GOAL section 3 points 1-3): no plan for any part, but tracks are still in the basket -> which track to lift over for the next in-place look.
    tracks = the still-tracked parts (dicts with "id"); done_ids = parts already picked; n_done = looks already taken in this stuck episode.
    Returns (track, n_left), or None when no track is left (the basket is empty as far as the tracker knows) or the allowed rounds (NOTHING_RELOOK_MAX) are used up.
    The track changes every round (another lift point = another view of the pile). Never a give-up rule: after the rounds the run ends with the residue recorded."""
    max_n = NOTHING_RELOOK_MAX if max_n is None else int(max_n)
    left = [t for t in tracks if t["id"] not in done_ids]
    if not left or n_done >= max_n:
        return None
    return left[n_done % len(left)], len(left)


def disturb_add(events, t, xy, kind):
    """M2a-fresh (pure): events = list of dict(t, xy, kind) on the live.sim_f / 60 axis; appends one event (grasp reached / carry drop / failed grasp) and returns the list."""
    events.append(dict(t=round(float(t), 3), xy=[round(float(xy[0]), 4), round(float(xy[1]), 4)], kind=str(kind)))
    return events


def last_disturb_t(events, xy, near_m=FRESH_NEAR_M):
    """M2a-fresh (pure): the latest event time among the events within near_m (xy distance) of xy; None when there is none."""
    ts = [float(e["t"]) for e in (events or []) if math.hypot(float(e["xy"][0]) - float(xy[0]), float(e["xy"][1]) - float(xy[1])) <= near_m + 1e-12]
    return max(ts) if ts else None


def plan_obs_stale(obs_t, xy, events, near_m=FRESH_NEAR_M):
    """M2a-fresh (pure): True when the planning points' frame time obs_t is earlier than the last disturbance within near_m of the target xy. obs_t None with a disturbance
    on record counts as stale (nobody knows when the points were seen). -> dict(stale, obs_t, last_disturb_t, near_m)."""
    lt = last_disturb_t(events, xy, near_m)
    stale = lt is not None and (obs_t is None or float(obs_t) < lt)
    return dict(stale=bool(stale), obs_t=None if obs_t is None else round(float(obs_t), 3), last_disturb_t=None if lt is None else round(lt, 3), near_m=near_m)


def plan_circle_z(pts, center_xy, radius_m=None, top_z=None, band=None):
    """M2a-fresh (pure): median z of the PLAN's own points (N, 3 world points of the planned track) inside the pre-confirm circle and height band (the same circle / band
    _pre_confirm counts: PRE_CONFIRM_RADIUS_M, top_z - band[0] .. top_z + band[1]) = the height the depth should show again if nothing changed. None when no point falls in."""
    radius_m = PRE_CONFIRM_RADIUS_M if radius_m is None else radius_m; band = PRE_CONFIRM_BAND_M if band is None else band
    if pts is None or top_z is None:
        return None
    a = np.asarray(pts, float).reshape(-1, 3)
    if len(a) == 0:
        return None
    zin = a[(a[:, 0] - float(center_xy[0])) ** 2 + (a[:, 1] - float(center_xy[1])) ** 2 <= float(radius_m) ** 2, 2]
    zb = zin[(zin >= float(top_z) - band[0]) & (zin <= float(top_z) + band[1])]
    return None if len(zb) == 0 else round(float(np.median(zb)), 4)


def topz_drift_decide(z_meas, z_ref, max_m=None):
    """M2a-fresh (pure): the measured top face height (pre-confirm depth points in the circle, z_med) against the plan's reference height (plan_circle_z; top_z when the plan
    has no points): exceeds when |difference| > max_m. -> dict(exceeds, drift_m, max_m)"""
    max_m = TOPZ_DRIFT_MAX_M if max_m is None else max_m
    if z_meas is None or z_ref is None:
        return dict(exceeds=False, drift_m=None, max_m=max_m)
    d = float(z_meas) - float(z_ref)
    return dict(exceeds=bool(abs(d) > max_m + 1e-12), drift_m=round(d, 4), max_m=max_m)


def _quat_wxyz_to_R(q):
    w, x, y, z = [float(v) for v in q]; n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


RELOOK_EDGE_MARGIN_M = 0.08        # S3-B1b: an old track is judged missing / moved by the in-place relook only when its centre lies at least this far (metres on the plane at its depth) inside every image edge: a long bracket whose centre is nearer than that can be clipped by the border drop rule (mask_touches_border) and look missing though it is there. Not measured: no existing constant fits (view A, confirm_view, sees the whole basket); the half length of the longest part is the reason for 8 cm


def relook_stale_tracks(tracks, new_obs, cam, K, shape, track_status_fn, margin_m=RELOOK_EDGE_MARGIN_M, finger_mask=None, tol=0.005, gate=0.03):
    """S3-B1b (pure; Lin 2026-12-16 DECISIONS point 15 (b) wording, applied to the in-place relook only; the same moved / missing rule as confirm_view):
    tracks = live.tracker.tr rows (id, class_name, center, n, picked); new_obs = [(class_name, [x, y, z]), ...] seen by used frames since the arrival;
    cam = position_m / right / up / forward of the camera of the look; K = fx, fy, cx, cy; shape = (H, W).
    A track is judged only when its centre projects at least margin_m (plane metres at its depth) inside every image edge and that disc does not touch
    the finger self-mask; there 'missing' (nothing of its class within gate) or 'moved' (nearest farther than tol, n >= 3) -> to delete.
    Tracks outside the picture, near its edge, under the hand, picked or still 'same' are left alone. -> (stale, judged): stale = rows to delete
    (dict id, cls, why, xy, u, v, dist_center_px, dist_center_m), judged = how many tracks were in the safe middle."""
    H, W = int(shape[0]), int(shape[1])
    pos = np.asarray(cam["position_m"], float); R = np.stack([np.asarray(cam["right"], float), np.asarray(cam["up"], float), np.asarray(cam["forward"], float)], axis=1)
    stale = []; judged = 0
    for tk in tracks:
        if tk.get("picked"):
            continue
        c = np.asarray(tk["center"], float); pc = (c - pos) @ R                      # camera frame: x right, y up, z forward
        if not (pc[2] > 0.05):
            continue
        u = K["cx"] + K["fx"] * pc[0] / pc[2]; v = K["cy"] - K["fy"] * pc[1] / pc[2]
        m_px = K["fx"] * float(margin_m) / pc[2]
        if not (m_px <= u <= W - m_px and m_px <= v <= H - m_px):
            continue                                                                  # outside the picture or near its edge: not judged
        if finger_mask is not None:
            r_ = int(math.ceil(m_px)); r0, r1, c0, c1 = max(0, int(v) - r_), min(H, int(v) + r_ + 1), max(0, int(u) - r_), min(W, int(u) + r_ + 1)
            if np.asarray(finger_mask)[r0:r1, c0:c1].any():
                continue                                                              # the hand hides this place: not judged
        judged += 1
        same_cls = [o[1][:2] for o in new_obs if o[0] == tk["class_name"]]
        why = track_status_fn(tk["center"][:2], same_cls, tol, gate) if tk.get("n", 0) >= 3 else ("same" if any(math.dist(tk["center"][:2], o) <= gate for o in same_cls) else "missing")
        if why in ("moved", "missing"):
            d_px = math.hypot(u - K["cx"], v - K["cy"])
            stale.append(dict(id=tk["id"], cls=tk["class_name"], why=why, xy=[round(float(x), 4) for x in tk["center"][:2]], uv=[round(float(u), 1), round(float(v), 1)],
                              dist_center_px=round(d_px, 1), dist_center_m=round(d_px * float(pc[2]) / K["fx"], 4)))
    return stale, judged


def pre_confirm_lift_target(cur_xyz, base_xy, q0, quat_wxyz, table_z, ik_fn):
    """S2c-2b (pure; ik_fn = lab/arm_fk.ik(Tt, q0) -> (q, pos_err_m, rot_err_rad); no sim truth): where the in-place lift ends.
    1. over the descent xy, camera height over the table from PRE_CONFIRM_LIFT_CAM_TOP_M down to PRE_CONFIRM_LIFT_CAM_LOW_M (1 cm steps, then the
       low value): the highest one whose IK (view A attitude, start = q0 = the reported joint angles) is solved to <= 1 mm and <= 0.5 deg (the S2 rule);
       TCP z = table_z + cam_h - 0.108, never below the current z;
    2. none solves: at camera height LOW, step from the descent xy toward the arm base 1 cm at a time (at most PRE_CONFIRM_LIFT_INWARD_MAX_M) to the
       first xy that solves;
    3. still none: RuntimeError (no other fallback).
    -> dict(point=[x, y, z], cam_h_m, inward_m, ik_pos_mm, ik_rot_deg, n_ik)"""
    R = _quat_wxyz_to_R(quat_wxyz); cur = [float(v) for v in cur_xyz]; n_ik = [0]

    def solve(x, y, z):
        Tt = np.eye(4); Tt[:3, :3] = R; Tt[:3, 3] = [x, y, z]
        _, pe, re = ik_fn(Tt, q0); n_ik[0] += 1
        return bool(pe <= PRE_CONFIRM_LIFT_IK_POS_M and math.degrees(re) <= PRE_CONFIRM_LIFT_IK_ROT_DEG), pe, re

    def z_of(h):
        return max(float(table_z) + h - PRE_CONFIRM_CAM_ABOVE_TCP_M, cur[2])
    hs = []; h = PRE_CONFIRM_LIFT_CAM_TOP_M
    while h > PRE_CONFIRM_LIFT_CAM_LOW_M + 1e-9:
        hs.append(h); h -= 0.01
    hs.append(PRE_CONFIRM_LIFT_CAM_LOW_M)
    for h in hs:
        ok, pe, re = solve(cur[0], cur[1], z_of(h))
        if ok:
            return dict(point=[cur[0], cur[1], z_of(h)], cam_h_m=round(z_of(h) + PRE_CONFIRM_CAM_ABOVE_TCP_M - float(table_z), 4), inward_m=0.0,
                        ik_pos_mm=round(pe * 1000, 3), ik_rot_deg=round(math.degrees(re), 3), n_ik=n_ik[0])
    d_ = np.array([float(base_xy[0]) - cur[0], float(base_xy[1]) - cur[1]]); n_ = float(np.linalg.norm(d_))
    if n_ < 1e-9:
        raise RuntimeError("pre_confirm lift: the descent point is at the arm base, no inward direction")
    d_ = d_ / n_; z = z_of(PRE_CONFIRM_LIFT_CAM_LOW_M)
    for i in range(1, int(round(PRE_CONFIRM_LIFT_INWARD_MAX_M / PRE_CONFIRM_LIFT_INWARD_STEP_M)) + 1):
        m = i * PRE_CONFIRM_LIFT_INWARD_STEP_M; x, y = cur[0] + d_[0] * m, cur[1] + d_[1] * m
        ok, pe, re = solve(x, y, z)
        if ok:
            return dict(point=[float(x), float(y), z], cam_h_m=round(z + PRE_CONFIRM_CAM_ABOVE_TCP_M - float(table_z), 4), inward_m=round(m, 3),
                        ik_pos_mm=round(pe * 1000, 3), ik_rot_deg=round(math.degrees(re), 3), n_ik=n_ik[0])
    raise RuntimeError("pre_confirm lift: no reachable lift point within %.0f cm toward the arm base (%d IK tries)" % (PRE_CONFIRM_LIFT_INWARD_MAX_M * 100, n_ik[0]))


def descent_metrics(rows, top_z, end_xy, low_z):
    """11/10 E (pure, record only): from tcp_log rows (t, TCP xyz, target xyz, finger, target turn to go, TCP turn to go) of one approach:
    the largest sideways TCP-target error and TCP offset from the grasp xy while the TCP is below low_z; the TCP speed (3-D and vertical) and the
    turn still to go when the TCP (open fingertip bottom) passes the part's top face (top_z)."""
    rows = [r for r in rows if len(r) >= 8]
    low = [r for r in rows if r[3] <= low_z]
    out = dict(n=len(rows), n_low=len(low),
               max_lat_err_mm=None if not low else round(1000 * max(math.hypot(r[1] - r[4], r[2] - r[5]) for r in low), 1),
               max_off_grasp_mm=None if not low else round(1000 * max(math.hypot(r[1] - end_xy[0], r[2] - end_xy[1]) for r in low), 1))
    for a, b in zip(rows, rows[1:]):
        if a[3] > top_z >= b[3] and b[0] > a[0]:
            dt = b[0] - a[0]
            out.update(top_cross_t=round(b[0], 3), top_cross_v_mm_s=round(1000 * math.dist(a[1:4], b[1:4]) / dt, 1), top_cross_vz_mm_s=round(1000 * (a[3] - b[3]) / dt, 1),
                       top_cross_turn_to_go_deg=b[9] if len(b) > 9 else None, top_cross_target_turn_to_go_deg=b[8] if len(b) > 8 else None)
            break
    return out


def chain_after_place(ok_pick, slipped, next_touch, have_next):
    """11/10 D (pure): after a place, fly straight to the next part only when the pick was good, the tug test did not slip, the next part is not
    within this grasp's finger range (+ margin) and there is a planned next part. Returns (go_straight, reason to go back to view A or None)."""
    if not ok_pick:
        return False, "pick failed"
    if slipped:
        return False, "slip in the tug test"
    if next_touch:
        return False, "next part within the finger range"
    if not have_next:
        return False, None
    return True, None


def queue_order(objs, base_xy, order_targets):
    """11/10 Q1 (pure, Lin 11/10 rule 1): every part whatever its class, nearest to the arm base first = the planner's own
    order_targets(objs, "any", base_xy) (world-XY distance; it stores o["dist_from_arm_base_m"]). Confidence is not used (rule 5)."""
    return order_targets(list(objs), "any", base_xy)


def queue_pick(ordered, deferred, plan, exclude=()):
    """11/10 Q1 (pure): ordered = parts nearest first (queue_order); deferred = track ids found blocked earlier in this round, in the order
    they were found. The queue = the not-deferred parts in distance order, then the deferred ones (a part blocked at first goes last and is
    planned again when its turn comes). plan(o) -> the planner's dict (ok, ...). Returns (track id, plan, ids newly deferred, queue ids);
    track id None = nothing in the queue is graspable now."""
    by_id = {o["_tid"]: o for o in ordered if o["_tid"] not in exclude}
    queue = [i for i in by_id if i not in deferred] + [i for i in deferred if i in by_id]
    newly = []
    for i in queue:
        pl = plan(by_id[i])
        if pl is not None and pl.get("ok"):
            return i, pl, newly, queue
        if i not in deferred:
            newly.append(i)
    return None, None, newly, queue


def own_bin_after(truth, box_of):
    """11/10 Q3-6 (pure, report only): every part against the bin of ITS class (box_of(name) -> (bin label, bmin, bmax) or None), the same
    inside test as in_basket_after. One run_live of the queue places into several bins; in_basket_after (kept) uses only the last bin."""
    out = {}
    for n, p in truth.items():
        b = box_of(n)
        if b is None:
            continue
        lab_, bmin, bmax = b
        out[n] = dict(bin=lab_, inside=bool(bmin[0] < p[0] < bmax[0] and bmin[1] < p[1] < bmax[1] and p[2] < bmax[2] + 0.02))
    return out


def axis_angle(yaw_deg, dir_deg):
    """11/11 Q4 (pure): angle 0..90 between a closing axis (yaw, symmetric mod 180) and a horizontal direction (deg)."""
    return abs(((float(yaw_deg) - float(dir_deg) + 90.0) % 180.0) - 90.0)


def round_along_yaw(grasp_xy, place_xy, y_now, j6_now, finger_hits, wrist_ok, failed_yaws=()):
    """11/11 Q4 A (pure, Lin "A + B"; flange_slip_review.md): the closing axis along the carry direction grasp -> place (both decided at view A,
    D7). theta and theta + 180 are the same grasp (two equal fingers): fold_yaw takes the one nearer the wrist. Checks, in order:
    a yaw that already failed on this part (a retry must change it), finger_hits(yaw) (the planner's finger boxes vs the view-A neighbours),
    wrist_ok(yaw) (the j6 prediction: grasp, place = grasp, home). Returns (yaw or None, record with the reason when None)."""
    theta = math.degrees(math.atan2(float(place_xy[1]) - float(grasp_xy[1]), float(place_xy[0]) - float(grasp_xy[0])))
    fy = fold_yaw(theta, y_now, j6_now)
    rec = dict(carry_dir_deg=round(theta, 2), a_yaw=fy["yaw"], a_j6_grasp_pred=fy["j6"], a_flipped=fy["flipped"])
    if any(axis_angle(fy["yaw"], f) < 5.0 for f in failed_yaws):
        return None, dict(rec, reason="retry: this yaw failed before on this part")
    hits = finger_hits(fy["yaw"])
    if hits:
        return None, dict(rec, reason="finger blocked", blocked_by=list(hits))
    if not wrist_ok(fy["yaw"]):
        return None, dict(rec, reason="wrist range")
    return fy["yaw"], rec


def round_place_step(bmap, spot, r, yaw_a, gap_open, planner, outline, grasp_xy, base_xy, spot_kw, wrist_ok=None, max_angle=15.0):
    """11/11 Q4 A (place = grasp yaw, no wrist turn in the carry): the spot found at the original yaw if it is still free at yaw_a (smallest gap
    tier, outline + fingers as every place check), else a new search at yaw_a only (pick_spot, offset 0). The carry direction to the spot used
    must stay within max_angle of the closing axis. Returns (spot or None, angle, reason)."""
    tiers = spot_kw.get("gap_tiers") or (0.003,)
    ol_a = None if outline is None else dict(outline, grasp_yaw=float(yaw_a))
    if not spot.get("fallback") and bmap.evaluate(spot["xy"], r, yaw_a, gap_open, planner, gap=min(tiers), outline=ol_a)[0]:
        sp = dict(spot, yaw_deg=round(float(yaw_a), 2), yaw_offset_deg=0.0)
    else:
        sp = bmap.pick_spot(r, yaw_a, gap_open, planner, base_xy, **dict(spot_kw, outline=ol_a, yaw_offsets=(0.0,), yaw_ok=wrist_ok))
        if sp is None:
            return None, None, "no place spot at this yaw"
        sp.update(fallback=False, no_spot=False, box_full=False, via="round_along")
    ang = axis_angle(yaw_a, math.degrees(math.atan2(sp["xy"][1] - grasp_xy[1], sp["xy"][0] - grasp_xy[0])))
    if ang > max_angle:
        return None, round(ang, 1), f"place spot moved: {ang:.0f} deg off the closing axis"
    return dict(sp, outline_used=ol_a), round(ang, 1), None


def round_place_offsets(grasp_yaw, offsets, yaw_ok=None):
    """11/11 Q4 B (pure): place-yaw offsets for a round part ordered by the wrist turn in the carry, |wrap(offset)| = |j6 place - j6 grasp|.
    Each offset and its +-180 twin (the same place for two equal fingers) are candidates; one the wrist cannot take is dropped (before: replaced
    by its twin in place, e.g. +15 -> -165, sort 000121 k3). Duplicates (same wrapped turn) once."""
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    cand = {}
    for off in offsets:
        for d in (off, off + 180.0, off - 180.0):
            w = round(wrap(d), 6)
            if w in cand or (yaw_ok is not None and not yaw_ok(grasp_yaw + w)):
                continue
            cand[w] = w
    return sorted(cand, key=lambda w: (abs(w), -w))


def fold_yaw(theta, y_now, j6_now, lim=195.0):
    """11/10 F1 (pure): the two-finger grasp is the same after a 180 deg turn of the hand. Of theta and theta + 180 pick the one the wrist reaches
    with the smaller turn from the hand's present yaw y_now, keeping joint_6 (j6_now + turn) inside +-lim. Returns (yaw as y_now + turn, turn,
    joint_6 after, flipped = an odd multiple of 180 away from theta). Sort 163014 c4: theta 171.56, y_now 0, j6 41.1 -> -8.44 (joint 32.7, not 212.7)."""
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    best = None
    for m in (0, 1):
        t = wrap(theta + 180.0 * m - y_now); j = j6_now + t
        if abs(j) <= lim and (best is None or abs(t) < abs(best[1])):
            best = (y_now + t, t, j, m == 1)
    if best is None:                                                   # neither fits: the smaller joint excursion
        t0, t1 = wrap(theta - y_now), wrap(theta + 180.0 - y_now)
        t, m = (t0, 0) if abs(j6_now + t0) <= abs(j6_now + t1) else (t1, 1)
        best = (y_now + t, t, j6_now + t, m == 1)
    return dict(yaw=round(best[0], 3), turn=round(best[1], 3), j6=round(best[2], 2), flipped=bool(best[3]))


def drop_detect(samples, thr_counts, window_s=0.2, obj_dropped=False):
    """0b-B09 (pure): drop detection from the gripper report layer only. samples = [(sim t, gPO counts)] during a carry (gPO grows as the finger
    closes). Two signals, the main one first:
      main   = the report layer's object state went 2 (object detected) -> 3 (at target, nothing held) since the carry began (obj_dropped True);
               answered at the last sample.
      backup = gPO closed by >= thr_counts (14 counts = about 2.5 deg) within window_s: the first sample whose gPO is at least thr_counts above
               the smallest value of the last window_s.
    Returns dict(t, delta_counts, delta_deg, signal) with signal "obj_state" or "closing", else None. (Old, in finger degrees: Sort 162023 k1:
    14.9 -> 19.2 deg in 0.15 s = drop; k3: +1.0 deg in 0.6 s = no drop.) delta_deg keeps the old field of drop_in_carry (counts x 47 / 255)."""
    def _rise(i):
        t, f = samples[i]
        return t, f - min(f_ for t_, f_ in samples[:i + 1] if t - t_ <= window_s + 1e-9)
    def _rec(t, d, sig):
        return dict(t=round(float(t), 3), delta_counts=int(round(d)), delta_deg=round(float(d) * 47.0 / 255.0, 2), signal=sig)
    if obj_dropped and samples:
        t, d = _rise(len(samples) - 1)
        return _rec(t, d, "obj_state")
    for i in range(len(samples)):
        t, d = _rise(i)
        if d >= thr_counts:
            return _rec(t, d, "closing")
    return None


def height_gate(tcp_z, plan_z, tol_m):
    """11/10 (pure): before the close, did the TCP reach the planned grasp height? tol_m None = no check (before). A TCP that stays
    higher than plan + tol_m (sort 152950 c8: 27.5 mm, the fingers sat on the wider lower part) must not close: record, back to view A,
    and the retry has to change the grasp (retry_change)."""
    dz = float(tcp_z) - float(plan_z)
    return dict(ok=tol_m is None or abs(dz) <= tol_m, dz_mm=round(1000 * dz, 1), tol_mm=None if tol_m is None else round(1000 * tol_m, 1))


def retarget_target(mode, center_now, center_ref, end0_xy):
    """11/16 W1 (pure): where the descent's leg-1 end point goes when the track is followed (run_live retarget).
    mode None / anything but "delta" = before: the track centre itself (the planned grasp offset from the centre is lost).
    mode "delta": the PLANNED leg-1 end moved by how far the track centre moved since the plan (center_now - center_ref);
    a part that did not move keeps the planned grasp point (C, tilted A, B, W are not at the centre). center_ref / end0_xy None -> as before."""
    if mode != "delta" or center_ref is None or end0_xy is None:
        return center_now[:2]
    return [float(end0_xy[0]) + float(center_now[0]) - float(center_ref[0]), float(end0_xy[1]) + float(center_now[1]) - float(center_ref[1])]


RETARGET_WALL_BAND_M = 0.10                                           # spec03-003b: within this of a source wall the live correction may not move toward it
CLOUD_EVALS_PER_ROUND = 5                                             # P-det (Lin 2026-12-14): the point-cloud round always evaluates this many parts (all when fewer), never cut by the wall clock
CLOUD_HANG_GUARD_S = 30.0                                              # P-det: the only wait limit left for a background plan (hang guard, not a budget; timeout still recorded as error)


def wall_clamp_xy(new_xy, ref_xy, inner, band_m=RETARGET_WALL_BAND_M):
    """spec03-003b (pure): a live retarget end point never moves the hand closer to a source-basket wall that the planned point is within band_m of
    (the plan's wall clearance -- cloud_grasp L3/L4 -- was checked at ref_xy). Per axis: the component toward such a wall is held at ref.
    inner = ((x0, y0), (x1, y1)); None inner / None new_xy -> unchanged. -> (xy, clamped_axes list)"""
    if new_xy is None or inner is None or ref_xy is None:
        return new_xy, []
    out = [float(new_xy[0]), float(new_xy[1])]; hit = []
    for i_, ax in enumerate("xy"):
        lo, hi, r = float(inner[0][i_]), float(inner[1][i_]), float(ref_xy[i_])
        if out[i_] < r and r - lo < band_m:
            out[i_] = r; hit.append(ax + "-")
        elif out[i_] > r and hi - r < band_m:
            out[i_] = r; hit.append(ax + "+")
    return out, hit


def width_gate(mode, closed_mm, planned_mm, short_mm, tol, neighbors, dz_mm=None, height_tol_mm=None):
    """11/10. The width check after the close. mode "abort" = before: out of tolerance -> abort. mode "neighbor": out of tolerance aborts only
    when a neighbour was inside the open-finger span at view A (it may be caught between the fingers); an isolated part goes on (the holding
    and tug tests still decide), the excess is recorded. No contact (closed None) always aborts."""
    hi = planned_mm + tol[1]; lo = tol[0] * short_mm
    out = closed_mm is None or not (lo <= closed_mm <= hi)
    high = dz_mm is not None and height_tol_mm is not None and abs(dz_mm) > height_tol_mm          # 11/10: closed above the planned height
    abort = out if (mode != "neighbor" or closed_mm is None) else (out and (bool(neighbors) or high))
    return dict(mode=mode, out_of_tol=bool(out), abort=bool(abort), limit_mm=[round(lo, 1), round(hi, 1)], closed_mm=None if closed_mm is None else round(closed_mm, 1),
                over_mm=None if closed_mm is None or closed_mm <= hi else round(closed_mm - hi, 1), neighbors=list(neighbors or []), height_dz_mm=dz_mm,
                height_miss=bool(high))


def width_gate_cloud(closed_mm, finger_mm, tol, neighbors):
    """W7 (pure; P["width_from_cloud"]): the width check after the close for a cloud plan, against the width measured in the finger layer
    of the view-A points (lab/cloud_grasp.finger_layer_width), not the 2D outline's short side. Only "no contact" aborts (as width_gate);
    a closed width outside finger_mm -tol[1]..+tol[1] is recorded (over / under, neighbours near), never a reason to let go -- a check stricter
    than Lin's failure definition records only (CLAUDE.md self-check 4; Lin 11/16 "措施夾取的機會不可原諒")."""
    if closed_mm is None:
        return dict(mode="cloud", abort=True, out_of_tol=True, closed_mm=None, finger_mm=finger_mm, why="no contact", neighbors=list(neighbors or []))
    lo, hi = finger_mm - tol[1], finger_mm + tol[1]
    out = not (lo <= closed_mm <= hi)
    return dict(mode="cloud", abort=False, out_of_tol=bool(out), limit_mm=[round(lo, 1), round(hi, 1)], closed_mm=round(closed_mm, 1), finger_mm=round(finger_mm, 1),
                over_mm=round(closed_mm - hi, 1) if closed_mm > hi else None, under_mm=round(lo - closed_mm, 1) if closed_mm < lo else None,
                neighbors=list(neighbors or []), recorded_only=bool(out))


def gave_up_at(failed_keys, xy, max_attempts=3):
    """ISSUE-003c (Lin D2): the part at xy failed MAX_ATTEMPTS times -> gave_up (was: skipped after 2 failures).
    sort's PartFails answers itself; a plain {fk: count} dict counts at the 2 cm key."""
    if not failed_keys:
        return False
    if hasattr(failed_keys, "gave_up"):
        return bool(failed_keys.gave_up(xy))
    return failed_keys.get((round(xy[0] / 0.02), round(xy[1] / 0.02)), 0) >= max_attempts


RETRY_SAME_M = 0.010        # S3-B2 (DECISIONS point 14 (b)): after the in-place relook a same-class track within 10 mm (xy) and RETRY_DZ_M (top height) of the failed attempt's = the part did not move
RETRY_DZ_M = 0.010          # S3-B2: top-height change limit for "did not move" (point 14 (b): 10 mm)
RETRY_NEAR_M = 0.035        # S3-B2: the PartFails.NEAR_M matching radius: within it (but moved) = the same part -> plan that part again; farther = not found, the normal round decides
RETRY_ROUND_ATTEMPTS = 3    # S3-B2 (point 14 (c)): attempts per round (round 1 = failures 1-3, round 2 = failures 4-6; a round starts with every method open)


def retry_find(cands, xy, near_m=RETRY_NEAR_M):
    """S3-B2 (pure): cands = [(track id, centre xy)] of the same class; the one nearest to the failure place xy within near_m -> (id, distance m) or None."""
    best = None
    for tid_, c_ in cands:
        d_ = math.dist([float(c_[0]), float(c_[1])], [float(xy[0]), float(xy[1])])
        if d_ <= near_m and (best is None or d_ < best[1]):
            best = (tid_, d_)
    return best


def retry_round_methods(records, per_round=RETRY_ROUND_ATTEMPTS):
    """S3-B2 (pure): records = the part's PartFails records in time order (PartFails.near) -> (attempts, round index of the next attempt, {method_key failed IN THAT ROUND}).
    Round 1 = failures 1-3, round 2 = failures 4-6; a failure with no method (the "no_alt" record) counts as an attempt but adds no method."""
    n = sum(int(r.get("count", 1)) for r in records)
    rnd = max(0, (n - 1) // per_round); seen = 0; ms = set()
    for r in records:
        if seen // per_round == rnd and r.get("method"):
            ms.add(r["method"])
        seen += int(r.get("count", 1))
    return n, rnd, ms


def retry_runs(n_attempts):
    """S3-B2 (pure, point 14 (c), #17 (b)): this path runs after failure 1, 2, 4, 5 only (3 = to the queue tail, 6 = residue; the normal round decides)."""
    return int(n_attempts) in (1, 2, 4, 5)


def retry_stash_of(q, records):
    """S3-B2 (pure, DECISIONS #20 (a)): what a failed attempt leaves for the next one: the part's place / class / height of THIS attempt (the failure place), the attempts so far,
    the round, the methods that failed in this round (the replan excludes them strictly). No plan / candidates are kept: the retry always plans again from the new view."""
    n, rnd, failed = retry_round_methods(records)
    o = q["obj"]; xy = [float(v) for v in o["center_xyz_m"][:2]]
    return dict(tid=q["tid"], cls=o["class_name"], xy=xy, top_z=o.get("top_z_m"), failed=failed, attempts=n, round=rnd)


def retry_replan_one(cg_, tracks, tid, cam, floor_z, inner, rim, base_xy, ref_yaw, exclude, planner=None):
    """S3-B2 (pure compute, no simulator; run in a thread): plan ONE part again with the methods that failed this round STRICTLY excluded (exclude_methods): no D1 ledger_fallback
    (plan_round's _plan_led falls back to a failed method; here "nothing left" is a result), neighbours and the bracket_mid peer ratio as plan_round does, then the R1a per-candidate
    S2 (cg_["_s2_pick"] over plan["cands"]). cg_ = the lab/cloud_grasp namespace (cgl_lib()).
    -> dict(ok, plan, why, s2, ms): ok False with why "no_candidate" (plan_part found none) / "no_s2_candidate" (every candidate failed S2) / "pre_move_none" (M2c: every candidate had 0 plan points in the pre-height confirm circle; not a failure) / "no_track"; never why "s2" (that was the abandon label)."""
    t0 = time.perf_counter()
    t = next((u for u in tracks if u["id"] == tid and u.get("pts") is not None and len(u["pts"])), None)
    if t is None:
        return dict(ok=False, plan=None, why="no_track", s2=[], ms=0.0)
    top = lambda u: float(u.get("top_z") if u.get("top_z") is not None else np.percentile(np.asarray(u["pts"])[:, 2], 99))
    nbs = [u["pts"] for u in tracks if u["id"] != t["id"] and np.linalg.norm(np.mean(u["pts"], 0)[:2] - np.mean(t["pts"], 0)[:2]) < 0.25]
    kw = dict(base_xy=base_xy, ref_yaw=ref_yaw, exclude_methods=tuple(sorted(set(exclude or ()))))
    mq = cg_["_peer_mq"](t, tracks, cam, floor_z, top)
    if mq is not None:
        kw["mid_ratio"] = mq
    r = (planner or cg_["plan_part"])(t["cls"], t["pts"], cam, floor_z, nbs, inner, rim, **kw)
    r["id"] = t["id"]; r["fails"] = int(t.get("fails", 0) or 0)
    ms = lambda: round(1000 * (time.perf_counter() - t0), 1)
    if r.get("ok") and cg_.get("pre_move_filter") is not None:                # M2c (#24(l) 2): no plan point in the pre-height confirm circle / band -> that candidate is not eligible; none left = no candidate (no PartFails, not a give-up)
        cg_["pre_move_filter"](r, t["pts"], top(t))
        if not r.get("ok"):                                                    # every candidate failed the circle check: NOT "no feasible method" (that one writes a failure in _retry_alt_q); the caller returns None, nothing counted, the normal round plans again
            return dict(ok=False, plan=None, why="pre_move_none", why_counts=r.get("why_counts"), s2=[], ms=ms())
    if not r.get("ok"):
        return dict(ok=False, plan=None, why="no_candidate", why_counts=r.get("why_counts"), s2=[], ms=ms())
    log = []
    if cg_["ENABLE_S2"] and cg_["AF"]["AVAILABLE"]:
        sel = cg_["_s2_pick"]([r], [0])                                      # promotes the first candidate that passes into r (same call as plan_round)
        if sel is not None:
            idx, log = sel
            if idx is None:
                return dict(ok=False, plan=None, why="no_s2_candidate", s2=log, ms=ms())
    r["method"] = cg_["method_key"](r); r["tier"] = cg_["tier_of"](r, r["fails"])
    return dict(ok=True, plan=r, why=None, s2=log, ms=ms())


class LivePicker(FastPicker):
    def __init__(self):
        super().__init__()
        orig = self.planner.candidate_yaws
        self.planner.candidate_yaws = lambda fp, _o=orig: _lab_yaws(fp, _o)
        self._open_margin0 = self.planner.OPEN_MARGIN_M
        self._fb_margin = None                                           # None = the planner's normal 6 mm finger clearance; 0.002 = last-resort tier (a crowded cluster)
        orig_fb = self.planner.finger_boxes
        self.planner.finger_boxes = lambda c, yaw, margin=None, gap_m=self.planner.FINGER_GAP_OPEN_M, _o=orig_fb: _o(
            c, yaw, margin if margin is not None else (self._fb_margin if self._fb_margin is not None else self.planner.CLEARANCE_M), gap_m)

    async def scan(self, live, target, min_s=0.6, max_s=3.0):
        live.finger_deg_fn = getattr(self, "finger_deg_last", None) or getattr(live, "finger_deg_fn", None)      # S2a: the wrist-camera self-exclusion reads the gripper opening through the report layer only (last gPO, degrees)
        t0 = self.f; sync_prev = getattr(live, "sync_scan", False); live.sync_scan = True      # P-det: still scan -> no frame dropped because the worker is busy
        try:
            while True:
                await self.frames(2)
                dt = (self.f - t0) / 60.0
                tk = live.tracks(target, 3)
                if dt >= min_s and tk and all(t["n"] >= 4 for t in tk):
                    break
                if dt >= max_s:
                    break
        finally:
            live.sync_scan = sync_prev
        return live.tracks(target, 3)

    async def _pre_confirm(self, live, center_xy, top_z):
        """S2c-2: at the pre height (after the arrive wait, before the slow leg) is a part still under the descent point? The sim keeps running until a frame SENT
        after the arrival (and with the camera still) is processed, at most PRE_CONFIRM_WAIT_S; then pre_confirm_decide on the depth points in the circle.
        -> record dict(ok, reason, n_in, n_band, ...); the record is the whole evidence (counts, height, frame time, wait)."""
        t_a = live.sim_f / 60.0; t0_f = live.sim_f; st = None
        lo, hi = float(top_z) - PRE_CONFIRM_BAND_M[0], float(top_z) + PRE_CONFIRM_BAND_M[1]
        while True:
            st = live.fg_query(center_xy, PRE_CONFIRM_RADIUS_M, lo, hi, t_min=t_a, max_speed=getattr(live, "max_speed", 0.05))
            if st is not None or (live.sim_f - t0_f) / 60.0 >= PRE_CONFIRM_WAIT_S - 1e-9:
                break
            await self.frames(1)
        ok, why = pre_confirm_decide(st)
        rec = dict(ok=bool(ok), reason=why, center=[round(float(v), 4) for v in center_xy], radius_m=PRE_CONFIRM_RADIUS_M, min_pts=PRE_CONFIRM_MIN_PTS,
                   top_z=round(float(top_z), 4), band=[round(lo, 4), round(hi, 4)], wait_sim_s=round((live.sim_f - t0_f) / 60.0, 3),
                   n_in=None if st is None else st["n_in"], n_band=None if st is None else st["n_band"], z_med=None if st is None else st["z_med"],
                   t_pk=round(float(getattr(self, "f", 0)) / 60.0, 3),    # S2c-2c record only: FastPicker.f time axis (truth_watch / events / tcp_log), not live.sim_f (frame_t)
                   z_in_min=None if st is None else st.get("z_in_min"), z_in_med=None if st is None else st.get("z_in_med"), z_in_max=None if st is None else st.get("z_in_max"),
                   frame_t=None if st is None else round(st["t"], 3), frame_after_arrival_s=None if st is None else round(st["t"] - t_a, 3),
                   cam_speed=None if st is None else round(st["speed"], 4), finger_deg=None if st is None else st["finger_deg"])
        return rec

    def _lift_q0(self):
        """S2c-2b: the reported arm joint angles (rad) = the IK start of the lift reachability check"""
        return [float(v) for v in arm_pose.read_q()]

    def _lift_ik(self, Tt, q0):
        """S2c-2b: lab/arm_fk.ik through the cloud_grasp namespace (the same copy the S2 pre-check uses)"""
        af_ = cgl_lib()["AF"]
        if not af_["AVAILABLE"]:
            raise RuntimeError("pre_confirm lift: lab/arm_fk data files not available (%s)" % af_.get("ERR"))
        return af_["ik"](Tt, q0)

    async def _pre_confirm_fail(self, live, target, k, c, tid, rec, va, table_z, hook=None):
        """S2c-2: the target is not under the descent point. No descent, no close; the ghost track is deleted (no failure count: the part was not tried);
        the hand rises in place to the view A height (camera 0.40-0.62 m over the table), the wrist turns to the view A attitude on the way, the fingers open
        in flight (hook), and the scene is looked at again with scan() (not confirm_view: the small view of a lifted hand would call a part near the basket edge
        missing and delete it). The caller books the attempt (no close) and chooses again."""
        self.mark(f"k{k+1}:pre_confirm_fail", reason=rec["reason"], n_in=rec["n_in"], n_band=rec["n_band"], center=rec["center"], min_pts=rec["min_pts"])
        t_ = next((t for t in live.tracker.tr if t["id"] == tid), None)
        if t_ is not None:
            live.tracker.tr.remove(t_)
        cur_p, _ = self.oc["_pose"]("/World/IKTarget")
        lt = pre_confirm_lift_target(cur_p, arm_pose.base_xy(), self._lift_q0(), va["quaternion_wxyz"], table_z, self._lift_ik)     # S2c-2b: pure IK reachability, no flying to find out
        z_up = lt["point"][2]; pts_ = [[float(cur_p[0]), float(cur_p[1]), z_up]]                                                  # straight up over the descent xy first ...
        radii_ = []
        if lt["inward_m"] > 0:                                                                                                    # ... then sideways toward the base at that height
            pts_.append(list(lt["point"])); radii_ = [PRE_CONFIRM_LIFT_CORNER_M, 0.0]
        t0 = live.sim_f
        await self.fly(pts_, va["quaternion_wxyz"], f"k{k+1}:pre_confirm_up", radii_, on_frame=hook, **degenerate_leg_kw(cur_p, pts_))
        lift_stuck = None
        if (getattr(self, "abort_leg", None) or {}).get("kind") == "stuck":    # the lift itself got stuck: record it, clear the flag so the next part is not stopped by it
            lift_stuck = dict(self.abort_leg); self.abort_leg = None
        await self.arrive(pts_[-1], 0.004, 90, va["quaternion_wxyz"])
        arr_err_mm = round(float(np.linalg.norm(np.asarray(self.tcp()[0], float) - np.asarray(pts_[-1], float))) * 1000, 2)
        arr_f = live.sim_f; t_arr = arr_f / 60.0                                                                                  # S2c-3: arrival time on the live.sim_f axis (proc_log rows are sent-at times on this axis; picker self.f is another axis)
        cam_h_arr = round(float(self.tcp()[0][2]) + PRE_CONFIRM_CAM_ABOVE_TCP_M - float(table_z), 3)                                # S2c-3 record: camera height over the table at arrival = FK TCP z + 0.108 - table_z (not live.last_cam)
        n0 = len(live.proc_log)
        tk = await self.scan(live, target, 0.3, 1.0)
        good = lambda: [r_ for r_ in live.proc_log[n0:] if r_[0] >= t_arr - 1e-9 and r_[2]]                                         # S2c-3: a frame SENT after the arrival, used (camera still) and already processed
        scan_end_f = live.sim_f; ext_s = 0.0
        if not good() and (live.sim_f - arr_f) / 60.0 < 1.0 - 1e-9:
            sync_prev = getattr(live, "sync_scan", False); live.sync_scan = True                                                      # same still-scan switch as scan(): one frame per 0.3 s of sim time, a busy worker is waited for
            try:
                while not good() and (live.sim_f - arr_f) / 60.0 < 1.0 - 1e-9:                                                      # never longer than scan()'s own 1.0 s; the sim keeps running
                    await self.frames(2)
            finally:
                live.sync_scan = sync_prev
            ext_s = (live.sim_f - scan_end_f) / 60.0
            tk = live.tracks(target, 3)
        g_ = good(); used = [bool(r_[2]) for r_ in live.proc_log[n0:]]
        lc = getattr(live, "last_cam", None)
        cam_h = None if not lc else round(float(lc["position_m"][2]) - float(table_z), 3)
        c["pre_confirm_fail"] = dict(rec, lift_z=round(z_up, 4), lift_point=[round(float(v), 4) for v in lt["point"]], lift_cam_h_plan_m=lt["cam_h_m"], lift_inward_m=lt["inward_m"],
                                     lift_ik_pos_mm=lt["ik_pos_mm"], lift_ik_rot_deg=lt["ik_rot_deg"], lift_n_ik=lt["n_ik"], lift_arrive_err_mm=arr_err_mm, lift_stuck=lift_stuck, cam_h_after_lift_m=cam_h, rescan_frames=len(used), rescan_used_frames=int(sum(used)),
                                     rescan_used=bool(g_), rescan_n_tracks=len(tk or []), up_and_look_sim_s=round((live.sim_f - t0) / 60.0, 3),
                                     lift_arrive_t=round(t_arr, 3), rescan_first_used_t=None if not g_ else g_[0][0], cam_h_at_arrive_m=cam_h_arr,
                                     rescan_wait_sim_s=round((live.sim_f - arr_f) / 60.0, 3), rescan_extra_sim_s=round(ext_s, 3))         # S2c-3 records: arrival to end of the look; the part past scan()'s own return
        c["ok"] = False
        c["grip"] = dict(holding=False, theta_contact_pred=None, contact_deg=None, frames=0, skipped="pre_confirm_fail")
        c["finger_deg_at_place"] = None; c["holding_at_place"] = False
        return c

    async def _relook_in_place(self, live, target, k, c, va, table_z, Zt, look_xy, kind, hook=None):
        """S3-B1 (Lin 2026-12-15 DECISIONS point 14 (a), point 13 (b)(c); GOAL section 3 point 1): after a failed grasp (not a pre_confirm failure: that has its own
        _pre_confirm_fail) the hand does NOT fly back to view A; it goes to the lift point over look_xy (the failure place: the hand's xy after abort_up, or the
        grasp xy after a carry failure) that pre_confirm_lift_target computes (camera 0.42-0.545 m over the table, inward <= 30 cm when the IK cannot reach), and waits
        there for a frame SENT after the arrival and already processed (used), at most 1.0 s from the arrival (then it goes on, no part is given up). The flight
        keeps at least Zt (over the source wall top) until it is over look_xy: [cur xy, Zt] first, as rescan_view does. The failed track was already removed by the caller.
        No part is skipped, no extra wait. -> True = looked in place (c["relook_up"] filled); False = the lift point has no IK solution (RuntimeError): the caller
        keeps the old rescan_view to view A (c["relook_up"] has fallback_view_a=True). Written separately from _pre_confirm_fail (that body is pinned by tests)."""
        cur_p, _ = self.oc["_pose"]("/World/IKTarget")
        cur_xyz = [float(look_xy[0]), float(look_xy[1]), float(Zt)]
        lt = None; q0_src = "reported"; err = None
        q_cands = [("reported", self._lift_q0())]
        if getattr(self, "_q_view_a", None) is not None:                                            # the joint angles reported at view A: a second IK start when the hand is far away (over a bin)
            q_cands.append(("view_a", list(self._q_view_a)))
        for src_, q0_ in q_cands:
            try:
                lt = pre_confirm_lift_target(cur_xyz, arm_pose.base_xy(), q0_, va["quaternion_wxyz"], table_z, self._lift_ik); q0_src = src_; err = None
                break
            except RuntimeError as e_:
                err = str(e_)[:200]
        if lt is None:
            c["relook_up"] = dict(kind=kind, look_xy=[round(float(v), 4) for v in look_xy], fallback_view_a=True, error=err); self.mark(f"k{k+1}:relook_fallback", error=err)
            return False
        z_up = lt["point"][2]
        pts_ = [[float(cur_p[0]), float(cur_p[1]), float(Zt)], [float(look_xy[0]), float(look_xy[1]), z_up]]                     # over the wall first (a carry failure starts over a bin), then up over the failure place ...
        radii_ = [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"]), PRE_CONFIRM_LIFT_CORNER_M if lt["inward_m"] > 0 else 0.0]
        if lt["inward_m"] > 0:                                                                                                     # ... then sideways toward the base at that height
            pts_.append(list(lt["point"])); radii_.append(0.0)
        t0 = live.sim_f
        await self.fly(pts_, va["quaternion_wxyz"], f"k{k+1}:relook_up", radii_, on_frame=hook, **degenerate_leg_kw(cur_p, pts_))
        lift_stuck = None
        if (getattr(self, "abort_leg", None) or {}).get("kind") == "stuck":                    # the lift itself got stuck: record it, clear the flag so the next part is not stopped by it
            lift_stuck = dict(self.abort_leg); self.abort_leg = None
        await self.arrive(pts_[-1], 0.004, 90, va["quaternion_wxyz"])
        arr_err_mm = round(float(np.linalg.norm(np.asarray(self.tcp()[0], float) - np.asarray(pts_[-1], float))) * 1000, 2)
        arr_f = live.sim_f; t_arr = arr_f / 60.0
        cam_h_arr = round(float(self.tcp()[0][2]) + PRE_CONFIRM_CAM_ABOVE_TCP_M - float(table_z), 3)                              # camera height over the table at arrival = FK TCP z + 0.108 - table_z
        n0 = len(live.proc_log); i0 = len(getattr(live, "obs_log", []))
        tk = await self.scan(live, target, 0.3, 1.0)
        good = lambda: [r_ for r_ in live.proc_log[n0:] if r_[0] >= t_arr - 1e-9 and r_[2]]                                         # a frame SENT after the arrival, used (camera still) and already processed (point 13 (c))
        scan_end_f = live.sim_f; ext_s = 0.0
        if not good() and (live.sim_f - arr_f) / 60.0 < 1.0 - 1e-9:
            sync_prev = getattr(live, "sync_scan", False); live.sync_scan = True
            try:
                while not good() and (live.sim_f - arr_f) / 60.0 < 1.0 - 1e-9:                                                      # at most 1.0 s from the arrival; the sim keeps running
                    await self.frames(2)
            finally:
                live.sync_scan = sync_prev
            ext_s = (live.sim_f - scan_end_f) / 60.0
            tk = live.tracks(target, 3)
        g_ = good(); used = [bool(r_[2]) for r_ in live.proc_log[n0:]]
        purge = dict(done=False, reason="no_used_frame" if not g_ else "no_camera_data", removed=[], n_removed=0, n_judged=0, margin_m=RELOOK_EDGE_MARGIN_M)       # S3-B1b: the stale-track clear (confirm_view's moved / missing rule) over the middle of the lifted camera's picture
        try:
            lc_ = getattr(live, "last_cam", None); K_ = getattr(live, "K", None)
            if g_ and lc_ and K_ and hasattr(live, "obs_log") and hasattr(live.tracker, "tr"):
                new_ = [(o[1], o[3]) for o in live.obs_log[i0:] if o[0] >= t_arr - 1e-9 and not o[6] and o[7] <= live.max_speed]     # same filter as confirm_view: since the arrival, hand still
                fm_ = None
                try:
                    fm_ = live._self_excl(np.full((480, 640), 1.0, np.float32), lc_.get("finger_deg"))                               # only the finger hull is True (depth 1.0 m is above the self-depth cut)
                except Exception:
                    fm_ = None
                stale_, nj_ = relook_stale_tracks(live.tracker.tr, new_, lc_, K_, (480, 640), track_status, finger_mask=fm_)
                ids_ = {r_["id"] for r_ in stale_}
                for tk_ in list(live.tracker.tr):
                    if tk_["id"] in ids_:
                        live.tracker.tr.remove(tk_)
                purge = dict(done=True, reason=None, removed=stale_, n_removed=len(stale_), n_judged=nj_, margin_m=RELOOK_EDGE_MARGIN_M, n_new_obs=len(new_), finger_mask=fm_ is not None)
        except Exception as e_:
            purge = dict(done=False, reason="error: " + repr(e_)[:160], removed=[], n_removed=0, n_judged=0, margin_m=RELOOK_EDGE_MARGIN_M)
        c["relook_up"] = dict(kind=kind, fallback_view_a=False, stale_purge=purge, look_xy=[round(float(v), 4) for v in look_xy], lift_point=[round(float(v), 4) for v in lt["point"]],
                              cam_h_plan_m=lt["cam_h_m"], cam_h_at_arrive_m=cam_h_arr, inward_m=lt["inward_m"], ik_pos_mm=lt["ik_pos_mm"], ik_rot_deg=lt["ik_rot_deg"], n_ik=lt["n_ik"], q0_src=q0_src,
                              lift_arrive_err_mm=arr_err_mm, lift_stuck=lift_stuck, lift_arrive_t=round(t_arr, 3), used=bool(g_), first_used_t=None if not g_ else g_[0][0],
                              frames=len(used), used_frames=int(sum(used)), wait_sim_s=round((live.sim_f - arr_f) / 60.0, 3), extra_sim_s=round(ext_s, 3),
                              up_and_look_sim_s=round((live.sim_f - t0) / 60.0, 3), n_tracks=len(tk or []))
        return True

    async def _fresh_look(self, live, target, k, va, table_z, Zt, look_xy, hook, shared):
        """M2a-fresh (GOAL section 2 point 3; DECISIONS #14(d)): the chosen part's plan used points seen before the last disturbance near it (plan_obs_stale), so the hand does not go down:
        it looks again over the part, the same in-place look as after a failed grasp (_relook_in_place: lift point over look_xy, camera 0.42-0.545 m over the table, a frame sent after the arrival,
        stale tracks in the middle of the picture deleted, at most 1.0 s). No IK solution for that lift point -> the old look from view A. Nothing is skipped, nothing counted as a failure;
        the caller plans again from the refreshed tracks. -> record dict (the relook_up record, or the view A confirm)."""
        look_c = {}
        relook = self._relook_in_place                                   # the same method the failed-grasp path uses (a second caller, for another trigger)
        if not await relook(live, target, k, look_c, va, table_z, Zt, look_xy, "stale_points", hook):
            cur_p, _ = self.oc["_pose"]("/World/IKTarget")
            await self.fly([[cur_p[0], cur_p[1], Zt], va["position_m"]], va["quaternion_wxyz"], f"k{k+1}:fresh_view", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"])],
                           on_frame=hook, **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt], va["position_m"]]))
            await self.arrive(va["position_m"], 0.004, 90, va["quaternion_wxyz"])
            if shared:
                look_c["confirm"] = await self.confirm_view(live, rescan_target=target)
            else:
                await self.scan(live, target, 0.8, 2.5)
        return look_c

    def choose(self, live, target, tcp_xy, table_z, exclude_ids, failed_keys=None):
        """Plan every tracked target; return the graspable one nearest to tcp_xy."""
        self.look_n = getattr(self, "look_n", 0) + 1                      # engineer round 2 (record): which view-A decision this is (replays)
        if P.get("cloud_grasp"):                                          # 11/16 task-11: point-cloud pose + grasp catalog (lab/cloud_grasp.py); off = as before
            return self._cloud_choose_sync(live, table_z, exclude_ids, failed_keys)
        if P.get("queue") == "distance":                                 # 11/10 Q1: one queue over every class, nearest to the arm base first
            return self._choose_queue(live, table_z, exclude_ids, failed_keys)
        allt = live.tracks(None, 2); self.last_skips = []
        objs = []
        for t in allt:
            o = dict(t["obs"]); o["center_xyz_m"] = [float(v) for v in t["center"]]; o["class_name"] = t["class_name"]; o["_tid"] = t["id"]; o["id"] = t["id"]; objs.append(o)     # id = track id (unique)
        cands = []
        for o in objs:
            if o["class_name"] != target or o["_tid"] in exclude_ids:
                continue
            if gave_up_at(failed_keys, o["center_xyz_m"][:2]):            # ISSUE-003c (Lin D2): was >= 2 failures
                self.last_skips.append(dict(track=o["_tid"], cls=o["class_name"], reason="gave up after 3 attempts")); continue
            tk = next(t for t in allt if t["id"] == o["_tid"])
            if tk["n"] < 3:
                continue
            pl = self.planner.plan_grasp(o, [x for x in objs if x is not o], table_z)
            pl = self._pick_select(o, pl, objs, table_z)                   # 11/11 R5 A1: off = pl unchanged
            pl = self._reach_gate(o, pl)                                   # 11/11 R5 step 2: off = pl unchanged
            if not pl["ok"]:
                self.last_skips.append(dict(track=o["_tid"], cls=o["class_name"], reason=pl["reason"]))
            if pl["ok"]:
                width = next((t["width_mm"] for t in pl["tried"] if abs(t["yaw_deg"] - round(pl["yaw_deg"], 1)) < 0.2), None)
                cands.append(dict(obj=o, plan=pl, width=width, tid=o["_tid"], d=math.dist(pl["tcp_grasp"][:2], tcp_xy)))
        if cands and P.get("choose_rank") == "clear":                   # 11/10 D: the part with the most room around it first (view-A queue)
            room = lambda c: min([math.dist(c["obj"]["center_xyz_m"][:2], o["center_xyz_m"][:2]) for o in objs if o is not c["obj"]] or [9.0])
            return max(cands, key=room), len(objs)
        return min(cands, key=lambda c: c["d"]) if cands else None, len(objs)

    def _pick_select(self, o, pl, objs, table_z):
        """11/11 R5 step 3 A1 (Lin 11/11 rules; task_R5_step3_from_supervisor.md). Both switches off -> pl as it is.
        P["pick_wall_check"]: the planner's own yaw candidates (candidate_yaws, its order), each also checked against the SOURCE basket's inner
          walls (L3: both open fingers along the descent from the pre-grasp, the place_legal idea on the source basket; walls = the source box
          from the stage shrunk by P["pick_wall_m"]); the first that passes; none -> not ok "fingers outside the basket wall".
        P["tilt_grasp"]: every closing yaw 0..175 (5 deg, the wrist turns freely), each: width <= the planner's max; the smallest tilt about the
          CLOSING axis that reaches it (lab/reach_table.py TILT_CLOSE, offline; L1: both pads at the same height); L2 (fix-A1, Lin "OK"): the
          lowest fingertip corner >= the floor (0 mm, recorded), the TCP raised from the planner's z only as far as that needs and never above
          (1) = floor + H/2 (H = the view-A height); fingers clear of the
          view-A neighbours (footprint widened by the lean) and inside the walls (L3, up to the transfer height); z_transfer / whether the
          lab carry height 0.80 is reachable after the turn are recorded (A2 carries at min(0.80, z_transfer), as v1 lowers it). Ranked: smallest tilt, then the narrowest width, then nearest to the planner's yaw.
          A1: a chosen tilt > 0 is NOT executed yet (the motion is A2): not ok "needs a tilted grasp ... (A2)"; tilt 0 -> the plan with that yaw.
        Every decision recorded (self.pick_log[track id], pl["pick_select"]). View-A data only (tracks, the stage's basket box, the offline table)."""
        if not (P.get("pick_wall_check") or P.get("tilt_grasp") or P.get("vertical_tube_rule") or P.get("mid_tube_m1")):
            return pl
        pm_ = self.planner; rt_ = reach_lib(); tilt_on = bool(P.get("tilt_grasp"))
        if not tilt_on and not pl.get("ok"):
            return pl                                                       # wall check only: nothing more to choose from
        fp = pm_.footprint(o); cz = [float(v) for v in o["center_xyz_m"]]; others = [x for x in objs if x is not o]
        top_z = o.get("top_z_m") or (cz[2] * 2 - table_z)
        h_obj = max(0.0, float(top_z) - table_z)                               # 11/11 fix-A1: the part's height seen at view A (L2's H)
        z = float(pl["tcp_grasp"][2]) if pl.get("ok") else max(min(cz[2], top_z - pm_.PAD_CONTACT_M), table_z + pm_.FINGER_DESCENT_M + pm_.FINGERTIP_TABLE_CLEARANCE_M)
        inner = getattr(self, "src_inner", None); rim = P.get("source_rim_z") or getattr(self, "src_rim", None) or 0.6856   # 11/11 A2: the stage's wall top
        base = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        yaw_pl = float(pl["yaw_deg"]) if pl.get("ok") else float(pm_.natural_yaw(fp))
        yaws = [float(y) for y in range(0, 180, 5)] if tilt_on else [((y + 90) % 180) - 90 for y in pm_.candidate_yaws(fp)]
        wrap90 = lambda a: abs(((a + 90.0) % 180.0) - 90.0)
        tried, ok_ = [], []; dy_ = 0.0                                         # ISSUE-001b: no class override turns the plan afterwards any more
        pairs_ = [(y_pl, dy_, None) for y_pl in yaws]                         # (the old bracket_mid +90 / M1-M2 pairs are gone: select_grasp() makes the mid perpendicular)
        own_ = (o.get("_diag_arrays") or {}).get("pts") if P.get("vertical_tube_rule") else None    # 11/11 fix item 2 (1): this part's own view-A points
        raw_ = (o.get("_diag_arrays") or {}).get("pts")                        # whatever rule is on: keep the view-A points for replays (record)
        if raw_ is not None and len(raw_):
            if not hasattr(self, "viewa_pts"):
                self.viewa_pts = {}
            self.viewa_pts[o["_tid"]] = dict(pts=np.asarray(raw_, np.float32), obs={k_: o.get(k_) for k_ in ("class_name", "center_xyz_m", "top_face_size_mm",
                                             "top_face_yaw_deg", "top_z_m", "height_mm", "footprint_size_mm", "footprint_yaw_deg")})   # round 2: kept for replays (record)
            look_ = getattr(self, "look_n", 0)                                  # engineer round 2 (record): every look kept apart (look, track), with every
            if not hasattr(self, "viewa_looks"):                                # detection's fields (not only this one: the neighbours) and the look's
                self.viewa_looks = {}                                           # floor / walls / base, so a replay needs nothing else
            if look_ not in self.viewa_looks:
                self.viewa_looks[look_] = dict(table_z=float(table_z), inner=getattr(self, "src_inner", None), rim=P.get("source_rim_z") or getattr(self, "src_rim", None),
                                               base=getattr(self, "q_base_xy", None),
                                               switches={k_: P.get(k_) for k_ in ("pick_wall_check", "tilt_grasp", "vertical_tube_rule", "mid_tube_m1", "tilt_motion",
                                                                                   "transit_z", "l2_tol_m", "carry_wall_clear_m", "tube_round_min")},
                                               variant=None,                     # ISSUE-001b: no class override (key kept for replays)
                                               objs={str(x["_tid"]): {k_: v_ for k_, v_ in x.items() if not str(k_).startswith("_")} for x in objs}, pts={})
            self.viewa_looks[look_]["pts"][str(o["_tid"])] = np.asarray(raw_, np.float32)
            if P.get("viewa_all_pts"):                                          # 11/11 C2 (record): every detection of this look keeps its points
                for x_ in objs:
                    px_ = (x_.get("_diag_arrays") or {}).get("pts")
                    if px_ is not None and len(px_) and str(x_["_tid"]) not in self.viewa_looks[look_]["pts"]:
                        self.viewa_looks[look_]["pts"][str(x_["_tid"])] = np.asarray(px_, np.float32)
        tube_top = None; rec_tube = None                                        # 11/11 round 2 (supervisor + plan_fix_A1 item 2): the vertical tube from the part's
        if P.get("vertical_tube_rule") and o["class_name"] in ("flange_round", "bracket_end") and own_ is not None and len(own_):   # own view-A top layer
            P_ = np.asarray(own_, float)
            tl_ = P_[P_[:, 2] >= float(np.percentile(P_[:, 2], 99.5)) - 0.010]     # engineer round 2: the top = the 99.5th percentile (a stray high point
            if len(tl_) >= 20:                                                  # cannot pick the layer)
                ws_ = [float(np.ptp(np.percentile(tl_[:, :2] @ np.array([math.cos(math.radians(a_)), math.sin(math.radians(a_))]), [2, 98])))
                       for a_ in range(0, 180, 5)]
                round_ = min(ws_) / max(max(ws_), 1e-9)                         # engineer round 2: an upright tube's top is round (11/11 GUI 120 parts:
                if round_ < P.get("tube_round_min", 0.85):                      # >= 0.924); a lying tube's top band is a strip (~0.63-0.67, estimate)
                    rec_tube = dict(fallback="top layer not round (lying?): the old width rule", round=round(round_, 3), n_top=int(len(tl_)))
                    tl_ = tl_[:0]
            if len(tl_) >= 20:
                wp_ = float(P.get("tube_width_pct", 2))                       # 11/12 W1 (supervisor): 0.5 -> 0.5-99.5 (the ring's sparse ends kept); none = 2-98
                lo_, hi_ = np.percentile(tl_[:, :2], wp_, axis=0), np.percentile(tl_[:, :2], 100 - wp_, axis=0); tc_ = (lo_ + hi_) / 2.0
                tube_top = tl_; rec_tube = dict(centre=[round(float(v), 4) for v in tc_], shift_mm=round(1000 * math.dist(tc_, cz[:2]), 1), n_top=int(len(tl_)),
                                                round=round(round_, 3))
                cz[0], cz[1] = float(tc_[0]), float(tc_[1])                   # grasp the tube's centre (not the whole mask's)
        for i_, (y_pl, dy_p, mode_p) in enumerate(pairs_):
            y = y_pl + dy_p
            if mode_p and fp[0] != "circle":                                    # M1 = closing axis >= 60 deg from the view-A long side, M2 = <= 30 deg
                d_m = wrap90(y - float(fp[3]))
                if (mode_p == "M1" and d_m < 60) or (mode_p == "M2" and d_m > 30):
                    continue
            w = pm_.width_across(fp, y_pl)
            if tube_top is not None:                                           # round 2: the tube's width along this closing axis, from its top layer
                u_ = np.array([math.cos(math.radians(y_pl)), math.sin(math.radians(y_pl))]); pr_ = tube_top[:, :2] @ u_   # y_pl, as the old rule
                w = float(np.percentile(pr_, 100 - wp_) - np.percentile(pr_, wp_)); r_wsrc = "own top layer"   # 11/12 W1: wp_ as the centre
            elif o["class_name"] == "flange_round" or (P.get("vertical_tube_rule") and o["class_name"] == "bracket_end"):   # the vertical tube: the same width at
                w = min(pm_.width_across(fp, yy) for yy in (0.0, 90.0, float(pm_.natural_yaw(fp))))         # every yaw (flange: Q4 interpretation 2; end: fix item 2 (1))
            r = dict(yaw=round(y, 1), width_mm=round(w * 1000, 1))
            if tube_top is not None:
                r["width_src"] = r_wsrc
            if mode_p:
                r["mid_mode_try"] = mode_p
            if dy_p:
                r["plan_yaw"] = round(y_pl, 1)
            tried.append(r)
            if w > pm_.MAX_OBJECT_WIDTH_M:
                r["why"] = "too wide"; continue
            gap = min(pm_.FINGER_GAP_OPEN_M, w + pm_.OPEN_MARGIN_M); tilt = 0; lk = None
            if tilt_on:
                lk = (rt_["tilt_lookup"](cz[:2], y, o["class_name"], rt_["table"], keep080=True) if P.get("keep080") and P.get("tilt_keep")   # 11/12 O2
                      else rt_["tilt_lookup"](cz[:2], y, o["class_name"], rt_["table"]))
                if not lk["ok"]:
                    r["why"] = "reach: " + lk["why"]; continue
                tilt = int(lk["tilt"]); r["tilt"] = tilt
                r["z_transfer"] = lk.get("z_transfer"); r["transit_080"] = bool(lk.get("transit_080"))
                if lk.get("keep080"):
                    r["keep080"] = True                                         # 11/12 O2 record: the kept tilt instead of the lowered carry   # record: A2 carries at min(0.80, z_transfer) (v1 lowers the transfer too)
                zt_l = float(P["transit_z"]) if lk.get("z_transfer") is None else min(float(P["transit_z"]), float(lk["z_transfer"]))     # 11/11 A2: the held part
                r["carry_clear_mm"] = round(1000 * (zt_l - (z - table_z) - rim), 1)          # (bottom = carry z - grasp height above the floor) over the crate wall top
                if r["carry_clear_mm"] < 1000 * (P.get("carry_wall_clear_m", 0.005) + P.get("carry_sag_m", 0.0)):   # 11/12 O1: + the measured sag (none = as before)
                    r["why"] = "carry: the held part would pass too close to / through the crate wall"; continue
            drop = pm_.FINGER_DESCENT_M + rt_["tilt_tip_drop"](tilt)            # 11/11 fix-A1 L2 (Lin "OK"): fingertips >= the floor (0 mm, the margin recorded),
            z_c = max(z, table_z + drop); half_ = table_z + h_obj / 2.0            # pad centre <= (1) = floor + H/2 (H from view A); the TCP may rise inside that
            r["z"] = round(z_c, 4); r["raise_mm"] = round(1000 * (z_c - z), 1); r["floor_mm"] = round(1000 * (z_c - drop - table_z), 1)
            r["pad_minus_half_h_mm"] = round(1000 * (z_c - half_), 1)
            if z_c > z + 1e-9 and z_c > half_ + P.get("l2_tol_m", 0.001):         # 11/11 R5 round 1 (supervisor): L2 limits a RAISE only (the planner's own height
                                                                                  # passes, 31 GUI closes); a raised pad must stay <= (1) + 1 mm (measurement)
                r["why"] = "L2: the fingertips would reach the floor with the pads at or below (1) = floor + H/2"; continue
            lean = rt_["tilt_frame"](y, tilt)[1]; sh = rt_["FINGER_L"] * abs(math.sin(math.radians(tilt)))
            hl = np.array([-lean[0], -lean[1]]); hl = hl / np.linalg.norm(hl) if np.linalg.norm(hl) > 1e-9 else hl
            u = np.array([math.cos(math.radians(y)), math.sin(math.radians(y))]); off = gap / 2 + pm_.FINGER_THICK_M / 2
            boxes = [pm_._rect_corners(np.asarray(cz[:2]) + s_ * off * u + hl * sh / 2, (pm_.FINGER_THICK_M + 2 * pm_.CLEARANCE_M, pm_.FINGER_WIDTH_M + 2 * pm_.CLEARANCE_M + sh), y)
                     for s_ in (1, -1)]
            hits = pm_.blocked_by(boxes, others)
            if hits:
                r["why"] = "fingers blocked by neighbours"; r["blocked_by"] = hits; continue
            if P.get("vertical_tube_rule"):                                     # 11/11 fix item 2 (1): fingers must not come down on the part itself
                if own_ is None or len(own_) == 0:
                    r["own_pts"] = None                                         # no view-A points kept for this track (recorded, not checked)
                else:
                    if tilt:                                                    # round 2: a tilted finger is a tilted box; a point counts only above its lower face
                        n_own = own_points_tilted(own_, cz[:2], y, tilt, gap, z_c - pm_.FINGER_DESCENT_M, pm_.CLEARANCE_M,
                                                  dims=(rt_["FINGER_T"], rt_["FINGER_W"], rt_["FINGER_L"]), descent=pm_.FINGER_DESCENT_M)
                    else:
                        n_own = own_points_in(boxes, own_, z_c - drop)
                    r["own_pts"] = n_own
                    if n_own > 3:
                        if tilt and P.get("plate_raise_end") and o["class_name"] == "bracket_end":     # 11/11 C2: kept for the plate raise below
                            r["_ctx"] = (i_, y_pl, w, gap, tilt, lk, z_c, half_, drop)
                        r["why"] = "fingers on the part itself (view-A depth)"; continue
            if inner is not None:
                ztop = max(z_c + 0.10, (lk or {}).get("z_transfer") or 0.0) if tilt else z_c + 0.10
                wc = rt_["finger_wall_clear"]([cz[0], cz[1], z_c], y, tilt, gap, inner, rim, ztop); r["wall_mm"] = round(1000 * wc, 1)
                if wc < 0:
                    r["why"] = "fingers outside the basket wall (L3)"; continue
            r["ok"] = True; ok_.append((i_, y_pl, w, gap, tilt, lk, r))
            r["_dy"] = dy_p; r["_mode"] = mode_p
        if not ok_ and P.get("plate_raise_end") and o["class_name"] == "bracket_end" and own_ is not None and len(own_):
            ok_ += plate_raise_pass(tried, own_, cz, rt_, pm_, inner, rim, P)  # 11/11 C2 (Lin "2-6 mm is OK"): only when every direction is blocked
        for r_ in tried:
            r_.pop("_ctx", None)
        rec = dict(switches=dict(pick_wall_check=bool(P.get("pick_wall_check")), tilt_grasp=tilt_on), planner_ok=bool(pl.get("ok")), planner_yaw=round(yaw_pl, 2),
                   grasp_z=round(z, 4), centroid_est_z=round(cz[2], 4), pad_minus_centroid_mm=round(1000 * (z - cz[2]), 1), inner=inner, n_tried=len(tried),
                   n_ok=len(ok_), why_counts={})
        if rec_tube is not None:                                               # round 2: where the tube was found (also when nothing is chosen; or the fallback)
            rec["tube"] = rec_tube
        for r in tried:
            if not r.get("ok"):
                k_ = r["why"].split(":")[0]; rec["why_counts"][k_] = rec["why_counts"].get(k_, 0) + 1
        if not hasattr(self, "pick_log"):
            self.pick_log = {}
        if not ok_:
            rec["chosen"] = None; self.pick_log[o["_tid"]] = dict(rec, track=o["_tid"], cls=o["class_name"], tried=tried)
            return dict(pl, ok=False, reason=f"no grasp direction meets the rules (L1-L3, reach): {rec['why_counts']}", pick_select=rec)
        if tilt_on:
            best = min(ok_, key=lambda t: (t[6].get("_mode") == "M2", abs(t[4]), not t[6].get("transit_080", True), round(t[2] * 200), wrap90(t[1] - yaw_pl)))
        else:
            best = min(ok_, key=lambda t: (t[6].get("_mode") == "M2", t[0])) if P.get("mid_tube_m1") else ok_[0]   # 11/11 fix item 2 (2): M1 first
        i_, y, w, gap, tilt, lk, r = best
        mode_c = r.pop("_mode", None); dy_c = r.pop("_dy", dy_)
        for t_ in ok_:
            t_[6].pop("_mode", None); t_[6].pop("_dy", None)
        rec["chosen"] = dict(r, z_transfer=(lk or {}).get("z_transfer"), lean_to_base=bool(tilt))
        rec["h_view_a_mm"] = round(1000 * h_obj, 1)
        if o["class_name"] == "bracket_mid" and fp[0] != "circle":            # 11/11 fix-A1 record: M1 = across the tube (closing across the view-A long side),
            d_ = wrap90(float(r["yaw"]) - float(fp[3]))                         # M2 = along it, pads on the open ends (closing along the long side)
            rec["chosen"]["mid_mode"] = "M2" if d_ < 30 else ("M1" if d_ > 60 else "between")
        self.pick_log[o["_tid"]] = dict(rec, track=o["_tid"], cls=o["class_name"], tried=tried)
        if tilt and not P.get("tilt_motion", True):                       # 11/11 A2: tilt_motion off = A1 (record only)
            return dict(pl, ok=False, reason=f"needs a tilted grasp ({tilt} deg about the closing axis, yaw {y:.0f}): the motion is not in lab yet (A2)",
                        pick_select=rec)
        if tilt_on and not r.get("transit_080", True) and not P.get("tilt_motion", True):     # straight, but the lab carry at 0.80 is not reachable here
            return dict(pl, ok=False, reason=f"needs a tilted grasp (lower carry {r.get('z_transfer')} m, yaw {y:.0f}): the motion is not in lab yet (A2)",
                        pick_select=rec)
        if mode_c:
            rec["mid_mode_chosen"] = mode_c
        extra_ = {"mid_mode": mode_c} if mode_c else {}
        if tilt_on and (tilt or not r.get("transit_080", True)):             # 11/11 A2: the run_live motion (tilted approach / extract / turn, lower carry)
            extra_["tilt"] = dict(tilt=abs(int(tilt)), z_transfer=r.get("z_transfer"), transit_080=bool(r.get("transit_080", True)), yaw_eff=float(r["yaw"]))
        if pl.get("ok") and abs(wrap90(y - float(pl["yaw_deg"]))) < 1e-6 and abs(r["z"] - float(pl["tcp_grasp"][2])) < 1e-6 \
                and math.dist(cz[:2], pl["tcp_grasp"][:2]) < 1e-6:
            return dict(pl, pick_select=rec, **extra_)
        top = max([x.get("top_z_m") or (table_z + (x.get("height_mm") or 60) / 1000) for x in others + [o]])
        z = r["z"]                                                             # 11/11 fix-A1: the L2 height (may be raised inside (1))
        return dict(ok=True, yaw_deg=round(y, 2), tcp_grasp=[cz[0], cz[1], z], tcp_pre=[cz[0], cz[1], max(z + 0.10, top + pm_.PRE_GRASP_ABOVE_M)],
                    open_deg=round(pm_.open_deg_for_gap(gap), 1), open_gap_mm=round(gap * 1000, 1), raised_for_table_mm=round((z - cz[2]) * 1000, 1),
                    tried=list(pl.get("tried") or []) + [dict(yaw_deg=round(y, 1), width_mm=round(w * 1000, 1), open_gap_mm=round(gap * 1000, 1), blocked_by=[])],
                    pick_select=rec, **extra_)

    async def _tilt_out(self, t_, k, carrying, on_frame=None):
        """11/11 A2: from the grasp, back out along the hand axis to t_["e"] (Zt - 5 mm), then a 5 mm slow straight leg up to Zt while the hand
        turns to straight down (REORIENT_S ~1 s: v = 5 mm/s), as v1 pick_moves (grasp_plan.py 505-517) but with a short leg instead of an
        in-place turn (fast_pick.fly would jump the orientation on a zero-length leg). Returns the straight-down quaternion (the new qd)."""
        ap = P.get("approach") or {}
        await self.fly([t_["e"]], t_["q"], f"k{k+1}:extract", [], carrying=carrying, vmax=ap.get("v"), amax=ap.get("a"), on_frame=on_frame)
        await self.fly([t_["e_up"]], t_["q_down"], f"k{k+1}:reorient", [], carrying=carrying, vmax=0.005 / t_["reorient_s"], amax=0.05, on_frame=on_frame)
        return list(t_["q_down"])

    async def _tilt_exit(self, t_, k):
        """X (Lin 11/17 "I agree; it is about the whole flow looking smoother"): after a FAILED tilted grasp (gripper already open), back out slowly
        along the hand axis only to t_["pre"] -- the point where the slow approach started: the part top + pre_above_m (40 mm), the clearance the
        approach itself treats as free for the fast leg (it arrived there at full speed). The hand keeps its tilt; the rest is fast: abort_up to the
        transit height, and the turn back to straight down / view A happens in the following rescan_view (view A's orientation). Returns the
        (still tilted) hand orientation for abort_up. _tilt_out (extract to Zt - 5 mm + 1 s reorient) stays for the carrying path."""
        ap = P.get("approach") or {}
        await self.fly([list(t_["pre"])], t_["q"], f"k{k+1}:extract", [], carrying=False, vmax=ap.get("v"), amax=ap.get("a"))
        return list(t_["q"])

    def _reach_gate(self, o, pl):
        """11/11 R5 step 2 (c) (Lin 11/11 "look the table up"; P["reach_table"], default off = pl returned as it is). At view A (D7), for a
        plan the planner found graspable: lab/reach_table.py reach_decide on the planned grasp point and closing axis (scenes/area.json +
        the offline lowered heights; no IK). Not pickable with today's straight-down grasp at P["transit_z"] (tilt cells until step 3, the
        lowered cells that do not reach it, unknown) -> the plan becomes not ok with reason "unreachable (reach table): ...", so the part is
        skipped like any part the planner cannot grasp (no new stop); every such part is recorded in self.reach_log (track id -> record)."""
        if not P.get("reach_table") or not pl.get("ok"):
            return pl
        if P.get("tilt_grasp"):                                            # 11/11 R5 A1: _pick_select already used the (closing-axis) reach table
            return pl
        rt_ = reach_lib(); g_ = pl["tcp_grasp"]
        d_ = rt_["reach_decide"]((float(g_[0]), float(g_[1])), float(pl["yaw_deg"]), o["class_name"], rt_["table"], P["transit_z"])
        rec_ = dict(track=o["_tid"], cls=o["class_name"], xy=[round(float(g_[0]), 4), round(float(g_[1]), 4)], yaw=round(float(pl["yaw_deg"]), 2),
                    mode=d_["mode"], cell=d_.get("cell"), pick=d_["pick"], why=d_["why"])
        for k_ in ("z_max", "tilt_deg", "tilt_axis", "z_transfer", "table_says"):
            if d_.get(k_) is not None:
                rec_[k_] = d_[k_]
        if d_["pick"]:
            return dict(pl, reach=rec_)
        if not hasattr(self, "reach_log"):
            self.reach_log = {}
        self.reach_log[o["_tid"]] = rec_
        return dict(pl, ok=False, reason="unreachable (reach table): " + d_["why"], reach=rec_)

    def _choose_queue(self, live, table_z, exclude_ids, failed_keys=None):
        """11/10 Q1 (P["queue"] = "distance"). The view-A tracks (picked parts are not in them: the plan of every other part is made again
        without them, no new photo), every class, nearest to the arm base first (queue_order); the first graspable in the queue (queue_pick:
        blocked parts go last and are planned again when their turn comes). Skips as choose(): done / excluded tracks, gave_up here (MAX_ATTEMPTS = 3 failures, ISSUE-003c), n < 3.
        Reads only the tracks and the planner (no PhysX truth). q["queue"] = position in the queue, distance, base xy (recorded per part)."""
        allt = live.tracks(None, 2); self.last_skips = []
        objs = []
        for t in allt:
            o = dict(t["obs"]); o["center_xyz_m"] = [float(v) for v in t["center"]]; o["class_name"] = t["class_name"]; o["_tid"] = t["id"]; o["id"] = t["id"]; objs.append(o)
        base = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        elig = []
        for o in objs:
            if o["_tid"] in exclude_ids:
                continue
            if gave_up_at(failed_keys, o["center_xyz_m"][:2]):            # ISSUE-003c (Lin D2): was >= 2 failures
                self.last_skips.append(dict(track=o["_tid"], cls=o["class_name"], reason="gave up after 3 attempts")); continue
            if next(t for t in allt if t["id"] == o["_tid"])["n"] < 3:
                continue
            elig.append(o)
        ordered = queue_order(elig, base, self.planner.order_targets)
        held = getattr(self, "q_held", None)                              # planned during the carry: the part in the hand is no obstacle any more

        def plan(o):
            pl = self.planner.plan_grasp(o, [x for x in objs if x is not o and x["_tid"] != held], table_z)
            pl = self._pick_select(o, pl, [x for x in objs if x["_tid"] != held], table_z)   # 11/11 R5 A1: off = pl unchanged
            pl = self._reach_gate(o, pl)                                   # 11/11 R5 step 2: off = pl unchanged
            if not pl["ok"]:
                self.last_skips.append(dict(track=o["_tid"], cls=o["class_name"], reason=pl["reason"]))
            return pl
        if not hasattr(self, "q_deferred"):
            self.q_deferred = []
        tid, pl, newly, queue = queue_pick(ordered, self.q_deferred, plan)
        self.q_deferred += newly
        self.q_last = dict(queue=queue, deferred=list(self.q_deferred), base_xy=[round(float(v), 4) for v in base],
                           dist_m={o["_tid"]: o["dist_from_arm_base_m"] for o in ordered})
        if tid is None:
            return None, len(objs)
        o = next(x for x in ordered if x["_tid"] == tid)
        width = next((t["width_mm"] for t in pl["tried"] if abs(t["yaw_deg"] - round(pl["yaw_deg"], 1)) < 0.2), None)
        qinfo = dict(pos=queue.index(tid) + 1, of=len(queue), dist_m=o["dist_from_arm_base_m"], deferred=tid in self.q_deferred,
                     base_xy=self.q_last["base_xy"], queue=list(queue))
        return dict(obj=o, plan=pl, width=width, tid=tid, d=o["dist_from_arm_base_m"], queue=qinfo), len(objs)

    # ---- 11/16 task-11 P["cloud_grasp"] (off = none of this runs): view-A points -> lab/cloud_grasp.py (pose_from_cloud + grasp catalog,
    #      no CAD constants, no truth). Planned in a background thread (PlanWorker); run_live awaits frames meanwhile (_cloud_prefetch).
    def _cloud_tracks(self, live, exclude_ids, failed_keys, min_n=2):
        """the view-A tracks with their own points (o["_diag_arrays"]["pts"], kept when outline_diag is on), as _choose_queue skips them.
        min_n: S3-B2 only (the same-part retry also sees a track of 1 frame: the in-place relook leaves 1-4); the normal round keeps 2."""
        allt = live.tracks(None, min_n); self.last_skips = []; objs = []; tracks = []; ex = set(exclude_ids); held = getattr(self, "q_held", None); cam = None
        ledger = {}                                                         # ISSUE-003c (Lin D2): {track id: failed methods} -> select_grasp(fail_ledger=)
        for t in allt:
            tz_ = t.get("topz")                                             # S3-C (Lin 2026-12-16 point 15 (a)): the height = the median of the track's newest frames; the points / fields = the newest frame within 10 mm of that median
            o = dict(tz_["obs"] if tz_ else t["obs"]); o["center_xyz_m"] = [float(v) for v in t["center"]]; o["class_name"] = t["class_name"]; o["_tid"] = t["id"]; o["id"] = t["id"]; objs.append(o)
            if tz_:
                o["top_z_raw_m"] = o.get("top_z_m"); o["top_z_m"] = tz_["top_z"]; o["top_z_n"] = tz_["n"]; o["obs_t"] = tz_["obs_t"]; o["top_z_oldest_t"] = tz_["oldest_t"]
            if t["id"] == held:                                             # the part in the hand is no neighbour any more
                continue
            arr_ = o.get("_diag_arrays") or {}; pts_ = arr_.get("pts")
            if pts_ is None or len(pts_) == 0:                              # 更正 2: its own reason (not "cannot be grasped"); looked at again next round
                self.last_skips.append(dict(track=t["id"], cls=t["class_name"], reason="沒有點雲")); self._cloud_no_pts = getattr(self, "_cloud_no_pts", []) + [t["id"]]; continue
            if cam is None and arr_.get("cam_pos") is not None:
                cam = [float(v) for v in arr_["cam_pos"]]
            xy_ = o["center_xyz_m"][:2]; defer_ = []                       # ISSUE-003c (Lin D2): the old ">= 2 failures -> defer" is gone
            if gave_up_at(failed_keys, xy_):                                 # R1b: PartFails uses MAX_ATTEMPTS=6; plain dict uses default 3
                self.last_skips.append(dict(track=t["id"], cls=t["class_name"], reason="gave up after 6 attempts" if hasattr(failed_keys, "gave_up") else "gave up after 3 attempts")); continue
            if hasattr(failed_keys, "attempts"):
                fails_ = int(failed_keys.attempts(xy_)); led_ = failed_keys.ledger(xy_)
                if led_:
                    ledger[t["id"]] = set(led_)
            else:
                fails_ = int((failed_keys or {}).get((round(xy_[0] / 0.02), round(xy_[1] / 0.02)), 0))
            if t["n"] < 3:                                                  # (as the queue's n < 3): last in the order, not skipped
                defer_.append(f"tracked {t['n']} frames")
            if hasattr(failed_keys, "is_deferred") and failed_keys.is_deferred(xy_):
                defer_.append("s2 deferred")
            if fails_ >= 3:
                defer_.append("round 1 limit")
            tracks.append(dict(id=t["id"], cls=t["class_name"], pts=np.asarray(pts_, float), top_z=o.get("top_z_m"), defer=bool(defer_), defer_why=defer_,
                               fails=fails_, center=[float(v) for v in t["center"]]))                                # T4 fails column (003b); M2c (#24(l) 3): the detection centre, for "a part pressing on this one goes first"
        return objs, tracks, ex, cam, ledger

    def _cloud_start(self, live, table_z, exclude_ids, failed_keys):
        self._cloud_no_pts = []
        cg_ = cgl_lib(); objs, tracks, ex, cam, ledger = self._cloud_tracks(live, exclude_ids, failed_keys)
        base_ = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        inner = getattr(self, "src_inner", None) or source_inner(P.get("source_prim", "/World/container_h20"), P.get("pick_wall_m", 0.025))
        rim = P.get("source_rim_z") or getattr(self, "src_rim", None) or source_rim(P.get("source_prim", "/World/container_h20"))
        w = None
        if tracks and cam is not None:
            w = cg_["select_grasp"](tracks, cam, float(table_z), inner, rim, background=True,       # ISSUE-001a: the one selection entry (normal / pre_q chain / offline)
                                    k_max=int(P.get("cloud_k_max", 5)), time_budget_s=float("inf"), max_evals=CLOUD_EVALS_PER_ROUND, exclude=ex,   # P-det: a fixed number of parts per round, no wall-clock cut
                                          first=tuple(getattr(self, "_cloud_unseen", ())),     # 更正 1 #13: the parts the last round's budget did not reach go first
                                          base_xy=[float(base_[0]), float(base_[1])],          # 更正 2: forward = the hand's top toward this base
                                          ref_yaw=getattr(self, "_view_a_yaw", None),          # W13 (Lin 11/16 no needless turn): same grasp class -> the yaw nearest view A
                                          fail_ledger=ledger)                                  # ISSUE-003c (Lin D2): failed methods excluded (none left -> T4 best, Lin D1)
        return dict(w=w, objs=objs, t0=time.time(), table_z=float(table_z), n_tracks=len(tracks), cam=cam, rim=float(rim), no_pts=list(self._cloud_no_pts),
                    failed_keys=failed_keys)                                 # ISSUE-003h S3b: _cloud_q abandons the S2-deferred parts here

    async def _cloud_finish(self, job):
        """frames keep running while the thread plans (never blocks Kit); timeout -> no plan (recorded)"""
        w = job["w"]
        while w is not None and not w.done() and time.time() - job["t0"] < CLOUD_HANG_GUARD_S:     # P-det: wait for the plan; only a hang guard remains
            await self.frames(1)
        res = (w.result() if w is not None else None) or dict(choice=None, plan=None, tried=[], error="timeout" if w is not None else "no tracks with points / no camera")
        return self._cloud_q(res, job)

    async def _cloud_prefetch(self, live, table_z, exclude_ids, failed_keys):
        self._cloud_pref = None; job = self._cloud_start(live, table_z, exclude_ids, failed_keys)
        self._cloud_pref = (frozenset(exclude_ids), await self._cloud_finish(job), len(job["objs"]))

    # ---- M2b-r3 (DECISIONS #24(m); GOAL section 3 point 2 "last resort disturbance"): push a stuck corner bracket_end (plate standing, tube beside it, every grip refused by L3/L4/S2 or
    #      failed >= 3 times) over toward the base so it lies in a graspable pose; then the hand looks in place (caller) and the normal A / W planning runs. Pure geometry + trigger in lab/corner_push.py.
    #      Perception-only inputs: the part's cloud (pose_from_cloud plate_end / axis / centre), the basket box and rim, FK. Never a give-up rule: no push = the old flow (queue tail / residue report).
    def _corner_push_plan(self, live, target, table_z, done_ids, failed_keys, only_tid=None):
        """Trigger + path for one corner part (no motion). -> (event dict, plan dict or None). event always lists every checked bracket_end track (why a push did / did not happen)."""
        cg_ = cgl_lib(); cp_ = cp_lib(); st_ = self.__dict__.setdefault("_cp_state", dict(n_run=0, events=[]))
        last_skips_ = list(getattr(self, "last_skips", None) or [])
        try:
            objs, tracks, ex, cam, _led = self._cloud_tracks(live, done_ids, failed_keys)
        finally:
            self.last_skips = last_skips_
        if cam is None or not tracks:
            return None, None
        base_ = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        inner = getattr(self, "src_inner", None) or source_inner(P.get("source_prim", "/World/container_h20"), P.get("pick_wall_m", 0.025))
        rim = P.get("source_rim_z") or getattr(self, "src_rim", None) or source_rim(P.get("source_prim", "/World/container_h20"))
        recs_ = {}
        for r_ in ((getattr(self, "cloud_log", None) or [{}])[-1].get("tried") or []):
            recs_[r_.get("id")] = r_
        checked = []
        for t in sorted(tracks, key=lambda u: u["id"]):
            if t["cls"] != "bracket_end" or (only_tid is not None and t["id"] != only_tid):
                continue
            nb_ = [u["pts"] for u in tracks if u["id"] != t["id"] and len(u["pts"])]
            nb_pts = np.vstack(nb_) if nb_ else np.zeros((0, 3))
            e_ = cg_["PFC"]["estimate"]("bracket_end", t["pts"], cam, floor_z=float(table_z))
            n_run = st_["n_run"]
            c_ = (e_.get("plate_end") or {}).get("c_xy") or t["center"][:2]
            n_part = sum(1 for ev in st_["events"] if ev.get("pushed") and math.dist(ev["plate_xy"], c_) <= CORNER_PUSH_SAME_PART_M)
            tg = cp_["trigger"](e_, t["pts"], nb_pts, inner, float(table_z), [float(base_[0]), float(base_[1])], fails=t["fails"], rec=recs_.get(t["id"]), n_part=n_part, n_run=n_run)
            ev = dict(tid=t["id"], reason_trigger=tg, tube_center=e_.get("tube_center"), tube_axis=e_.get("tube_axis"), plate_end=e_.get("plate_end"), pushed=False)
            checked.append(ev)
            if not tg["push"]:
                continue
            pl = cp_["plan_push"](cg_, e_, float(table_z), inner, float(rim), [float(base_[0]), float(base_[1])], push_m=cp_["next_push_m"](n_part))
            ev["plan"] = {k_: pl.get(k_) for k_ in ("ok", "why", "lean_deg", "points", "push_m", "speed", "dwell_s", "metrics", "tried")}
            if not pl["ok"]:
                ev["result"] = "path_failed"; continue
            ev.update(plate_xy=[float(c_[0]), float(c_[1])], n_part=n_part, n_run=n_run, tube_center_before=e_.get("tube_center"), quat=pl["quat"])
            return ev, dict(pl, ev=ev, checked=checked)
        return dict(checked=checked), None

    async def _corner_push(self, live, target, k, table_z, Zt, done_ids, failed_keys, why, only_tid=None):
        """Run the push if the trigger and the path checks pass. -> the corner_push event dict (also appended to self.corner_push_log), or None when no corner part was even checked.
        ev["pushed"] True = the hand went down and pushed (the caller then looks in place and calls _corner_push_after). The gripper is closed first, the push leg is 0.10 m/s, 0.5 s dwell, then straight up."""
        ev, pl = self._corner_push_plan(live, target, table_z, done_ids, failed_keys, only_tid)
        if ev is None:
            return None
        log_ = self.__dict__.setdefault("corner_push_log", [])
        if pl is None:                                                         # nothing to push: record why (every checked part) only when something was a candidate in any way
            if ev.get("checked"):
                log_.append(dict(k=k + 1, why_called=why, pushed=False, checked=ev["checked"]))
            return None
        st_ = self.__dict__.setdefault("_cp_state", dict(n_run=0, events=[]))
        ev = pl["ev"]; ev.update(k=k + 1, why_called=why)
        pts = [np.asarray(p_, float) for p_ in pl["points"]]; q_ = pl["quat"]
        self.grip["gripper_set_angle_deg"](47.0)                                # closed gripper (the same fully closed command the grasp code uses)
        await self.frames(10)
        cur_p, _ = self.oc["_pose"]("/World/IKTarget")
        z0 = max(float(Zt), float(cur_p[2]), float(pts[0][2]))
        self.mark(f"k{k+1}:corner_push_start", tid=ev["tid"], push_m=pl["push_m"], lean_deg=pl["lean_deg"])
        f0 = self.f; stuck = None
        await self.fly([[cur_p[0], cur_p[1], z0], [pts[0][0], pts[0][1], z0], list(pts[0])], q_, f"k{k+1}:corner_push_to_pre", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"]), 0.0])
        await self.arrive(list(pts[0]), 0.004, 90, q_)
        legs_ = [(pts[1], f"k{k+1}:corner_push_down", dict(vmax=P["v_free"], amax=P["a_free"])),
                 (pts[2], f"k{k+1}:corner_push_move", dict(vmax=float(pl["speed"]), amax=P.get("leave_slow_a", 1.0)))]
        for p_, lab_, kw_ in legs_:
            if (getattr(self, "abort_leg", None) or {}).get("kind") == "stuck":
                break
            await self.fly([list(p_)], q_, lab_, [], **kw_)
            if lab_.endswith("move"):
                await self.arrive(list(p_), 0.004, 60, q_)
        if (getattr(self, "abort_leg", None) or {}).get("kind") == "stuck":
            stuck = dict(self.abort_leg); self.abort_leg = None
        await self.frames(int(round(float(pl["dwell_s"]) * 60)))               # dwell 0.5 s (sim frames at 60 Hz)
        tp_, _ = self.tcp()
        await self.fly([[tp_[0], tp_[1], z0]], q_, f"k{k+1}:corner_push_up", [], vmax=P["v_free"], amax=P["a_free"])
        tcp_end = [round(float(v), 4) for v in self.tcp()[0]]
        disturb_add(live.__dict__.setdefault("disturb_log", []), live.sim_f / 60.0, ev["plate_xy"], "corner_push")
        for t_ in list(live.tracker.tr):                                        # the pushed part's old track is wrong now: forget it, the look finds it again
            if t_["id"] == ev["tid"]:
                live.tracker.tr.remove(t_)
        ev.update(pushed=True, stuck=stuck, tcp_after_up=tcp_end, push_sim_s=round((self.f - f0) / 60.0, 2), look_xy=[round(float(v), 4) for v in ev["plate_xy"]])
        st_["n_run"] += 1; st_["events"].append(ev); log_.append(ev)
        self.mark(f"k{k+1}:corner_push_done", tid=ev["tid"], push_sim_s=ev["push_sim_s"])
        return ev

    def _corner_push_after(self, live, target, table_z, ev, failed_keys):
        """After the in-place look: find the same part again (a bracket_end track within CORNER_PUSH_SAME_PART_M of the old tube centre), measure its tube centre from the new cloud, record
        before/after/moved/result into ev. Moved < 10 mm = one failure written to failed_keys (the part stays in the basket; the normal round plans it again). Part not seen = no failure."""
        cg_ = cgl_lib(); cp_ = cp_lib(); after = None
        try:
            cam = None; best = None
            for t in live.tracks(None, 1):
                if t["class_name"] != "bracket_end":
                    continue
                arr_ = (t.get("topz") or {}).get("obs") or t["obs"]; arr_ = (arr_.get("_diag_arrays") or {})
                pts_ = arr_.get("pts"); cam_ = arr_.get("cam_pos")
                if pts_ is None or len(pts_) == 0 or cam_ is None:
                    continue
                e_ = cg_["PFC"]["estimate"]("bracket_end", np.asarray(pts_, float), [float(v) for v in cam_], floor_z=float(table_z))
                if not e_.get("ok"):
                    continue
                d_ = math.dist(e_["tube_center"][:2], ev["tube_center_before"][:2])
                if d_ <= CORNER_PUSH_SAME_PART_M and (best is None or d_ < best[0]):
                    best = (d_, e_)
            if best is not None:
                after = best[1]["tube_center"]; ev["tube_center_after"] = [round(float(v), 4) for v in after]
        except Exception as e_:
            ev["after_error"] = repr(e_)[:160]
        res = cp_["moved_result"](ev["tube_center_before"], after)
        ev.update(res)
        if res["fail"]:
            xy_ = ev["tube_center_before"][:2]
            if hasattr(failed_keys, "record"):
                failed_keys.record(xy_, cls="bracket_end", why="corner_push_not_moved", method="corner_push")
            elif failed_keys is not None:
                fk_ = (round(xy_[0] / 0.02), round(xy_[1] / 0.02)); failed_keys[fk_] = failed_keys.get(fk_, 0) + 1
        return ev

    def _cloud_choose_sync(self, live, table_z, exclude_ids, failed_keys):
        """choose() with the switch on: the prefetched plan for this exclude set (run_live awaits _cloud_prefetch before every choose). choose() is synchronous
        (SortPicker.choose calls it), so it cannot wait for a plan; a choose() without a prefetch for this exclude set is an impossible state -> explicit error, never a silent 'nothing graspable'."""
        pref = getattr(self, "_cloud_pref", None)
        if pref is not None and pref[0] == frozenset(exclude_ids):
            return pref[1], pref[2]
        raise RuntimeError("choose() without a prefetch for this exclude set")

    def _cloud_q(self, res, job):
        """cloud_grasp round -> the q dict run_live expects (obj, plan, width, tid, d); every round recorded in self.cloud_log"""
        tried = [{k_: v_ for k_, v_ in r_.items() if k_ not in ("meas", "cands")} for r_ in res.get("tried") or []]
        self._cloud_unseen = list(res.get("not_evaluated") or []) if (res.get("budget_used") or res.get("eval_capped")) else []   # 更正 1 #13: only when the budget / the per-round part cap cut the round, next round starts with these
        rec = dict(look=getattr(self, "look_n", 0), choice=res.get("choice"), ms=res.get("ms"), wall_s=round(time.time() - job["t0"], 3), n_tracks=job["n_tracks"],
                   error=res.get("error"), sync=bool(res.get("sync")), tried=tried, ref_yaw=getattr(self, "_view_a_yaw", None), not_evaluated=list(res.get("not_evaluated") or []), no_points=list(job.get("no_pts") or []),
                   not_this_round={str(r_.get("id")): r_.get("not_this_round") for r_ in tried if not r_.get("ok")})
        if not hasattr(self, "cloud_log"):
            self.cloud_log = []
        rec["s2"] = res.get("s2")                                           # M2b record only: the S2 per-candidate IK log of this round (None: S2 off / no data)
        rec["tried_meas"] = {str(r_.get("id")): r_.get("meas") for r_ in res.get("tried") or [] if r_.get("meas")}        # M2b record only: what the cloud measured per part (tried keeps no meas: pinned by tests)
        rec["tried_cands"] = {str(r_.get("id")): [dict(method=c_.get("method") or "%s|%s" % (c_.get("mode"), c_.get("kw")), mode=c_.get("mode"), tilt_deg=c_.get("tilt_deg"), own_hits=c_.get("own_hits"), nb_hits=c_.get("nb_hits"),
                                                         palm_nb_hits=c_.get("palm_nb_hits"), wall_clear_mm=c_.get("wall_clear_mm"), hand_wall_mm=c_.get("hand_wall_mm")) for c_ in (r_.get("cands") or [])]
                              for r_ in res.get("tried") or [] if r_.get("cands")}                                 # M2b record only: compact per-candidate list (full cands would bloat result.json)
        self.cloud_log.append(rec)
        for r_ in tried:
            if not r_.get("ok"):
                self.last_skips.append(dict(track=r_.get("id"), cls=r_.get("cls"), reason="cloud: not this round " + str(r_.get("not_this_round") or r_.get("skipped")),
                                            why_counts=r_.get("why_counts")))
        if res.get("choice") is None:
            fk_ = job.get("failed_keys")                                    # R1b: defer S2-failed parts to queue tail (never abandon/gave_up)
            if res.get("s2_deferred") and hasattr(fk_, "defer_back"):
                for tid_ in res["s2_deferred"]:
                    o_ = next((x for x in job["objs"] if x["_tid"] == tid_), None)
                    if o_ is not None:
                        fk_.defer_back(o_["center_xyz_m"][:2], "s2", id=tid_, cls=o_.get("class_name"))
            return None
        o = next((x for x in job["objs"] if x["_tid"] == res["choice"]), None)
        if o is None:
            return None
        pl = cloud_plan_to_pl(res["plan"], self.planner, o, job["objs"], job["table_z"], reach_lib(), rim=job["rim"], transit_z=float(P["transit_z"]))
        base = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        return dict(obj=o, plan=pl, width=pl["tried"][0]["width_mm"], tid=o["_tid"], d=math.dist(o["center_xyz_m"][:2], base[:2]), cloud=True,
                    grasp=res.get("grasp"),                                 # ISSUE-001a: the select_grasp() GraspPlan run_live received
                    method=(res.get("plan") or {}).get("method"))           # ISSUE-003c: recorded into the fail_ledger if this attempt fails

    async def _retry_alt_q(self, live, table_z, done_ids, failed_keys):
        """S3-B2 (DECISIONS point 14 (b), (c); #20 (a)): after a failed grasp (failure 1, 2, 4 or 5 of the part) and the in-place relook, take the stash the failed attempt left
        (self._retry_stash, consumed here) and look for the same part among the new tracks (same class, centre within RETRY_NEAR_M of the failure place; perception only):
        - found (moved or not, the distance is record only): plan that one part again from the new view (retry_replan_one: the new track's points and the neighbours, the methods
          failed this round strictly excluded = "clearly different", no ledger_fallback, S2 per candidate) -> path 5; no feasible method = ONE failure written to failed_keys
          (why "no_alt", no descent) and None. Never reuses an earlier plan's candidates;
        - not found within RETRY_NEAR_M / error: None, nothing counted (the normal round decides).
        Returns the q dict run_live expects, or None. Always leaves self._retry_alt_rec (-> cycles[].retry_alt of the next attempt)."""
        st = self._retry_stash; self._retry_stash = None
        rec = dict(path=None, rank=None, dist_mm=None, dz_mm=None, same_part=False, from_tid=st["tid"], cls=st["cls"], fail_xy=[round(v, 4) for v in st["xy"]], attempts_before=st["attempts"],
                   round=st["round"] + 1, failed_methods=sorted(st["failed"]), s2_dropped=0, method=None, used=False)
        self._retry_alt_rec = rec
        cg_ = cgl_lib(); objs, tracks, ex, cam, ledger = self._cloud_tracks(live, done_ids, failed_keys, min_n=1)
        omap = {o_["_tid"]: o_ for o_ in objs}
        hit = retry_find([(u["id"], omap[u["id"]]["center_xyz_m"][:2]) for u in tracks if u["id"] in omap and omap[u["id"]]["class_name"] == st["cls"] and u["id"] not in done_ids], st["xy"])
        if hit is None:
            same_ = [math.dist(o_["center_xyz_m"][:2], st["xy"]) for o_ in objs if o_["class_name"] == st["cls"] and o_["_tid"] not in done_ids]      # record only: why nothing was found
            rec.update(reason="no same-class track within %d mm" % round(1000 * RETRY_NEAR_M), n_tracks_with_pts=len(tracks), n_same_class=len(same_),
                       nearest_same_class_mm=None if not same_ else round(1000 * min(same_), 1))
            return None
        tid_, d_ = hit; o = omap[tid_]
        dz = None if (st["top_z"] is None or o.get("top_z_m") is None) else float(o["top_z_m"]) - float(st["top_z"])
        same = d_ <= RETRY_SAME_M and dz is not None and abs(dz) <= RETRY_DZ_M
        rec.update(dist_mm=round(1000 * d_, 1), dz_mm=None if dz is None else round(1000 * dz, 1), same_part=bool(same), new_tid=tid_)
        base = getattr(self, "q_base_xy", None) or self.arm_base_xy()
        rim = P.get("source_rim_z") or getattr(self, "src_rim", None) or source_rim(P.get("source_prim", "/World/container_h20"))
        inner = getattr(self, "src_inner", None) or source_inner(P.get("source_prim", "/World/container_h20"), P.get("pick_wall_m", 0.025))
        failed = set(st["failed"])
        def make_q(plan_r, method, change):
            pl = cloud_plan_to_pl(plan_r, self.planner, o, objs, float(table_z), reach_lib(), rim=rim, transit_z=float(P["transit_z"]))
            self.retry_info = dict(change=change, earlier_failures=st["attempts"], yaw_deg=round(float(pl["yaw_deg"]), 2))      # report only (SortPicker.choose does the same for a normal round)
            return dict(obj=o, plan=pl, width=pl["tried"][0]["width_mm"], tid=o["_tid"], d=math.dist(o["center_xyz_m"][:2], base[:2]), cloud=True, grasp=None, method=method,
                        retry_change=change)
        rec["path"] = 5; rec["replan_why"] = "always planned again from the new view (DECISIONS #20 (a))"      # the moved / not moved distance above is record only
        if cam is None:
            rec["reason"] = "no camera position"; return None
        box = {}
        def _run():
            try:
                box["res"] = retry_replan_one(cg_, tracks, tid_, cam, float(table_z), inner, rim, [float(base[0]), float(base[1])], getattr(self, "_view_a_yaw", None), failed)
            except Exception as e_:                                          # noqa: BLE001
                box["res"] = dict(ok=False, plan=None, why="error", error=repr(e_)[:200])
        th_ = threading.Thread(target=_run, daemon=True); th_.start(); t0_ = time.time()
        while th_.is_alive() and time.time() - t0_ < CLOUD_HANG_GUARD_S:    # frames keep running while the thread plans (as _cloud_finish)
            await self.frames(1)
        res = box.get("res") or dict(ok=False, plan=None, why="timeout")
        rec.update(replan_ms=res.get("ms"), excluded=len(failed))
        if res.get("ok"):
            pl_ = res["plan"]; s2l = res.get("s2") or []
            rec.update(rank=(1 + int(s2l[-1]["cand_idx"])) if s2l and s2l[-1].get("cand_idx") is not None else 1, method=pl_.get("method"), used=True,
                       s2_dropped=rec["s2_dropped"] + sum(1 for e_ in s2l if not e_.get("ok")))
            return make_q(pl_, pl_.get("method"), "alt method (replanned for this part)")
        if res.get("why") in ("no_candidate", "no_s2_candidate"):             # a real "no feasible method": ONE failure, no descent (point 14 (b)); it is not a grasp try, so it is not in the 78-attempt fuse
            rec.update(reason="no feasible method (%s)" % res.get("why"), no_alt=True, s2_dropped=rec["s2_dropped"] + sum(1 for e_ in res.get("s2") or [] if not e_.get("ok")))
            if hasattr(failed_keys, "record"):
                failed_keys.record(o["center_xyz_m"][:2], cls=st["cls"], id=tid_, why="no_alt", method=None, yaw=None, grasp_xy=None, closed_mm=None, retry_change="no feasible method")
        else:
            rec.update(reason="replan %s" % (res.get("why") or res.get("error")))
        return None

    def _queue_bin(self, cls):
        """11/10 Q1: the bin of this part's class (self.use_bin, given by sort's SortPicker: it stores the map in hand back first).
        Returns (bmin, bmax, BasketMap of that bin) built exactly as at the start of run_live, or None when the bin did not change."""
        if not hasattr(self, "use_bin") or not self.use_bin(cls):
            return None
        bmin, bmax = self.basket_box()
        key_ = (round(bmin[0], 3), round(bmin[1], 3), round(bmax[0], 3), round(bmax[1], 3))
        mem = getattr(builtins, "_lab_basket", None)
        if not mem or mem["key"] != key_:
            mem = builtins._lab_basket = dict(key=key_, map=BasketMap(bmin, bmax, P["floor_z"], bmax[2], P["wall_margin"], known_empty=bool(getattr(builtins, "_lab_basket_empty", False)), res=P.get("place_map_res_m"), **({} if P.get("place_wall_m") is None else dict(wall_m=P["place_wall_m"]))))
            builtins._lab_basket_empty = False
        return bmin, bmax, mem["map"]

    def _round_along(self, q, pl, g_, spot, bmap, r_obj, gap_open, outline, home_q, live, spot_kw, base_xy, failed_keys):
        if pl.get("tilt") and P.get("tilt_grasp"):                             # 11/11 A2: a tilted / lower-carry plan keeps the yaw its rules chose
            return None, dict(used="original", reason="tilted grasp: the yaw is fixed by the L1-L3 selection")
        """11/11 Q4 A for one flange_round: round_along_yaw (fingers: planner finger_boxes / blocked_by at the PLANNED opening -- the boss is
        round, its width is the same at every yaw; wrist: _wrist_model, grasp joint unclamped inside the limits + place + home) and
        round_place_step. Returns (dict(yaw, spot, wrist, outline) or None, record). Only view-A tracks, the map and the arm's joint."""
        art_ = builtins._arm310d_ik_follow_controller_registry["instance"]._art; i6_ = list(art_.dof_names).index("joint_6_t")
        j6_ = math.degrees(float(art_.get_dof_positions().numpy()[0][i6_]))
        y_now_ = min(range(360), key=lambda y: self.pm.quat_angle_deg(self.tcp()[1], self.pm.quat_down_with_yaw(y)))
        others = [o for o in self._objs(live) if o["_tid"] != q["tid"]]
        gap = (pl.get("open_gap_mm") or (1000.0 * self.gap_mm_for_deg(pl["open_deg"]) / 1000.0)) / 1000.0
        hits = lambda yw: self.planner.blocked_by(self.planner.finger_boxes(np.asarray(g_[:2], float), yw, gap_m=gap), others)
        if (P.get("pick_wall_check") or P.get("tilt_grasp")) and getattr(self, "src_inner", None) is not None:      # 11/11 R5 A1: L3 for A's yaw too
            hits0_ = hits; rt_ = reach_lib()
            hits = lambda yw: hits0_(yw) + (["basket wall"] if rt_["finger_wall_clear"](list(g_), yw, 0, gap, self.src_inner, P.get("source_rim_z", 0.6856), g_[2] + 0.10) < 0 else [])
        wrap = lambda a: (a + 180.0) % 360.0 - 180.0

        def wrist_ok(yw):
            wm = self._wrist_model(yw, home_q); lim = wm["info"]["limits"]; jg = wm["info"]["j6_now"] + wrap(yw - wm["info"]["y_now"])
            return lim[0] <= jg <= lim[1] and wm["ok"](yw)
        fxy_ = q["obj"]["center_xyz_m"][:2]                                    # DECISIONS #19b: only this round's failed yaws are avoided
        fails = (failed_keys.round_records(fxy_) if hasattr(failed_keys, "round_records") else failed_keys.near(fxy_)) if hasattr(failed_keys, "near") else []
        y_f, j6_f = (float(self.y_view_a), self.j6_view_a) if getattr(self, "y_view_a", None) is not None else (float(y_now_), j6_)   # W9: fold from view A
        yaw_a, rec = round_along_yaw(g_[:2], spot["xy"], y_f, j6_f, hits, wrist_ok, [f["yaw"] for f in fails if f.get("yaw") is not None])
        rec.update(orig_yaw=round(float(pl["yaw_deg"]), 2), orig_angle=round(axis_angle(pl["yaw_deg"], rec["carry_dir_deg"]), 1), j6_now=round(j6_, 1), y_now=y_now_)
        if yaw_a is None:
            return None, rec
        wm = self._wrist_model(yaw_a, home_q)
        sp, ang, why = round_place_step(bmap, spot, r_obj, yaw_a, gap_open, self.planner, outline, g_[:2], base_xy, spot_kw, wrist_ok=wm["ok"])
        rec.update(angle_after=ang)
        if sp is None:
            return None, dict(rec, reason=why)
        return dict(yaw=float(yaw_a), spot=sp, wrist=wm, outline=sp.pop("outline_used")), rec

    def _objs(self, live):
        objs = []
        for t in live.tracks(None, 2):
            o = dict(t["obs"]); o["center_xyz_m"] = [float(v) for v in t["center"]]; o["class_name"] = t["class_name"]; o["_tid"] = t["id"]; o["id"] = t["id"]; objs.append(o)
        return objs

    def plan_relocation(self, live, target, tcp_xy, table_z, exclude_ids, done_relocs):
        """Every target is blocked (fingers would hit a neighbour): find a neighbour that can be picked up and put down on a free spot of the table such that a blocked
        target becomes graspable, without blocking another one. Returns dict(blocker=q, spot=[x, y], unblocks=[track ids]) or None.
        Everything comes from the tracks (video), nothing from the stage."""
        pl_ = self.planner; objs = self._objs(live); cfg = self.oc["CFG"]
        blocked = []; self.reloc_diag = dict(blocked=[], blockers=[], spots_tried=0, why=None)
        for o in objs:
            if o["class_name"] != target or o["_tid"] in exclude_ids:
                continue
            pl = pl_.plan_grasp(o, [x for x in objs if x is not o], table_z)
            if pl["ok"]:
                return None                                              # a target is graspable after all
            ok_w = [t for t in pl["tried"] if t["width_mm"] <= pl_.MAX_OBJECT_WIDTH_M * 1000]
            if ok_w:
                blocked.append((o, min(ok_w, key=lambda t: len(t["blocked_by"]))["blocked_by"]))
                self.reloc_diag["blocked"].append(dict(tid=o["_tid"], cls=o["class_name"], blockers=blocked[-1][1], tried=[(t["yaw_deg"], t["width_mm"], t["blocked_by"]) for t in pl["tried"]]))
            else:
                self.reloc_diag["blocked"].append(dict(tid=o["_tid"], cls=o["class_name"], why="too wide for every yaw"))
        cands = []; seen_ids = set(); chain = []; frontier = [bid for _, ids in blocked for bid in ids]
        for _depth in range(3):                                      # a blocker may itself be blocked: follow the chain until a neighbour that CAN be picked up
            nxt = []
            for bid in frontier:
                b = next((x for x in objs if x["_tid"] == bid), None)
                if b is None or bid in seen_ids or done_relocs.get(bid, 0) >= 2:
                    continue
                seen_ids.add(bid)
                bp = pl_.plan_grasp(b, [x for x in objs if x is not b], table_z)
                self.reloc_diag["blockers"].append(dict(tid=bid, cls=b["class_name"], graspable=bool(bp["ok"]), reason=None if bp["ok"] else bp["reason"], done=done_relocs.get(bid, 0), depth=_depth))
                if bp["ok"]:
                    cands.append(dict(b=b, plan=bp))
                else:
                    chain.append(b)
                    ok_w = [t for t in bp["tried"] if t["width_mm"] <= pl_.MAX_OBJECT_WIDTH_M * 1000]
                    if ok_w:
                        nxt += min(ok_w, key=lambda t: len(t["blocked_by"]))["blocked_by"]
            frontier = nxt
            if cands:
                break
        cands.sort(key=lambda c: math.dist(c["plan"]["tcp_grasp"][:2], tcp_xy))
        wx, wy = cfg["workspace_x_m"], cfg["workspace_y_m"]; m = 0.05
        for c in cands:
            b = c["b"]; fpb = pl_.footprint(b); r_b = float(fpb[2]) if fpb[0] == "circle" else 0.5 * math.hypot(*fpb[2])
            rest = [x for x in objs if x is not b]
            xs = np.arange(wx[0] + m, wx[1] - m + 1e-9, 0.02); ys = np.arange(wy[0] + m, wy[1] - m + 1e-9, 0.02)
            pts = sorted(((x, y) for x in xs for y in ys), key=lambda q: math.dist(q, b["center_xyz_m"][:2]))
            for (x, y) in pts:
                if math.dist((x, y), b["center_xyz_m"][:2]) < 0.06:
                    continue
                boxes = pl_.finger_boxes([x, y], c["plan"]["yaw_deg"], 0.006, pl_.FINGER_GAP_OPEN_M) + [pl_._rect_corners(np.array([x, y]), (2 * r_b + 0.03, 2 * r_b + 0.03), 0.0)]
                self.reloc_diag["spots_tried"] += 1
                if pl_.blocked_by(boxes, rest):
                    continue
                moved = dict(b, center_xyz_m=[x, y, b["center_xyz_m"][2]])
                after = rest + [moved]
                freed = [o["_tid"] for o in [o_ for o_, _ in blocked] + chain if o is not b and pl_.plan_grasp(o, [z for z in after if z is not o], table_z)["ok"]]      # a target, or a blocked neighbour in the chain, becomes graspable
                others_ok = all(pl_.plan_grasp(o, [z for z in after if z is not o], table_z)["ok"] or not pl_.plan_grasp(o, [z for z in rest if z is not o], table_z)["ok"]
                                for o in objs if o["class_name"] == target and o["_tid"] not in exclude_ids and o is not b)
                if freed and others_ok:
                    return dict(blocker=dict(obj=b, plan=c["plan"], tid=b["_tid"], width=next((t["width_mm"] for t in c["plan"]["tried"] if abs(t["yaw_deg"] - round(c["plan"]["yaw_deg"], 1)) < 0.2), None)),
                                spot=[round(float(x), 4), round(float(y), 4)], unblocks=freed, r=r_b)
        return None

    def _wrist_now(self):
        """W9c (record only): the hand's yaw now (nearest straight-down yaw, as fold), its turn from view A's yaw (the camera) and joint_6 (deg)."""
        try:
            y_ = min(range(360), key=lambda y: self.pm.quat_angle_deg(self.tcp()[1], self.pm.quat_down_with_yaw(y)))
            art_ = builtins._arm310d_ik_follow_controller_registry["instance"]._art
            j6_ = math.degrees(float(art_.get_dof_positions().numpy()[0][list(art_.dof_names).index("joint_6_t")]))
            ya_ = getattr(self, "y_view_a", None)
            return dict(yaw=y_, camera=None if ya_ is None else round(abs((y_ - ya_ + 180.0) % 360.0 - 180.0), 1), j6=round(j6_, 1))
        except Exception as e_:
            return dict(error=repr(e_)[:80])

    def _wrist_model(self, grasp_yaw, home_q, margin=15.0):
        """11/09. joint_6_t (the wrist, axis = world +Z while the tool points down: +1 deg joint = +1 deg yaw) has a +-210 deg range, and every leg turns
        the hand the SHORT way (slerp). A place turn pushed it to the limit twice (sort 11/09 15:46 and 15:55: stuck at +210, every following leg 'too slow').
        Predicts the joint for view -> grasp -> place -> home; ok(place_yaw) = all three inside the range minus `margin`. pick_spot then only searches
        yaws the wrist can take (an unsafe one is replaced by its +-180 equivalent, the outline turned with it)."""
        art = builtins._arm310d_ik_follow_controller_registry["instance"]._art; nd = len(art.dof_names)
        i6 = list(art.dof_names).index("joint_6_t")
        j6 = math.degrees(float(art.get_dof_positions().numpy()[0][i6]))
        lo, hi = art.get_dof_limits(); lo = lo.numpy() if hasattr(lo, "numpy") else np.asarray(lo); hi = hi.numpy() if hasattr(hi, "numpy") else np.asarray(hi)
        lim = (math.degrees(float(lo.reshape(-1, nd)[0][i6])) + margin, math.degrees(float(hi.reshape(-1, nd)[0][i6])) - margin)
        yaw_of = lambda q: min(range(360), key=lambda y: self.pm.quat_angle_deg(q, self.pm.quat_down_with_yaw(y)))
        wrap = lambda a: (a + 180.0) % 360.0 - 180.0
        y_now = yaw_of(self.tcp()[1]); y_home = yaw_of(home_q)
        if getattr(self, "y_view_a", None) is not None:                 # W9: the way back to a grasp turns through view A's wrist angle (q_via), so the
            y_now, j6 = self.y_view_a, self.j6_view_a                   # grasp joint is view A's joint + the turn from view A's yaw
        j_g = min(max(j6 + wrap(grasp_yaw - y_now), lim[0] - margin), lim[1] + margin)   # the joint cannot go past its real limit

        def pred(yk):
            j_p = j_g + wrap(yk - grasp_yaw); return dict(yaw=round(yk, 1), j6_grasp=round(j_g, 1), j6_place=round(j_p, 1), j6_home=round(j_p + wrap(y_home - yk), 1))
        # only place and home count: the grasp joint is decided before the place spot (sort 11/09 16:4x: a grasp at 212 deg made EVERY place "unsafe" ->
        # no spot -> fallback cell -> two bracket_mid stacked)
        # and no turn near 180 deg: the slerp direction is then undefined (it may go the long way into the limit)
        ok = lambda yk: abs(wrap(yk - grasp_yaw)) <= 170.0 and abs(wrap(y_home - yk)) <= 170.0 and \
            all(lim[0] <= v <= lim[1] for k_, v in pred(yk).items() if k_ in ("j6_place", "j6_home"))
        return dict(ok=ok, pred=pred, info=dict(j6_now=round(j6, 1), limits=[round(v, 1) for v in lim], y_now=y_now, y_home=y_home))

    async def confirm_view(self, live, k=None, tol=None, gate=0.03, rescan_target=None, exclude=None):
        """11/10 speed B, shared Live only: at view A, wait for k new still frames processed AFTER the arrival, compare every established track
        with the observations of those frames (track_status) and go at once when all are 'same'. A moved / missing track is dropped and the
        normal scan rebuilds it (rescan). Returns counts per class of the tracks seen since the arrival (n >= 2, not picked, not in exclude(track))."""
        live.finger_deg_fn = getattr(self, "finger_deg_last", None) or getattr(live, "finger_deg_fn", None)      # S2a: the wrist-camera self-exclusion reads the gripper opening through the report layer only (last gPO, degrees)
        k = P.get("live_confirm_frames", 2) if k is None else k; tol = P.get("live_confirm_tol_m", 0.005) if tol is None else tol
        t_arr = live.sim_f / 60.0; f0 = self.f; w0 = time.time(); i0 = len(live.obs_log)
        sync_prev = getattr(live, "sync_scan", False); live.sync_scan = True                 # P-det: still confirm -> no frame dropped because the worker is busy
        try:
            while True:
                await self.frames(1)
                good = [p_ for p_ in live.proc_log if p_[0] >= t_arr and p_[2]]
                if len(good) >= k or (self.f - f0) / 60.0 > 3.0:
                    break
        finally:
            live.sync_scan = sync_prev
        new = [o for o in live.obs_log[i0:] if o[0] >= t_arr and not o[6] and o[7] <= live.max_speed]
        st = {}
        for tk in live.tracker.tr:
            if tk["picked"]:
                continue
            st[tk["id"]] = track_status(tk["center"][:2], [o[3][:2] for o in new if o[1] == tk["class_name"]], tol, gate) if tk["n"] >= 3 else \
                ("same" if any(math.dist(tk["center"][:2], o[3][:2]) <= gate for o in new) else "missing")
        dec = confirm_decision(st, len(good), k); removed = []
        if dec != "go":
            for tk in list(live.tracker.tr):
                if not tk["picked"] and st.get(tk["id"]) in ("moved", "missing"):
                    live.tracker.tr.remove(tk); removed.append(dict(id=tk["id"], cls=tk["class_name"], why=st[tk["id"]], xy=[round(float(v), 4) for v in tk["center"][:2]]))
            await self.scan(live, rescan_target, 0.6, 3.0)
        cnt = {}
        for tk in live.tracks(None, 2):
            if tk.get("last_t", -1) >= t_arr - 1e-6 and not (exclude and exclude(tk)):
                cnt[tk["class_name"]] = cnt.get(tk["class_name"], 0) + 1
        live.confirm_fresh = True
        return dict(decision=dec, valid=len(good) >= k, frames=len(good), k=k, sim_s=round((self.f - f0) / 60.0, 3), wall_s=round(time.time() - w0, 3), statuses=dict(collections.Counter(st.values())),
                    removed=removed, counts=cnt)

    async def run_live(self, target, max_picks=12, rec=True, failed_keys=None, live=None):
        t_in_ = time.time(); rt_ = self.report_timing = {} if P.get("report_defer") else None    # 11/10 Q3 report_defer: timing only (s since entry), no behaviour change
        _rt = (lambda k_: rt_.__setitem__(k_, round(time.time() - t_in_, 4))) if rt_ is not None else (lambda k_: None)
        await _PK["ensure_sim"]()
        _rt("ensure_sim")
        import omni.usd
        from pxr import Usd
        run = os.path.join(LOUT, datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")); os.makedirs(run, exist_ok=True)
        _rt("run_dir")
        st = omni.usd.get_context().get_stage()
        if st.GetPrimAtPath("/World/TestBlocks").IsValid():
            st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
        reg = builtins._arm310d_ik_follow_controller_registry
        g = reg["instance"]._on_update.__globals__
        old_cap = g["MAX_JOINT_DELTA_PER_STEP"]; g["MAX_JOINT_DELTA_PER_STEP"] = P["ik_cap"]
        if P.get("ik_cap_scale"):                                           # 11/10 G3: the follower's joint speed (60 x cap rad/s) under the slowest limit
            try:
                g["MAX_JOINT_DELTA_PER_STEP"] = scaled_ik_cap(P["ik_cap"], _joint_vel_limits())
            except Exception:
                pass
        result = dict(run_dir=run, params=P, target=target, ik_cap_used=g["MAX_JOINT_DELTA_PER_STEP"]); shared = live is not None; cycles = []     # 11/10 speed B: live given = shared (sort opens it once)
        i_obs0 = len(live.obs_log) if shared else 0; i_proc0 = len(live.proc_log) if shared else 0
        paused0 = bool(getattr(live, "paused", False)) if shared else None   # 11/11 R1: the shared Live's tracker state on entry (restored after an error)
        try:
            self.t0 = time.time(); truth0 = self.truth(); self.watch = True
            self._truth0_rec = truth0                                           # 11/11 corner 1a (report only): the error path's truth_before
            if P.get("truth_quat") and hasattr(self, "truth_q") and not isinstance(self.watch_log, QuatWatch):   # 11/11 C2 fix (record): truth_watch rows
                self.watch_log = QuatWatch(self.watch_log, self)                # [t, {xyz}, {quaternion}]; truth() itself stays xyz
            _rt("picker_clock_t0_and_truth0")
            table_z = self.oc["CFG"]["table_z_m"]
            if not shared:
                live = Live(self.oc)
            live.fp_diag = bool(P.get("outline_diag"))                         # 11/10 stage 4a: record-only footprint diagnosis (default off)
            live.floor_filter = P.get("floor_filter_m")                       # 11/10 G4 U1b
            live.floor_filter_classes = tuple(P.get("floor_filter_classes") or ())
            if rec:
                live.rec_dir = os.path.join(run, "frames"); os.makedirs(live.rec_dir, exist_ok=True); live.rec_n = 0
            if not shared:
                await live.start()
            builtins._lab_live = live
            live.finger_deg_fn = getattr(self, "finger_deg_last", None) or getattr(live, "finger_deg_fn", None)      # S2a: the wrist-camera self-exclusion reads the gripper opening through the report layer only (last gPO, degrees)
            sm0 = dict(getattr(live, "self_mask", None) or {})                 # S2a: counters at the start of this run (the shared Live counts across runs)
            Zt = P["transit_z"]
            bmin, bmax = self.basket_box(); base_xy = self.arm_base_xy()
            if P.get("pick_wall_check") or P.get("tilt_grasp"):                   # 11/11 R5 A1: the source basket's inner walls (stage box - wall)
                self.src_inner = source_inner(P.get("source_prim", "/World/container_h20"), P.get("pick_wall_m", 0.025)); result["source_inner"] = self.src_inner
                self.src_rim = source_rim(P.get("source_prim", "/World/container_h20")); result["source_rim_z"] = self.src_rim     # 11/11 A2: the crate's wall top (0.7398 here)
            if P.get("queue") == "distance":                                   # 11/10 Q1: the base xy the queue really used (recorded)
                self.q_base_xy = list(base_xy); result["arm_base_xy"] = [round(float(v), 5) for v in base_xy]
            key_ = (round(bmin[0], 3), round(bmin[1], 3), round(bmax[0], 3), round(bmax[1], 3))
            mem = getattr(builtins, "_lab_basket", None)                                                     # the basket is REMEMBERED between runs (layout() empties it and resets this)
            if not mem or mem["key"] != key_:
                mem = builtins._lab_basket = dict(key=key_, map=BasketMap(bmin, bmax, P["floor_z"], bmax[2], P["wall_margin"], known_empty=bool(getattr(builtins, "_lab_basket_empty", False)), res=P.get("place_map_res_m"), **({} if P.get("place_wall_m") is None else dict(wall_m=P["place_wall_m"]))))
                builtins._lab_basket_empty = False
            bmap = live.basket_map = mem["map"]                                                              # + updated from the depth video whenever the hand is high near the basket
            live.basket_gate = lambda: (lambda t: t[2] >= Zt - 0.02 and t[0] >= bmin[0] - 0.35)(self.tcp()[0]); live.basket_on = True
            home_p, home_q = self.oc["_pose"]("/World/IKTarget")            # where the arm started = where it returns to
            self._view_a_yaw = float(min(range(360), key=lambda y: self.pm.quat_angle_deg(home_q, self.pm.quat_down_with_yaw(y))))   # W13: the cloud plan's yaw ranking reference
            if not shared or self.finger_deg() > P.get("shared_open_max_deg", 35.0):
                await self.open_to(0.0, 3.0, 40)                      # start with an empty, open gripper
            else:                                                     # 11/10 speed B: the fingers are already open from the release (Lin saw them open fully
                result["open_skipped_deg"] = round(self.finger_deg(), 2)    # and close again at view A); the leg to the grasp preshapes them as before
            # 1) to view A (one continuous leg), scan while video runs
            va = self.oc["_view_poses"]()[0]
            cur_p, _ = self.oc["_pose"]("/World/IKTarget")
            await self.fly([[cur_p[0], cur_p[1], max(cur_p[2], va["position_m"][2])], va["position_m"]], va["quaternion_wxyz"], "to_view", [P["fillet"]])
            await self.arrive(va["position_m"], 0.004, 90, va["quaternion_wxyz"])
            try:                                                                                       # W9: the wrist at view A = the fold reference
                art_a = builtins._arm310d_ik_follow_controller_registry["instance"]._art
                self.j6_view_a = math.degrees(float(art_a.get_dof_positions().numpy()[0][list(art_a.dof_names).index("joint_6_t")]))
                self.y_view_a = min(range(360), key=lambda y: self.pm.quat_angle_deg(va["quaternion_wxyz"], self.pm.quat_down_with_yaw(y)))
                result["view_a_wrist"] = dict(y=self.y_view_a, j6=round(self.j6_view_a, 2))
            except Exception as e_:                                                                     # no joint reading: the wrist now, as before
                self.y_view_a = self.j6_view_a = None; result["view_a_wrist"] = dict(error=repr(e_)[:120])
            try:
                self._q_view_a = self._lift_q0()                                                         # S3-B1: the reported joint angles at view A (second IK start of the in-place relook reachability check)
            except Exception:
                self._q_view_a = None
            self.mark("at_view", basket_known=round(float(np.mean(~np.isnan(bmap.top[3:-3, 3:-3]))), 3), stamps=len(bmap.stamps)); live.hud = "scan"
            if shared:                                                # 11/10 speed B: tracks kept from the last look; confirm they did not move
                if getattr(live, "confirm_fresh", False):
                    result["confirm"] = dict(getattr(live, "last_confirm", None) or {}, reused=True)
                else:
                    result["confirm"] = live.last_confirm = await self.confirm_view(live, rescan_target=target, exclude=getattr(live, "count_exclude", None))
                live.confirm_fresh = False; tk = live.tracks(target, 3)
            else:
                tk = await self.scan(live, target)
            self.mark("scan_done", n_tracks=len(live.tracks()), n_target=len(tk))
            result["scan_s"] = round(self.f / 60.0, 2)
            cells = self.basket_cells(bmin, bmax, base_xy)                                                 # only the last resort when the map finds no free spot
            cycles = []; done_ids = set(); tries = {}; k = 0; done_relocs = {}; n_reloc = 0; pre_q = None; chained_in = False
            nothing_n_ = 0; self.nothing_relook_log = []                       # M2b: in-place relook rounds taken in a row while nothing was graspable (reset by a chosen plan) / their records
            fresh_n_ = 0; fresh_pending_ = []                                  # M2a-fresh: looks made for the choice in hand / their records (moved into the next cycle's c)
            failed_keys = {} if failed_keys is None else failed_keys          # 11/10: sort hands in its PartFails (kept across cycles)
            self._retry_stash = None; self._retry_alt_rec = None               # S3-B2: nothing left over from an earlier run_live (another class)
            def _open_view_hook():
                """S2a-2 (Lin 2026-12-15 round 5 Q5): an empty-hand flight to view A opens the gripper fully (non-blocking, once) as soon as the hand
                is clear of the bin (TCP z >= Zt - preshape_clear_m, same condition as _preshape_hook), so the fingers are not half open in view A."""
                done_ = []
                def _h():
                    if not done_ and self.tcp()[0][2] >= Zt - P["preshape_clear_m"]:
                        done_.append(1); self.grip["gripper_set_angle_deg"](0.0)
                return _h
            while k < max_picks + P["max_relocations"]:
                tcp_p, _ = self.tcp(); reloc = None; self._fb_margin = None; self.planner.OPEN_MARGIN_M = self._open_margin0
                Zt = P["transit_z"]; tilt_ = None                               # 11/11 A2: every part starts from the normal transit height
                cloud_chain_ = None                                             # 11/16 task-11: no carry-time cloud plan pending (off: never set)
                t_leave_f_ = None                                               # M1a: set after the release + leave_slow of this part (None: no release happened)
                keep_mask_off(self)                                             # 11/11 C2: the last part's tilted place mask (if any) removed
                if k > 0 and getattr(self, "_retry_stash", None) is None and not [t for t in live.tracks(target, 3) if t["id"] not in done_ids]:
                    self.mark("all_targets_done")                           # every target seen has been picked: go home now, no extra look
                    break                                                   # (S3-B2: a failed part's retry is looked at first, below: its new track has 1-4 frames only, not the 3 this check wants)
                alt_q = None                                                    # S3-B2: after a failed grasp + in-place relook, the same part again with a clearly different method (no whole-round plan)
                stash_keep_ = getattr(self, "_retry_stash", None)               # M2a-fresh: _retry_alt_q consumes the stash; a fresh-look continue below puts it back (the retry must not be lost by the look)
                if getattr(self, "_retry_stash", None) is not None:
                    if pre_q is None and P.get("cloud_grasp"):
                        try:
                            alt_q = await self._retry_alt_q(live, table_z, done_ids, failed_keys)
                        except Exception as e_:                             # the retry shortcut never ends the run: record it, the normal round decides
                            alt_q = None; self._retry_stash = None; self._retry_alt_rec = dict(path=None, used=False, error=repr(e_)[:200])
                    else:
                        self._retry_stash = None
                    if alt_q is None and k > 0 and not [t for t in live.tracks(target, 3) if t["id"] not in done_ids]:
                        self.mark("all_targets_done")                       # nothing to retry and every target seen has been picked (the check above, deferred for the stash)
                        break
                ra_ = getattr(self, "_retry_alt_rec", None); self._retry_alt_rec = None      # S3-B2 record of this iteration's retry attempt (also when it found nothing: the normal round's attempt then carries the reason)
                if alt_q is not None:
                    q, n_obj = alt_q, len(live.tracks(None, 1)); chained_in = False
                elif pre_q is not None and pre_q["tid"] not in done_ids:            # 11/10 D: the next part planned during the last carry
                    q, n_obj = pre_q, None; chained_in = True
                else:
                    if P.get("cloud_grasp"):                                      # 11/16 task-11: plan in a background thread, frames keep running
                        await self._cloud_prefetch(live, table_z, done_ids, failed_keys)
                    q, n_obj = self.choose(live, target, tcp_p[:2], table_z, done_ids, failed_keys); chained_in = False
                pre_q = None
                if q is not None and P.get("cloud_grasp") and q.get("cloud") and fresh_n_ < FRESH_RELOOK_MAX:      # M2a-fresh: the chosen plan's points older than the last disturbance near it -> look first, plan again
                    o_f_ = q["obj"]; chk_ = plan_obs_stale(o_f_.get("obs_t"), o_f_["center_xyz_m"][:2], live.__dict__.get("disturb_log"))
                    if chk_["stale"]:
                        fresh_n_ += 1
                        self.mark(f"k{k+1}:fresh_look", tid=q["tid"], obs_t=chk_["obs_t"], last_disturb_t=chk_["last_disturb_t"])
                        look_c_ = await self._fresh_look(live, target, k, va, table_z, Zt, o_f_["center_xyz_m"][:2], _open_view_hook(), shared)
                        fresh_pending_.append(dict(chk_, tid=q["tid"], cls=o_f_["class_name"], xy=[round(float(v), 4) for v in o_f_["center_xyz_m"][:2]], from_chain=bool(chained_in), look=look_c_,
                                                   retry_alt_before_look=ra_))      # the retry record of the plan dropped for the look (None: a normal round)
                        if alt_q is not None and stash_keep_ is not None:        # S3-B2 retry path (ra_ / _retry_stash): the failed-method list and attempt count live in the stash;
                            self._retry_stash = stash_keep_                        # put it back, so the next round plans this part again from the new view with the same methods excluded
                        continue                                                 # same k: the normal round at the top plans again (prefetch + choose) from the new view
                if q is None:
                    if P.get("exhausted_direct_view_a") and k > 0 and math.dist(self.tcp()[0], va["position_m"]) > 0.05:   # 11/16 task-12 (off by default): the list is used up away from
                        cur_p, _ = self.oc["_pose"]("/World/IKTarget")                                                    # view A (over a bin, the camera not on the basket): fly to view A
                        await self.fly([[cur_p[0], cur_p[1], Zt], va["position_m"]], va["quaternion_wxyz"], f"k{k+1}:exhausted_view", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"])],   # first and look there (no scan over the bin)
                                       on_frame=_open_view_hook(), **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt], va["position_m"]]))
                        await self.arrive(va["position_m"], 0.004, 90, va["quaternion_wxyz"]); tcp_p, _ = self.tcp()
                    tk = await self.scan(live, target, 0.4, 1.0)
                    _prev_unseen = None
                    while True:
                        if P.get("cloud_grasp"):                                  # 11/16 task-11: as above, after the rescan
                            await self._cloud_prefetch(live, table_z, done_ids, failed_keys)
                        q, n_obj = self.choose(live, target, tcp_p[:2], table_z, done_ids, failed_keys)
                        if q is not None or not P.get("cloud_grasp") or not getattr(self, "_cloud_unseen", None):
                            break
                        _cur_unseen = tuple(self._cloud_unseen)
                        if _prev_unseen is not None and len(_cur_unseen) >= len(_prev_unseen):
                            break
                        _prev_unseen = _cur_unseen
                    if q is None:
                        reloc = self.plan_relocation(live, target, tcp_p[:2], table_z, done_ids, done_relocs) if n_reloc < P["max_relocations"] else None
                        if reloc is None:                                             # crowded cluster: last resort, finger clearance 2 mm instead of 6 mm (first for the target itself, then for a neighbour)
                            self._fb_margin = P["tight_margin"]; self.planner.OPEN_MARGIN_M = P["tight_open_margin"]            # also open the gripper only 10 mm (not 20 mm) wider than the block
                            q, n_obj = self.choose(live, target, tcp_p[:2], table_z, done_ids, failed_keys)
                            if q is not None:
                                c_tight = True
                            elif n_reloc < P["max_relocations"]:
                                reloc = self.plan_relocation(live, target, tcp_p[:2], table_z, done_ids, done_relocs)
                            if q is None and reloc is None:                          # still nothing (a ring of blocks that block each other): fingers may touch a neighbour by 3 mm (pads slide over its edge / nudge it)
                                self._fb_margin = P["touch_margin"]
                                q, n_obj = self.choose(live, target, tcp_p[:2], table_z, done_ids, failed_keys)
                            if q is None and reloc is None:
                                left_ = [t_ for t_ in live.tracks(target, 2) if t_["id"] not in done_ids]
                                pick_l_ = nothing_relook_pick(left_, done_ids, nothing_n_)
                                if pick_l_ is not None:                              # M2b: parts are still in the basket: never end here; lift in place over one of them (another one each round), look again, plan every part again
                                    t_l_ = pick_l_[0]; nothing_n_ += 1
                                    lxy_ = [float(t_l_["center"][0]), float(t_l_["center"][1])]
                                    self.mark(f"k{k+1}:nothing_relook", round=nothing_n_, tid=t_l_["id"], n_left=len(left_), skipped=self.last_skips)
                                    look_n_ = await self._fresh_look(live, target, k, va, table_z, Zt, lxy_, _open_view_hook(), shared)
                                    self.nothing_relook_log.append(dict(round=nothing_n_, k=k + 1, tid=t_l_["id"], look_xy=[round(v_, 4) for v_ in lxy_], n_left=len(left_),
                                                                         skipped=list(self.last_skips or []), look=look_n_))
                                    continue                                          # same k: the top of the loop plans every part again (prefetch + choose) from the new view
                                cpush_ = await self._corner_push(live, target, k, table_z, Zt, done_ids, failed_keys, "nothing_graspable") if (P.get("corner_push", True) and P.get("cloud_grasp")) else None
                                if cpush_ is not None and cpush_.get("pushed"):          # M2b-r3 (DECISIONS #24(m)): a stuck corner bracket_end was pushed over: look in place, plan again (A / W)
                                    cpush_["look"] = await self._fresh_look(live, target, k, va, table_z, Zt, cpush_["look_xy"], _open_view_hook(), shared)
                                    self._corner_push_after(live, target, table_z, cpush_, failed_keys)
                                    continue                                          # same k: the top of the loop plans every part again from the new view
                                self.mark("nothing_graspable", skipped=self.last_skips, reloc=getattr(self, "reloc_diag", None), n_left=len(left_), relook_rounds=nothing_n_)
                                break
                        if reloc is not None:
                            q = reloc["blocker"]; n_reloc += 1                      # every target is blocked by a neighbour: move that neighbour out of the way first
                if (q is not None and not reloc and P.get("corner_push", True) and P.get("cloud_grasp") and q.get("cloud") and q["obj"]["class_name"] == "bracket_end"
                        and hasattr(failed_keys, "attempts") and int(failed_keys.attempts(q["obj"]["center_xyz_m"][:2])) >= 3):      # M2b-r3 (#24(m) trigger a): the part failed >= 3 times and is chosen again
                    cpush_ = await self._corner_push(live, target, k, table_z, Zt, done_ids, failed_keys, "fails>=3", only_tid=q["tid"])
                    if cpush_ is not None and cpush_.get("pushed"):
                        cpush_["look"] = await self._fresh_look(live, target, k, va, table_z, Zt, cpush_["look_xy"], _open_view_hook(), shared)
                        self._corner_push_after(live, target, table_z, cpush_, failed_keys)
                        pre_q = None
                        continue                                                  # same k: plan again from the new view (the chosen plan was made before the push)
                nothing_n_ = 0                                                    # M2b: a plan was chosen -> the next stuck episode gets its full relook rounds again
                q_bin = None
                if P.get("queue") == "distance" and not reloc:                    # 11/10 Q1: this part's own bin and bin map (the previous one stored back)
                    q_bin = self._queue_bin(q["obj"]["class_name"])
                    if q_bin is not None:
                        prev_map_ = live.basket_map
                        bmin, bmax, bmap = q_bin; live.basket_map = bmap; cells = self.basket_cells(bmin, bmax, base_xy)
                        if getattr(prev_map_, "_pbm_orig_update", None) is not None:     # R08 E: the last place in the old bin still waits for its check -> forward frames
                            pbm_lib()["forward_pending"](prev_map_, bmap, getattr(self, "_pbm_pending_rec", None))
                pl = q["plan"]
                if P.get("fold_yaw") and not reloc:                           # 11/10 F1: the equivalent grasp yaw; W9 (Lin 11/16): the one nearest VIEW A's
                    art_ = builtins._arm310d_ik_follow_controller_registry["instance"]._art; i6_ = list(art_.dof_names).index("joint_6_t")   # wrist, not the wrist
                    j6_ = math.degrees(float(art_.get_dof_positions().numpy()[0][i6_]))                                                # now (after a place:
                    y_now_ = min(range(360), key=lambda y: self.pm.quat_angle_deg(self.tcp()[1], self.pm.quat_down_with_yaw(y)))       # turned for the place)
                    y_ref_, j6_ref_ = getattr(self, "y_view_a", None), getattr(self, "j6_view_a", None)
                    fy_ = fold_yaw(float(pl["yaw_deg"]), float(y_ref_), j6_ref_) if y_ref_ is not None else fold_yaw(float(pl["yaw_deg"]), float(y_now_), j6_)
                    fold_rec_ = dict(grasp_from=round(float(pl["yaw_deg"]), 2), y_now=y_now_, j6_now=round(j6_, 1), y_ref=y_ref_,
                                     j6_ref=None if j6_ref_ is None else round(j6_ref_, 1), **fy_)
                    pl["yaw_deg"] = fy_["yaw"]
                else:
                    fold_rec_ = None
                g_ = list(pl["tcp_grasp"]); qd = list(self.pm.quat_down_with_yaw(pl["yaw_deg"]))
                fpo = self.planner.footprint(q["obj"]); r_obj = float(fpo[2]) if fpo[0] == "circle" else 0.5 * math.hypot(*fpo[2])
                gap_open = self.planner.FINGER_GAP_OPEN_M                    # the release opens the gripper fully: the open fingers must also find room
                if P.get("place_release_open") == "grasp" and not reloc:    # 11/09 option: release only as wide as for the grasp -> narrower fingers in the bin
                    gap_open = min(self.planner.FINGER_GAP_OPEN_M, (q["width"] or self.short_side_mm(q["obj"])) / 1000.0 + self.planner.OPEN_MARGIN_M)
                rw_margin = None if reloc else P.get("place_release_margin_m")      # 11/10: one function for the release opening (check = command)
                if rw_margin is not None:
                    plan_w_mm = float(q["width"] or self.short_side_mm(q["obj"]))
                    gap_open = gap_min = release_gap_m(plan_w_mm, None, rw_margin, self.planner.FINGER_GAP_OPEN_M)
                outline = None                                               # 11/09 option P["place_outline"]: place by the object's measured footprint, not the top-face disc
                if P.get("place_outline") and not reloc:
                    o_ = q["obj"]; fs_ = o_.get("footprint_size_mm"); fc_ = o_.get("footprint_center_xy_m")
                    if fs_ and fc_ is not None:
                        outline = dict(size=(fs_[0] / 1000.0, fs_[1] / 1000.0), yaw0=float(o_.get("footprint_yaw_deg") or 0.0), grasp_yaw=float(pl["yaw_deg"]),
                                       off=[float(fc_[0]) - g_[0], float(fc_[1]) - g_[1]])
                t_spot = time.time()
                keep_ = None                                                    # 11/11 C2 tilt_keep: this part's tilted hand (grasp -> place)
                if P.get("tilt_keep") and P.get("tilt_grasp") and (pl.get("tilt") or {}).get("tilt") and not reloc:
                    keep_ = keep_plan(pl, g_, self.arm_base_xy(), self.pm)       # (the record goes into c once c exists, below)
                round_rec_ = None; b_rec_ = None                                # 11/11 Q4 records (flange_round only, switches on)
                if reloc:
                    spot = dict(xy=list(reloc["spot"]), kind="table", unblocks=reloc["unblocks"])
                else:
                    offs = tuple(P.get("place_yaw_offsets", (0.0,)))
                    if P.get("place_align_deg") is not None and outline is not None:     # 11/09 option: turn so the long side points to place_align_deg (world), tried first
                        d_ = ((float(P["place_align_deg"]) - outline["yaw0"] + 90.0) % 180.0) - 90.0
                        offs = (d_,) + tuple(o_ for o_ in offs if abs(o_ - d_) > 1e-6)
                    wrist = self._wrist_model(float(pl["yaw_deg"]), home_q) if P.get("place_wrist_guard") else None
                    spot_kw = dict(outline=outline, rank=P.get("place_rank", "base"), yaw_offsets=offs, yaw_ok=None if wrist is None else wrist["ok"],
                                   **({} if not P.get("place_gap_tiers") else dict(gap_tiers=tuple(P["place_gap_tiers"]))))
                    if P.get("round_no_wrist_turn") and q["obj"]["class_name"] == "flange_round":     # 11/11 Q4 B: the smallest wrist turn first
                        spot_kw["yaw_offsets"] = tuple(round_place_offsets(float(pl["yaw_deg"]), offs, None if wrist is None else wrist["ok"]))
                        b_rec_ = dict(order=list(spot_kw["yaw_offsets"]))
                    if keep_ is not None:                                         # 11/11 C2 tilt_keep: the tilted hand at the place (mask + lean to the base)
                        keep_mask_on(self, bmap, keep_); yo_ = spot_kw.get("yaw_ok")
                        spot_kw["yaw_ok"] = (lambda y_, yo_=yo_: (yo_ is None or yo_(y_)) and keep_lean_ok(keep_, y_, bmin, bmax, base_xy))
                    if P.get("place_lowest"):
                        lw_ = pll_spot(self, bmap, outline, r_obj, float(pl["yaw_deg"]), q["obj"]["class_name"], spot_kw.get("yaw_ok"), "grasp")
                        if lw_ is None and keep_ is not None:
                            lw_ = pll_spot(self, bmap, outline, r_obj, float(pl["yaw_deg"]), q["obj"]["class_name"], yo_, "grasp")
                        if lw_ is None:
                            raise RuntimeError(f"place_lowest found no valid spot: {getattr(self, '_pll_why', None)}")
                        spot = lw_
                    else:
                        lw_ = None
                        spot = bmap.pick_spot(r_obj, pl["yaw_deg"], gap_open, self.planner, base_xy, **spot_kw)
                        if spot is None:
                            raise RuntimeError("pick_spot found no valid spot (fallback chain removed in R4)")
                    if P.get("round_yaw_along_carry") and q["obj"]["class_name"] == "flange_round" and lw_ is None:   # 11/11 Q4 A: closing axis along the carry (W11 lowest spot: the grasp yaw kept, W9)
                        a_, round_rec_ = self._round_along(q, pl, g_, spot, bmap, r_obj, gap_open, outline, home_q, live, spot_kw, base_xy, failed_keys)
                        round_rec_["used"] = "A" if a_ is not None else "original"
                        if a_ is not None:
                            pl["yaw_deg"] = a_["yaw"]; qd = list(self.pm.quat_down_with_yaw(a_["yaw"])); spot = a_["spot"]; wrist = a_["wrist"]; outline = a_["outline"]
                            spot_kw = dict(spot_kw, outline=outline, yaw_offsets=(0.0,), yaw_ok=wrist["ok"])   # a re-spot after the close keeps the A yaw
                    if P.get("place_lowest") and lw_ is None:                     # R08 E (supervisor 11/17): why the lowest spot was not used (record only; after Q4 A, which replaces spot)
                        spot = dict(spot, lowest_skipped=dict(getattr(self, "_pll_why", None) or dict(why="unknown"), tilt_keep=keep_ is not None))
                cell = list(spot["xy"])
                c = dict(k=k + 1, tid=q["tid"], cls=q["obj"]["class_name"], conf=q["obj"]["conf"], plan_grasp=g_, cell=list(cell), spot=spot, place_changes=[], kind="relocate" if reloc else "pick", tight=self._fb_margin is not None,
                         grasp_yaw_deg=round(float(pl["yaw_deg"]), 2), place_search_ms=round(1000 * (time.time() - t_spot), 1), outline=outline,
                         plan_top_z=dict(top_z=q["obj"].get("top_z_m"), top_z_n=q["obj"].get("top_z_n"), obs_t=q["obj"].get("obs_t"), top_z_oldest_t=q["obj"].get("top_z_oldest_t"),
                                         top_z_raw_m=q["obj"].get("top_z_raw_m")))     # S3-C record: the planning height / frames used / the points' frame time (also for a pick that stops at the pre-confirm)
                if fresh_pending_:                                              # M2a-fresh record: the looks made before this plan was taken (stale points)
                    c["fresh_looks"] = fresh_pending_
                fresh_pending_ = []; fresh_n_ = 0
                if ra_ is not None:                                            # S3-B2 record: how this attempt followed the failed one (path 3 = alternative of the same plan, 5 = one-part replan, None = normal round)
                    if not ra_.get("used") and ra_.get("cls") is not None:
                        ra_["next_is_same_part"] = bool(q["obj"]["class_name"] == ra_["cls"] and math.dist(q["obj"]["center_xyz_m"][:2], ra_["fail_xy"]) <= RETRY_NEAR_M)
                    c["retry_alt"] = ra_
                if q.get("queue") is not None:                               # 11/10 Q1 record: queue position, distance, bin of this part, bin switch
                    c["queue"] = dict(q["queue"], dest=getattr(self, "dest", None), bin_switched=q_bin is not None, chained_in=bool(chained_in))
                if P.get("outline_diag") and q["obj"].get("fp_diag") is not None:    # 11/10 stage 4a, record only: the chosen target as seen at view A
                    t_npz = time.time(); arr_ = q["obj"].get("_diag_arrays") or {}; f_npz = os.path.join(run, f"k{k+1}_target_view_a.npz")
                    try:
                        np.savez(f_npz, **arr_)
                    except Exception as e_:
                        f_npz = "error: " + repr(e_)
                    c["outline_diag"] = dict(q["obj"]["fp_diag"], npz=f_npz, used=dict(size_mm=q["obj"].get("footprint_size_mm"), yaw_deg=q["obj"].get("footprint_yaw_deg")),
                                             save_ms=round(1000 * (time.time() - t_npz), 1))
                place_yaw = float(spot.get("yaw_deg", pl["yaw_deg"])) if not reloc else float(pl["yaw_deg"])
                if P.get("save_map_snapshot") and not reloc:                  # 11/10 G0 (record only): the bin map this place decision used
                    try:
                        f_map = os.path.join(run, f"k{k+1}_bin_map.npz"); c["map_snapshot"] = dict(path=f_map, free_ratio=bmap.snapshot(f_map))
                    except Exception as e_:
                        c["map_snapshot"] = dict(error=repr(e_))
                if fold_rec_ is not None:                                     # 11/10 F1: a place turn over 90 deg -> the 180-deg twin (the part turns with it:
                    wrap_ = lambda a: (a + 180.0) % 360.0 - 180.0           # its outline flips) if that spot is still free and the wrist can take it
                    tn_ = wrap_(place_yaw - pl["yaw_deg"]); fold_rec_["place_from"] = round(place_yaw, 2); fold_rec_["place_turn_from"] = round(tn_, 2)
                    if abs(tn_) > 90.0 and not spot.get("fallback") and spot.get("via") != "lowest":
                        alt_ = pl["yaw_deg"] + wrap_(tn_ + 180.0)
                        ok_alt_ = bmap.evaluate(spot["xy"], r_obj, alt_, gap_open, self.planner, gap=min(spot_kw.get("gap_tiers") or (0.003,)), outline=outline)[0] \
                            and (wrist is None or wrist["ok"](alt_))
                        fold_rec_["place_flip_tried"] = round(alt_, 2); fold_rec_["place_flip_free"] = bool(ok_alt_)
                        if ok_alt_:
                            place_yaw = alt_; spot = dict(spot, yaw_deg=round(alt_, 2), folded=True); c["spot"] = spot
                    fold_rec_["place_yaw"] = round(place_yaw, 2); fold_rec_["place_turn"] = round(wrap_(place_yaw - pl["yaw_deg"]), 2)
                    c["fold"] = fold_rec_
                qp = qd if abs(place_yaw - pl["yaw_deg"]) < 1e-6 else list(self.pm.quat_down_with_yaw(place_yaw))     # 11/09: the hand may turn for the place (yaw_offsets)
                if keep_ is not None:                                           # 11/11 C2: the place keeps the grasp's tilt (turned about world z only)
                    c["tilt_keep"] = dict(keep_["rec"])
                    qp = keep_q(self.pm, keep_, place_yaw); c["tilt_keep"]["place_yaw"] = round(float(place_yaw), 2)
                    c["tilt_keep"]["lean_to_base_at_place"] = bool(keep_lean_ok(keep_, place_yaw, bmin, bmax, base_xy))
                if P.get("place_wrist_guard") and not reloc and wrist is not None:     # 11/09: what the wrist joint is predicted to do (report)
                    c["wrist_guard"] = dict(wrist["info"], place=wrist["pred"](place_yaw))
                c["place_yaw_deg"] = round(place_yaw, 2); c["retry_change"] = q.get("retry_change")
                if round_rec_ is not None or b_rec_ is not None:                # 11/11 Q4 record: yaws, carry-axis angle, predicted wrist turn
                    wr_ = (place_yaw - pl["yaw_deg"] + 180.0) % 360.0 - 180.0
                    fin_ = dict(final_grasp_yaw=round(float(pl["yaw_deg"]), 2), place_yaw=round(place_yaw, 2), j6_turn_pred=round(wr_, 2),
                                angle_final=round(axis_angle(pl["yaw_deg"], math.degrees(math.atan2(cell[1] - g_[1], cell[0] - g_[0]))), 1))
                    if round_rec_ is not None:
                        c["round_yaw"] = dict(round_rec_, **fin_)
                    if b_rec_ is not None:
                        c["round_place"] = dict(b_rec_, **fin_)
                if P.get("width_check") == "neighbor" and not reloc:          # 11/10: neighbours in the open-finger span, from the view A tracks
                    nb_ = finger_span_neighbors(self.planner, g_[:2], pl["yaw_deg"], self.gap_mm_for_deg(pl["open_deg"]) / 1000.0,
                                                [o_ for o_ in self._objs(live) if o_["_tid"] != q["tid"]])
                else:
                    nb_ = None
                live.hud = f"{'move aside' if reloc else 'pick'} {k+1}: {c['cls']} track {q['tid']}"
                preshape = [pl["open_deg"]]                              # applied only once the hand is clear of the block it just released (feedback-2 #1)
                def _preshape_hook():
                    if preshape and self.tcp()[0][2] >= Zt - P["preshape_clear_m"]:
                        self.grip["gripper_set_angle_deg"](preshape.pop())
                cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                top_z_ = float(q["obj"].get("top_z_m") or (g_[2] + 0.02))
                carry_c_ = ((pl.get("cloud") or {}).get("carry") or {}) if (P.get("cloud_grasp") and not reloc) else {}
                if carry_c_.get("carry_z"):                                     # 11/16 task-11: the cloud plan's carry = max(transit, wall top + hang + 30 mm)
                    Zt = max(Zt, float(carry_c_["carry_z"]))
                legs_ = approach_legs(cur_p, g_, Zt, top_z_, qd, empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"]), P["fillet_down"], P.get("approach"), P.get("rotate_before_descent"))   # 11/10 E
                if P.get("tilt_grasp") and pl.get("tilt") and not reloc:        # 11/11 A2: tilted / lower-carry grasp (the plan from _pick_select)
                    tilt_ = tilt_motion_plan(pl["tilt"], g_, float(pl["yaw_deg"]), self.arm_base_xy(), (Zt if carry_c_.get("carry_z") else P["transit_z"]), top_z_,
                                             (P.get("approach") or {}), self.pm)
                    Zt = tilt_["zt"]; qd = tilt_["q"]
                    legs_ = tilt_approach_legs(cur_p, tilt_, empty_fillet(tilt_["zt"], getattr(self, "src_rim", None), P["fillet"]), P.get("approach") or {})
                    c["tilt"] = tilt_["rec"]
                if carry_c_:                                                    # 11/16 task-11 (record): the carry used and its clearance over the wall (never a skip)
                    zt_before_ = float(Zt); Zt = cloud_transit_z(Zt, carry_c_)    # task-14: nothing after the plan may lower the carry
                    if tilt_ is not None and Zt > tilt_["zt"] + 1e-9:            # the tilted extraction ends at tilt_["zt"]; the carry legs then use the raised Zt
                        c["cloud_carry_raised_after_tilt_mm"] = round(1000 * (Zt - tilt_["zt"]), 1)
                    c["cloud_carry"] = dict(carry_c_, zt_motion=round(zt_before_, 4), zt_used=round(float(Zt), 4),
                                            clear_used_mm=round(1000 * (float(Zt) - carry_c_["hang_m"] - carry_c_["rim"]), 1),
                                            clear_after_sag_mm=round(1000 * (float(Zt) - carry_c_["hang_m"] - carry_c_["rim"]) - 12.6, 1))
                tid = q["tid"]; c["chained"] = bool(chained_in)
                # runB1:name-sync (report only): pair with the LIVE truth of the parts still in the source basket at this very moment (also for a chained pick), not the round-start truth0
                gt_name = nearest_in_source(self.truth(), g_, getattr(self, "src_inner", None), margin=0.02) or (min(truth0, key=lambda n: math.dist(truth0[n][:2], g_[:2])) if truth0 else None)
                self.target_name = gt_name
                if not hasattr(self, "target_names"):
                    self.target_names = {}
                self.target_names[q["tid"]] = gt_name; self.tid_truth = {**getattr(self, "tid_truth", {}), q["tid"]: gt_name}

                g0 = [g_[0], g_[1]]; end_xy = [g_[0], g_[1]]; c["refine_log"] = []
                rt_mode_ = P.get("retarget_mode"); rt_ref_ = rt_end0_ = None       # 11/16 W1 (off = before): follow the part's MOVE, not its centre
                if rt_mode_ == "delta":                                          # the track centre the plan was made with + the planned leg-1 end
                    rt_ref_ = [float(v) for v in q["obj"]["center_xyz_m"][:2]]; rt_end0_ = [float(v) for v in legs_[0]["pts"][-1][:2]]
                    c["retarget_ref"] = dict(mode=rt_mode_, center_ref=[round(v, 5) for v in rt_ref_], end0=[round(v, 5) for v in rt_end0_])
                others_xy = [np.array(t["center"][:2]) for t in live.tracker.tr if t["id"] != tid]       # the neighbours we already know: never the block we are going for
                fp_ = self.planner.footprint(q["obj"])                       # expected blob extent (mm): a circle -> diameter; a rectangle -> short side .. diagonal (any yaw)
                ext_lo, ext_hi = (2000.0 * fp_[2],) * 2 if fp_[0] == "circle" else (1000.0 * min(fp_[2]), 1000.0 * math.hypot(*fp_[2]))

                wall_ref_ = [float(v) for v in legs_[0]["pts"][-1][:2]]; src_in_ = getattr(self, "src_inner", None)   # spec03-003b: plan point of leg 1

                def retarget(tp):                                            # spec03-003b: the live correction never moves toward a near source wall
                    r_ = _retarget_raw(tp)
                    if r_ is None:
                        return None
                    xy_, hit_ = wall_clamp_xy(r_, wall_ref_, src_in_)
                    if hit_:
                        c.setdefault("retarget_wall_clamp", []).append(dict(raw=[round(float(v), 4) for v in r_[:2]], ax=hit_))
                        if end_xy[0] == r_[0] and end_xy[1] == r_[1]:
                            end_xy[0], end_xy[1] = xy_
                    return xy_

                def _retarget_raw(tp, tid=tid, g_=g_):
                    mode = P["visual_refine"]
                    if mode and g_[2] + P["refine_z_m"][0] <= tp[2] <= g_[2] + P["refine_z_m"][1]:
                        # Final correction from the video while the hand comes down (no stop, no extra leg). The class-free depth blob of the target:
                        # "change": used only when it is far from the scanned position (the block moved), because its centroid is 2-6 mm off (worse than the
                        # still-scan track, 0.1-0.6 mm); "estimate": always (kept to measure the difference).
                        b, age = live.blob_near(end_xy, 0.05, 0.25)
                        if b is not None and (not (ext_lo - 15 <= min(b["extent_mm"]) and max(b["extent_mm"]) <= ext_hi + 15)
                                              or any(float(np.hypot(b["xy"][0] - o_[0], b["xy"][1] - o_[1])) < 0.02 for o_ in others_xy)):
                            b = None                                       # not our block: wrong size (against ITS footprint: short side .. diagonal), or a known neighbour (or the hand)
                        if b is not None:
                            d = float(np.hypot(b["xy"][0] - g0[0], b["xy"][1] - g0[1]))
                            c["refine_log"].append(dict(tcp_z=round(float(tp[2]), 3), d_mm=round(1000 * d, 1)))
                            if mode == "estimate" or d > P["moved_m"]:
                                end_xy[0], end_xy[1] = b["xy"][0], b["xy"][1]
                                return b["xy"]
                        return None
                    if tp[2] < g_[2] + 0.10:                              # last 10 cm: the hand is in the way of the camera
                        return None
                    tk = next((t for t in live.tracker.tr if t["id"] == tid), None)
                    if tk is None or tk["n"] < 3 or live.sim_f / 60.0 - tk["last_t"] > 0.5:
                        return None
                    return retarget_target(rt_mode_, tk["center"], rt_ref_, rt_end0_)     # W1: off = tk["center"][:2] as before
                if not reloc and q.get("cloud"):                               # M2a-fresh record (and the number the smoke counts): at the start of the descent legs, were the plan's points older than the last disturbance near it?
                    c["fresh_check"] = dict(plan_obs_stale(q["obj"].get("obs_t"), q["obj"]["center_xyz_m"][:2], live.__dict__.get("disturb_log")), n_looks=len(c.get("fresh_looks") or []))
                self.mark(f"k{k+1}:leg_start")
                self.retargets = 0; i_log0 = len(self.tcp_log)
                pre_fail_ = None                                               # S2c-2: set when the pre-height depth check does not find the target
                for li_, lg_ in enumerate(legs_):                              # 11/10 E: one leg as before, or fast to the pre height + slow straight down
                    if li_ == len(legs_) - 1 and len(legs_) > 1 and tilt_ is not None:     # 11/11 A2: down the hand axis, shifted as leg 1's end was retargeted
                        cur_t, _ = self.oc["_pose"]("/World/IKTarget")
                        end_xy[0], end_xy[1] = g_[0] + float(cur_t[0]) - tilt_["pre"][0], g_[1] + float(cur_t[1]) - tilt_["pre"][1]
                        lg_ = dict(lg_, pts=[[end_xy[0], end_xy[1], g_[2]]])
                    elif li_ == len(legs_) - 1 and len(legs_) > 1:
                        cur_t, _ = self.oc["_pose"]("/World/IKTarget"); end_xy[0], end_xy[1] = float(cur_t[0]), float(cur_t[1])   # straight down from where leg 1 ended
                        lg_ = dict(lg_, pts=[[end_xy[0], end_xy[1], g_[2]]])
                    qv_ = None; hook_ = _preshape_hook
                    if li_ == 0 and len(legs_) > 1 and chained_in and not reloc and getattr(self, "y_view_a", None) is not None:   # W9 (Lin 11/16): the way
                        qv_ = list(self.pm.quat_down_with_yaw(self.y_view_a))   # back from a place: the wrist turns to its view-A angle first (camera
                        y_cur_ = min(range(360), key=lambda y: self.pm.quat_angle_deg(self.tcp()[1], self.pm.quat_down_with_yaw(y)))   # straight), keeps
                        rt_ = c["return_turn"] = dict(y_from=y_cur_, y_ref=self.y_view_a, y_to=round(float(pl["yaw_deg"]), 2),       # it, and turns to the
                                                      released=self._wrist_now())                                                     # grasp angle before
                        sib_ = getattr(self, "src_inner", None)                                                                       # the pre-grasp point;

                        def hook_(rt_=rt_, sib_=sib_):                          # W9c record: the camera when the HAND first is over the basket's inner box
                            _preshape_hook()
                            if sib_ is not None and "over_basket" not in rt_:
                                tp_ = self.tcp()[0]
                                if sib_[0][0] <= tp_[0] <= sib_[1][0] and sib_[0][1] <= tp_[1] <= sib_[1][1]:
                                    rt_["over_basket"] = dict(self._wrist_now(), t_leg=round((self.f - f_leg_) / 60.0, 3))
                    f_leg_ = self.f
                    await self.fly(lg_["pts"], lg_["q"], f"k{k+1}:to_grasp" if li_ == len(legs_) - 1 else f"k{k+1}:to_pre_grasp", lg_["radii"],  # W9c: turn 1
                                   retarget=retarget if li_ == 0 else None, on_frame=hook_, vmax=lg_["vmax"], amax=lg_["amax"],                 # done before the
                                   **({} if qv_ is None else dict(q_via=qv_, via_box=getattr(self, "src_inner", None))))                    # basket's box
                    if qv_ is not None:
                        c["return_turn"]["plan"] = getattr(self, "last_turn_plan", None); c["return_turn"]["at_pre"] = self._wrist_now()
                    if (getattr(self, "abort_leg", None) or {}).get("kind") == "stuck":   # R12 T3 (Lin 11/17): stuck in place on the way -> no descent, no close;
                        c["stuck"] = dict(self.abort_leg); self.abort_leg = None    # its own flag cleared here; the abort path below goes up and the next part
                        self.mark(f"k{k+1}:stuck", **c["stuck"]); break             # is chosen (failed_keys records why = "stuck")
                    if li_ == 0 and len(legs_) > 1:                                # W14 (Lin 11/10 E「轉完才下降」): fly ends when the TARGET is at the pre point, the hand may
                        cur_t, _ = self.oc["_pose"]("/World/IKTarget")          # still lag (sort 021409 r1 k18: 13.6 deg / 57 mm) -> wait there with fast_pick.arrive's own
                        e0_ = float(self.pm.quat_angle_deg(self.tcp()[1], lg_["q"]))   # thresholds (3 mm, 2.0 deg), frames running, at most grasp_arrive_s; a timeout
                        af_pre_ = 150 if P.get("grasp_arrive_s") is None else max(1, int(math.ceil(P["grasp_arrive_s"] * 60.0 / self.spf)))   # goes down as before (recorded)
                        n_pre_ = await self.arrive([float(v) for v in cur_t], 0.003, af_pre_, lg_["q"])
                        c["arrive_pre"] = dict(frames=n_pre_, max_frames=af_pre_, sim_s=round(n_pre_ * self.spf / 60.0, 2), timed_out=n_pre_ >= af_pre_,
                                               err_deg_before=round(e0_, 2), err_deg_after=round(float(self.pm.quat_angle_deg(self.tcp()[1], lg_["q"])), 2))
                        c["pre_confirm"] = await self._pre_confirm(live, pre_confirm_center(cur_t, g_, None if tilt_ is None else tilt_["pre"]), top_z_)    # S2c-2: still a part under the descent point?
                        if c["pre_confirm"]["ok"] and not reloc and q.get("cloud"):      # M2a-fresh: present, but is its top face where the plan says? (the points the plan used may be older than a slump of the pile)
                            ref_ = plan_circle_z((q["obj"].get("_diag_arrays") or {}).get("pts"), c["pre_confirm"]["center"], c["pre_confirm"].get("radius_m"), top_z_)
                            dr_ = dict(topz_drift_decide(c["pre_confirm"].get("z_med"), ref_), z_ref=ref_, ref_kind="plan_circle_median" if ref_ is not None else "none")
                            spot_k_ = (round(c["pre_confirm"]["center"][0] / 0.02), round(c["pre_confirm"]["center"][1] / 0.02)); dl_ = live.__dict__.setdefault("drift_looks", {})
                            dr_["looks_before"] = int(dl_.get(spot_k_, 0)); c["pre_confirm"]["top_z_drift"] = dr_
                            if dr_["exceeds"] and dl_.get(spot_k_, 0) < DRIFT_RELOOK_MAX_PER_SPOT:
                                dl_[spot_k_] = dl_.get(spot_k_, 0) + 1
                                c["pre_confirm"]["ok"] = False; c["pre_confirm"]["reason"] = "top face %.1f mm off the plan (limit %.1f mm): look again" % (1000 * dr_["drift_m"], 1000 * dr_["max_m"])
                        if not c["pre_confirm"]["ok"]:
                            pre_fail_ = c["pre_confirm"]; break                  # no descent, no close
                if pre_fail_ is not None:                                      # S2c-2: not confirmed at the pre height: up in place, look again, choose again (nothing recorded as a failed try)
                    c["retargets"] = self.retargets
                    await self._pre_confirm_fail(live, target, k, c, tid, pre_fail_, va, table_z, _open_view_hook())
                    cycles.append(c); k += 1
                    continue
                if preshape:
                    self.grip["gripper_set_angle_deg"](preshape.pop())
                c["retargets"] = self.retargets
                live.paused = True                                       # from here the hand hides the object: freeze the tracker
                af_ = 150 if P.get("grasp_arrive_s") is None else max(1, int(math.ceil(P["grasp_arrive_s"] * 60.0 / self.spf)))   # 11/10: arrive counts APP frames
                n_af = 0 if c.get("stuck") else await self.arrive([end_xy[0], end_xy[1], g_[2]], 0.003, af_, qd)      # the corrected end point, not the planned one (else it waits the full 2.5 s); R12 T3: stuck -> no wait
                c["arrive_grasp"] = dict(frames=n_af, max_frames=af_, sim_s=round(n_af * self.spf / 60.0, 2), timed_out=n_af >= af_)
                fd_ = self.finger_deg(); c["finger_at_grasp"] = dict(deg=round(fd_, 2), gap_mm=round(self.gap_mm_for_deg(fd_), 1), planned_open_deg=pl.get("open_deg"),   # 11/10 record
                                                                     planned_gap_mm=None if pl.get("open_deg") is None else round(self.gap_mm_for_deg(pl["open_deg"]), 1))
                tkn = next((t for t in live.tracker.tr if t["id"] == tid), None)
                tcp_p, _ = self.tcp()
                c["tcp_at_close"] = [round(float(v), 4) for v in tcp_p]
                if P.get("pick_wall_check") or P.get("tilt_grasp"):                # 11/11 R5 A1 record (tilt_check C1 / C3): the hand at the close
                    c["hand_at_close"] = dict(tcp=[round(float(v), 5) for v in tcp_p], quat=[round(float(v), 6) for v in self.tcp()[1]])
                    c["part_at_close"] = part_at_close_rec(gt_name)                 # 11/11 fix-A1 record (scoring only, never used by the arm)
                if P.get("cloud_grasp") and not reloc and pl.get("cloud"):          # 11/16 task-11 更正 2 (record): tilt, direction, arrival error, joint margins
                    c["cloud_reach"] = dict(mode=pl["cloud"].get("mode"), tilt_signed=pl["cloud"].get("tilt_signed"), direction=pl["cloud"].get("direction"),
                                            own_hits=pl["cloud"].get("own_hits"), nb_hits=pl["cloud"].get("nb_hits"),
                                            err_mm=round(1000 * math.dist(tcp_p, [end_xy[0], end_xy[1], g_[2]]), 1),
                                            err_deg=round(float(self.pm.quat_angle_deg(self.tcp()[1], qd)), 2), arrive_timed_out=bool(n_af >= af_), **cloud_joint_margins())
                c["descent"] = dict(descent_metrics(self.tcp_log[i_log0:], top_z_, end_xy, legs_[-1].get("pre_z", g_[2] + 0.10)),      # 11/10 E record
                                    legs=[lg_["part"] for lg_ in legs_], pre_z=legs_[-1].get("pre_z"), top_z=round(top_z_, 4),
                                    top_z_n=q["obj"].get("top_z_n"), obs_t=q["obj"].get("obs_t"), top_z_oldest_t=q["obj"].get("top_z_oldest_t"), top_z_raw_m=q["obj"].get("top_z_raw_m"))   # S3-C record: frames used / time of the frame the points came from / oldest frame / that frame's own single-frame top_z
                tru_ = self.truth().get(gt_name) if gt_name else None                       # report only: how far from the block's true centre the hand is when it closes
                if tru_:
                    c["grasp_err_mm"] = round(1000 * math.dist(tcp_p[:2], tru_[:2]), 1)
                self.mark(f"k{k+1}:at_grasp"); t_arr = self.f
                hg_ = height_gate(tcp_p[2], g_[2], None if reloc else P.get("grasp_height_tol_m"))
                if c.get("stuck"):                                            # R12 T3: stuck before the pre-grasp point: do not close (-> abort, next part)
                    c["grip"] = dict(holding=False, theta_contact_pred=None, contact_deg=None, frames=0, skipped="stuck")
                elif not hg_["ok"]:                                           # 11/10: the hand did not get down to the grasp height: do not close (-> abort, retry)
                    c["height_miss"] = hg_; c["grip"] = dict(holding=False, theta_contact_pred=None, contact_deg=None, frames=0, skipped="height not reached")
                    self.mark(f"k{k+1}:height_miss", dz_mm=hg_["dz_mm"])
                else:
                    wf_ = (pl.get("cloud") or {}).get("width_finger_m") if (P.get("width_from_cloud") and not reloc) else None   # W7: the finger-layer width
                    c["grip"] = await self.close_once(1000.0 * wf_ if wf_ else (q["width"] or 40.0))
                    self.mark(f"k{k+1}:closed", holding=c["grip"]["holding"], frames=c["grip"]["frames"])   # S2b: only a real close_once() emits closed (stuck / height_miss never closed the fingers)
                pred_c = c["grip"]["theta_contact_pred"]; con_c = c["grip"]["contact_deg"]
                c["width_mismatch_deg"] = None if con_c is None else round(con_c - pred_c, 2)       # information only: the squeeze corrects small yaw errors
                gap_c = None if con_c is None else self.gap_mm_for_deg(con_c)
                short_mm = self.short_side_mm(q["obj"]); plan_w = q["width"] or short_mm
                wf_c = (pl.get("cloud") or {}).get("width_finger_m") if (P.get("width_from_cloud") and not reloc) else None   # W7 (off: None, as before)
                if wf_c:
                    plan_w = 1000.0 * float(wf_c)
                c["grip_width_mm"] = dict(closed=None if gap_c is None else round(gap_c, 1), planned=round(plan_w, 1), short_side=round(short_mm, 1))
                if wf_c:
                    c["grip_width_mm"]["source"] = "cloud finger layer"; c["grip_width_mm"]["finger"] = (pl.get("cloud") or {}).get("width_finger")
                c["width_mismatch"] = bool(gap_c is None or not (P["width_tol_mm"][0] * short_mm <= gap_c <= plan_w + P["width_tol_mm"][1]))
                if wf_c:                                                      # W7: against the measured finger-layer width; only "no contact" lets go
                    c["width_check"] = width_gate_cloud(gap_c, plan_w, P["width_tol_mm"], nb_)
                    c["width_mismatch"] = bool(c["width_check"]["out_of_tol"])
                    firm = c["grip"]["holding"] and not c["width_check"]["abort"]
                elif P.get("width_check", "abort") == "abort":
                    firm = c["grip"]["holding"] and not c["width_mismatch"]
                else:                                                         # 11/10: abort on the width only with a neighbour near the fingers
                    c["width_check"] = width_gate(P["width_check"], gap_c, plan_w, short_mm, P["width_tol_mm"], nb_, dz_mm=hg_["dz_mm"],
                                                  height_tol_mm=None if P.get("grasp_height_tol_m") is None else 1000 * P["grasp_height_tol_m"])
                    firm = c["grip"]["holding"] and not c["width_check"]["abort"]
                tugs = 0; tug_merged_ = False
                x_p, y_p = end_xy[0], end_xy[1]                                  # stage5-pre-P1b: the real closing point (after the retarget), not the planned g_
                if firm and not reloc and P.get("wall_peel", True):              # spec03-003b: a part close to a source wall is slid away from it (at the
                    pv_ = wall_peel_vec((q["obj"].get("_diag_arrays") or {}).get("pts"), WALL_INNER, getattr(self, "src_rim", None))   # grasp height) before the lift
                    if pv_ is not None:
                        x_p, y_p = end_xy[0] + pv_[0], end_xy[1] + pv_[1]
                        await self.fly([[x_p, y_p, g_[2] + WALL_PEEL_UP_M]], qd, f"k{k+1}:wall_peel", [], carrying=True, vmax=WALL_PEEL_V, amax=WALL_PEEL_A)
                        c["wall_peel"] = dict(vec_mm=[round(1000 * v, 1) for v in pv_])
                merge_ok_ = bool(P.get("tug_into_lift") and (P.get("approach") or {}).get("lift_m")
                                 and ((tilt_ is None and keep_ is None) or (P.get("tug_into_lift_keep") and keep_ is not None)))   # 11/16 task-12; 11/17 P3 ⑤ (Lin "可以"): tilt_keep too -- its slow lift
                #                                                                    is the same vertical 30 mm lift with qd (= the tilted hand, tilt_["q"]); the tug uses that qd as well
                if firm:                                                      # tug test: lift 12 mm, the finger must not move and must keep pushing
                    # stage5-pre-P1 (Lin 2026-12-14 #5 plan A(b)): a single test, no set-down-and-re-squeeze retry (+3 deg is past PhysX maxForce saturation);
                    # a slip or low lag aborts this grasp, the stage-3 re-look takes over
                    a0, _ = self.grip_firm()
                    if merge_ok_:                                                 # 11/16 task-12: the test IS the slow lift (30 mm, its speed): one stop less
                        ap_m = P["approach"]
                        await self.fly([[x_p, y_p, g_[2] + ap_m["lift_m"]]], qd, f"k{k+1}:lift_slow_tug", [], carrying=True, vmax=ap_m.get("v"), amax=ap_m.get("a"))
                        tug_merged_ = True
                    else:
                        await self.fly([[x_p, y_p, g_[2] + P["tug_lift_m"]]], qd, f"k{k+1}:tug", [], carrying=True, amax=P.get("tug_a"))   # W15: tug keeps its own a
                    a1, lag1 = self.grip_firm(); tugs += 1
                    if not (a1 - a0 < P["tug_slip_deg"] and lag1 >= P["min_lag_deg"]):
                        if merge_ok_:                                             # the scoreboard reads k{n}:tug + k{n}:abort; a non-merged fly label is already k{n}:tug
                            self.mark(f"k{k+1}:tug", slip_deg=round(a1 - a0, 2), lag_deg=round(lag1, 2), merged=True)
                        firm = False
                    c["tug"] = dict(tests=tugs, finger_deg=round(a1, 2), lag_deg=round(lag1, 2))
                    if tug_merged_:
                        c["tug"]["merged_into_lift"] = True                       # 11/16 task-12: the first test was the slow lift
                if firm and rw_margin is not None:                                # 11/10: the opening the release will really use, from the measured close
                    gap_open = release_gap_m(plan_w_mm, gap_c, rw_margin, self.planner.FINGER_GAP_OPEN_M); t_rc = time.time()
                    tier_ = min(spot_kw.get("gap_tiers") or (0.003,))
                    free_, _v = bmap.evaluate(cell, r_obj, place_yaw, gap_open, self.planner, gap=tier_, outline=outline)
                    c["spot_recheck"] = dict(free=bool(free_), gap_mm=round(1000 * gap_open, 1), tier_mm=round(1000 * tier_, 1), re_spot=False)
                    if not free_ and not (P.get("place_lowest") and spot.get("via") == "lowest"):   # 11/16 W11: the lowest spot is decided again over the bin, not by the free check
                        new_ = bmap.pick_spot(r_obj, pl["yaw_deg"], gap_open, self.planner, base_xy, **spot_kw) or spot
                        c["spot_recheck"].update(re_spot=True, from_xy=list(cell), spot=new_)
                        spot = c["spot"] = new_; cell[0], cell[1] = spot["xy"]
                        place_yaw = float(spot.get("yaw_deg", pl["yaw_deg"])); c["place_yaw_deg"] = round(place_yaw, 2)
                        qp = qd if abs(place_yaw - pl["yaw_deg"]) < 1e-6 else list(self.pm.quat_down_with_yaw(place_yaw))
                        if keep_ is not None:                                   # 11/11 C2: still the tilted hand after a new spot
                            qp = keep_q(self.pm, keep_, place_yaw)
                    c["spot_recheck"]["ms"] = round(1000 * (time.time() - t_rc), 1)
                    c["release_width"] = dict(planned_mm=round(plan_w_mm, 1), closed_mm=None if gap_c is None else round(gap_c, 1), margin_mm=round(1000 * rw_margin, 1),
                                              check_mm=round(1000 * gap_open, 2))
                self.abort_leg = None; drop_hist = []; drop_base = self.rq.drop_count     # 0b-B09: report-layer drop events are counted from the start of the carry
                def _drop_hook():                                             # 0b-B09: report layer only: gOBJ 2 -> 3 = main signal, gPO closing >= 14 counts in 0.2 s = backup
                    if not P.get("drop_detect_counts") or self.abort_leg:
                        return
                    rep_ = self.gripper_report()                              # a reading of this very frame (same finger and t as the tcp_log one: stepping twice in a frame is idempotent)
                    drop_hist.append((self.f / 60.0, rep_.gPO)); del drop_hist[:-40]
                    # main signal = the report layer's event counter (never cleared, cannot be eaten by whoever stepped the report first): no 2 -> 3 frame is missed
                    r_ = drop_detect(drop_hist[-12:], P["drop_detect_counts"], P.get("drop_window_s", 0.2), obj_dropped=self.rq.drop_count > drop_base)
                    if r_ is not None:
                        self.abort_leg = r_
                if firm and keep_ is not None and tug_merged_ and tugs == 1:       # 11/17 P3 ⑤: the merged first test already was this slow lift
                    Zt = max(P["transit_z"], float((c.get("cloud_carry") or {}).get("zt_used") or 0.0))   # spec03-003b: never below the cloud carry
                elif firm and keep_ is not None:                                   # 11/11 C2 tilt_keep (Lin: lift at this angle, move, put down): no turn
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget"); ap_ = P.get("approach") or {}; Zt = max(P["transit_z"], float((c.get("cloud_carry") or {}).get("zt_used") or 0.0))
                    await self.fly([[cur_p[0], cur_p[1], cur_p[2] + float(ap_.get("lift_m", 0.03))]], qd, f"k{k+1}:lift_slow", [], carrying=True,
                                   vmax=ap_.get("v"), amax=ap_.get("a"), on_frame=_drop_hook)
                elif firm and tilt_ is not None:                                   # 11/11 A2: back out along the hand axis, turn to straight down, carry at Zt
                    qd = await self._tilt_out(tilt_, k, carrying=True, on_frame=_drop_hook)
                if firm and P.get("approach") and P["approach"].get("lift_m") and tilt_ is None and not (tug_merged_ and tugs == 1):      # 11/10 E: slow first lift before the fast carry (11/16 task-12: already done when the merged first test passed)
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                    await self.fly([[cur_p[0], cur_p[1], cur_p[2] + P["approach"]["lift_m"]]], qd, f"k{k+1}:lift_slow", [], carrying=True,
                                   vmax=P["approach"].get("v"), amax=P["approach"].get("a"), on_frame=_drop_hook)
                cloud_chain_ = None
                if firm and P.get("chain") and not reloc and P.get("cloud_grasp"):  # 11/16 task-11: the next part planned in a background thread during the carry,
                    self.q_held = tid                                               # collected before the chain decision (after the place)
                    cloud_chain_ = self._cloud_start(live, table_z, done_ids | {tid}, failed_keys); self.q_held = None
                    nq_ = None; touch_ = False; c["chain_next"] = dict(next_tid=None, touch=False, slip=tugs > 1, cloud="pending")
                elif firm and P.get("chain") and not reloc:                         # 11/10 D: plan the next part now (during the carry), from the view-A tracks
                    self.q_held = tid if P.get("queue") == "distance" else None    # 11/10 Q1: the held part is not an obstacle of the next plan
                    nq_, _ = self.choose(live, target, g_[:2], table_z, done_ids | {tid}, failed_keys)
                    self.q_held = None
                    touch_ = bool(nq_ is not None and finger_span_neighbors(self.planner, g_[:2], pl["yaw_deg"], self.gap_mm_for_deg(pl["open_deg"]) / 1000.0,
                                                                         [nq_["obj"]], margin=self.planner.CLEARANCE_M + P.get("chain_touch_m", 0.006)))   # finger range = fingers + the planner's clearance; + 6 mm
                    c["chain_next"] = dict(next_tid=None if nq_ is None else nq_["tid"], touch=touch_, slip=tugs > 1)
                else:
                    nq_ = None; touch_ = False
                if firm:
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                    hold_off = g_[2] - table_z
                    cc_ = c.get("cloud_carry") or {}                              # spec03-003b: the held part clears the wall top before any sideways motion
                    need_z_ = carry_need_z(cc_.get("rim") or getattr(self, "src_rim", None), cc_.get("hang_m"), hold_off)
                    Zt = max(float(Zt), need_z_ + CARRY_TOP_EXTRA_M)                # the carry itself is never lower than that (+ room for the corner)
                    r_up_ = lift_fillet(Zt, need_z_, P["fillet"])
                    c["carry_lift"] = dict(need_z=round(need_z_, 4), zt=round(float(Zt), 4), r_up=round(r_up_, 4), from_z=round(float(cur_p[2]), 4))
                    z_place = (table_z if reloc else P["floor_z"]) + hold_off + P["place_clear"]
                    low_ = bool(P.get("place_lowest") and not reloc and spot.get("via") == "lowest")     # 11/16 W11: part bottom = highest point under the outline + 10 mm
                    if low_:
                        z_place = pll_lib()["place_tcp_z"](pll_lib()["geom_of"](bmap), spot["lowest"]["support_m"], hold_off)
                        c["place_lowest"] = dict(grasp=spot["lowest"], z_grasp=round(z_place, 4), decisions=[], hold_off_mm=round(1000 * hold_off, 1))
                    if keep_ is not None:                                         # 11/11 C2: the lowest tilted fingertip >= the bin floor (raise the place if not)
                        up_ = max(0.0, (P["floor_z"] + self.planner.FINGER_DESCENT_M + keep_["tip_drop"]) - z_place)
                        z_place += up_; c["tilt_keep"]["place_raise_mm"] = round(1000 * up_, 1)
                    if P.get("place_z_from_map") and not reloc and not low_:      # 11/15 task-10 (off by default): the place height follows the bin's height map (W11 replaces it when on)
                        z_place, c["place_z_map"] = pbm_z_place(self, bmap, cell, place_yaw, outline, r_obj, gap_open, hold_off, z_place)
                    if P.get("place_jam_score") and not reloc:                    # 11/15 task-10 scoring only (truth, never read by a decision): bin parts before the place
                        c["_jam_before"] = pbm_bin_truth(bmin, bmax, gt_name)
                    pts = [[cur_p[0], cur_p[1], Zt], [cell[0], cell[1], Zt], [cell[0], cell[1], z_place]]
                    legs_p = approach_legs(cur_p, [cell[0], cell[1], z_place], Zt, z_place, qp, P["fillet"], P["fillet_down"], P.get("approach"), P.get("rotate_before_descent"),
                                           part="place")                     # W15: the place's own slow-leg speed (place_v / place_a)

                    def retarget_place(tp):
                        # In flight, while the hand is still high and far from the spot: the depth video now sees the basket. If the chosen spot is not free any more
                        # (something rolled there / was never seen), take the nearest free one -- the end point of the leg is blended over to it, no stop.
                        if low_:                                                  # 11/16 W11: decided again on the first fresh map of this carry (hand high), yaw kept
                            return pll_retarget(self, bmap, c, cell, place_yaw, outline, r_obj, tp, Zt, q["obj"]["class_name"])
                        if tp[2] < Zt - 0.03 or math.dist(tp[:2], cell) < 0.10 or bmap.fresh < 2:
                            return None
                        free, verified = bmap.evaluate(cell, r_obj, place_yaw, gap_open, self.planner, outline=outline)
                        c["place_verified"] = verified
                        if free:
                            return None
                        new = bmap.pick_spot(r_obj, place_yaw, gap_open, self.planner, base_xy, near=cell, outline=outline)
                        if new is None or math.dist(new["xy"], cell) < 0.01:
                            return None
                        c["place_changes"].append(dict(from_xy=[round(v, 4) for v in cell], to_xy=new["xy"], tcp_xy=[round(float(v), 3) for v in tp[:2]]))
                        cell[0], cell[1] = new["xy"]
                        return list(cell)
                    bmap.reset_carry()                                             # M3b: fresh = 0 and the carry coverage (seen_carry) start over together
                    live.carry_mask_fn = carry_mask_fn(self, live, outline, r_obj, (gap_c / 1000.0) if gap_c else self.planner.FINGER_GAP_OPEN_M) if P.get("carry_mask", True) else None   # M3b: the held part + fingers are never written into the map
                    if low_:                                                      # 11/16 W11: over the bin at Zt (decided on a fresh map) -> down; a stall = open there
                        ns_rec_ = None
                        if P.get("place_no_stop"):                                # 11/17 P3 ① (Lin "可以"): decided in flight -> no stop over the bin: carry and descent in one
                            pre_g_ = min(Zt, z_place + float((P.get("approach") or {}).get("pre_above_m", 0.04)))   # rounded path; z_place = the grasp-time decision (unseen = full,
                            ns_rec_ = c["place_lowest"]["no_stop"] = dict(pre_z=round(pre_g_, 4), aborted=None)        # so it is high), refined below from the map of that moment

                            def retarget_ns(tp):
                                r_ = retarget_place(tp)
                                if not c["place_lowest"].get("flight_done") and math.dist(tp[:2], cell) < 0.03 and not self.abort_leg:
                                    self.abort_leg = dict(kind="over_bin_wait")       # near the bin and still no fresh decision: stop this leg, wait over the bin (old way)
                                return r_
                            pts_ns_ = [[cur_p[0], cur_p[1], Zt], [cell[0], cell[1], Zt]] + ([[cell[0], cell[1], pre_g_]] if Zt - pre_g_ > 0.005 else [])
                            await self.fly(pts_ns_, qp, f"k{k+1}:carry_to_pre_place_ns", [r_up_] + ([P["fillet_down"]] if len(pts_ns_) == 3 else []), carrying=True,
                                           retarget=retarget_ns, on_frame=_drop_hook)
                            no_dec_ = not c["place_lowest"].get("flight_done") and not self.abort_leg      # the leg ended (low) without a fresh decision: same as the stop
                            if (self.abort_leg and self.abort_leg.get("kind") == "over_bin_wait") or no_dec_:
                                self.abort_leg = None; ns_rec_["aborted"] = "leg ended without a fresh decision" if no_dec_ else "no fresh decision near the bin"
                                cur2_, _ = self.oc["_pose"]("/World/IKTarget")
                                await self.fly([[cell[0], cell[1], Zt]], qp, f"k{k+1}:carry_to_over_bin", [], carrying=True, **degenerate_leg_kw(cur2_, [[cell[0], cell[1], Zt]]))
                                ns_rec_ = None                                    # from here the old way (wait over the bin, then down)
                        if ns_rec_ is None and not P.get("place_no_stop"):
                            await self.fly([[cur_p[0], cur_p[1], Zt], [cell[0], cell[1], Zt]], qp, f"k{k+1}:carry_to_over_bin", [r_up_], carrying=True, retarget=retarget_place, on_frame=_drop_hook)
                        c["place_lowest"].update(t_over_bin_sim=round(self.f / 60.0, 3)); t_over_wall_ = time.time()
                        if not self.abort_leg:
                            z_place = await pll_final(self, bmap, c, cell, place_yaw, qp, outline, r_obj, hold_off, Zt, k, q["obj"]["class_name"], run)
                        td_arm_ = [False]
                        hist_ = []; tgt_hist_ = []; part_h_ = float(q["obj"].get("height_mm") or 1000.0 * hold_off) / 1000.0
                        c["place_lowest"]["part_h_mm"] = round(1000 * part_h_, 1)

                        def _low_hook():
                            _drop_hook()
                            if self.abort_leg:
                                return
                            tp_, _ = self.tcp(); hist_.append((self.f / 60.0, float(tp_[0]), float(tp_[1]), float(tp_[2]))); del hist_[:-90]
                            tg_ = getattr(self, "cur_tgt", None)        # ISSUE-002c: IK target of this frame (fast_pick._set_target); armed on the last leg only
                            if td_arm_[0]:                              # M3c: target heights of the armed leg only (its last entry = this frame = hist_[-1]); no target -> a flat one: never "descending"
                                tgt_hist_.append(float(tp_[2]) if tg_ is None else float(tg_[2])); del tgt_hist_[:-90]
                            st_ = pll_lib()["descent_watch"](hist_, z_place, part_h_, tgt_z=None if tg_ is None else float(tg_[2]), armed=td_arm_[0], tgt_hist=tgt_hist_)   # M3c: follow-residual test (descent legs only)
                            if st_ is not None:
                                self.abort_leg = dict(st_)
                        ap_ = P.get("approach") or {}; pre_ = z_place + float(ap_.get("pre_above_m", 0.04))
                        if not self.abort_leg and Zt - pre_ > 0.005 and (ns_rec_ is None or c["place_lowest"].get("moved_at_zm")):   # (P3 ①: with no stop the hand is already at pre_z; the last leg goes from there. M3d: pll_final moved it at Zm_ -> go down to pre_ first)
                            await self.fly([[cell[0], cell[1], pre_]], qp, f"k{k+1}:carry_to_pre_place", [], carrying=True, on_frame=_low_hook)
                        if not self.abort_leg:
                            td_arm_[0] = True                                         # ISSUE-002c: touchdown watch on the last leg (speed unchanged)
                            await self.fly([[cell[0], cell[1], z_place]], qp, f"k{k+1}:carry_to_place", [], carrying=True, vmax=approach_va(ap_, "place")[0], amax=approach_va(ap_, "place")[1], on_frame=_low_hook)   # W15
                    elif len(legs_p) == 1:
                        await self.fly(pts, qp, f"k{k+1}:carry_to_place", [r_up_, P["fillet_down"]], carrying=True, retarget=None if reloc else retarget_place, on_frame=_drop_hook)
                    else:                                                     # 11/10 E: turn finished above the spot, then straight down slowly
                        lp0 = dict(legs_p[0], pts=[[cur_p[0], cur_p[1], Zt], [cell[0], cell[1], Zt], [cell[0], cell[1], legs_p[0]["pre_z"]]])
                        await self.fly(lp0["pts"], qp, f"k{k+1}:carry_to_pre_place", [r_up_, P["fillet_down"]], carrying=True, retarget=None if reloc else retarget_place, on_frame=_drop_hook)
                        if not self.abort_leg and P.get("place_z_from_map") and not reloc:     # 11/15 task-10: the latest map just before going down (only ever higher)
                            z2_, c["place_z_map_pre"] = pbm_z_place(self, bmap, cell, place_yaw, outline, r_obj, gap_open, hold_off, z_place); z_place = max(z_place, z2_)
                        if not self.abort_leg:
                            await self.fly([[cell[0], cell[1], z_place]], qp, f"k{k+1}:carry_to_place", [], carrying=True, vmax=legs_p[1]["vmax"], amax=legs_p[1]["amax"], on_frame=_drop_hook)
                    live.carry_mask_fn = None; bmap.carry_polys = None            # M3b: the carry is over (release / drop): the map takes everything the camera sees again
                    stall_ = None
                    if self.abort_leg and self.abort_leg.get("kind") in ("place_stall", "place_touchdown"):   # 11/16 W11 (Lin: put it down and go): blocked on the way down -> open right here (ISSUE-002c: + touchdown)
                        stall_ = c[self.abort_leg["kind"]] = dict(self.abort_leg); self.abort_leg = None; self.mark(f"k{k+1}:{stall_['kind']}", **stall_)
                    if self.abort_leg:                                            # 11/10 G2 U3: the part fell in the carry: no place, open, back to view A (failure path)
                        c["drop_in_carry"] = dict(self.abort_leg, leg=self.ev[-1]["name"] if self.ev else None); self.abort_leg = None
                        self.mark(f"k{k+1}:drop_in_carry", **c["drop_in_carry"])
                        await self.open_to(0.0, 3.0, 30)
                        c["cell"] = [round(v, 4) for v in cell]; c["finger_deg_at_place"] = None; c["holding_at_place"] = False
                        c["from_arrive_to_release_s"] = round((self.f - t_arr) / 60.0, 2); c["leave_trace_block_in_hand_mm"] = []
                    else:
                        c["cell"] = [round(v, 4) for v in cell]; c["basket_frames_seen"] = bmap.fresh
                        # ISSUE-002c touchdown: descent already stopped (leg aborted) -> lift ~1 cm from the touchdown TCP -> open (the release below)
                        if stall_ is not None and stall_.get("kind") == "place_touchdown":
                            for cmd_ in pll_lib()["release_after_touchdown"](stall_["tcp"]):
                                if cmd_[0] == "lift":
                                    await self.fly([cmd_[1]], qp, f"k{k+1}:touchdown_lift", [], carrying=True)
                        # ISSUE-002c touchdown end
                        c["finger_deg_at_place"] = round(self.finger_deg(), 2); self.mark(f"k{k+1}:at_place")
                        rel_deg = self.planner.open_deg_for_gap(gap_open) if gap_open < self.planner.FINGER_GAP_OPEN_M else 0.0
                        w_rel_ = (c.get("grip_width_mm") or {}).get("closed")
                        if P.get("place_release_early") and low_ and w_rel_:          # 11/17 P3 ③ (Lin "可以"): go once each pad is PLACE_RELEASE_CLEAR_MM off the part, not at full open
                            c["release"] = await pll_release_early(self, gt_name, rel_deg, float(w_rel_))
                        else:
                            c["release"] = await self.release(gt_name, open_deg=rel_deg)
                        if c.get("release_width") is not None:                        # 11/10: the command used the same value as the check
                            rw_ = c["release_width"]; rw_.update(cmd_mm=round(1000 * gap_open, 2), cmd_open_deg=round(rel_deg, 2),
                                                                 cmd_back_mm=round(self.gap_mm_for_deg(rel_deg), 1)); rw_["equal"] = rw_["cmd_mm"] == rw_["check_mm"]
                        c["release_gap_mm"] = round(1000 * gap_open, 1)
                        if low_:                                                  # 11/16 W11 (Lin GUI check): wall seconds from over the bin to the open hand
                            c["place_lowest"].update(over_bin_to_release_wall_s=round(time.time() - t_over_wall_, 2), over_bin_to_release_sim_s=round(self.f / 60.0 - c["place_lowest"]["t_over_bin_sim"], 2))
                            try:                                                  # INT §1: the wrist joint at the release and its margin to +-210 (record only)
                                art_ = builtins._arm310d_ik_follow_controller_registry["instance"]._art; i6_ = list(art_.dof_names).index("joint_6_t")
                                j6r_ = math.degrees(float(art_.get_dof_positions().numpy()[0][i6_]))
                                c["place_lowest"].update(j6_at_release=round(j6r_, 1), j6_margin_deg=round(210.0 - abs(j6r_), 1),
                                                         j6_place_pred=((c.get("wrist_guard") or {}).get("place") or {}).get("j6_place"))
                            except Exception as e_:
                                c["place_lowest"]["j6_at_release"] = "error: " + repr(e_)[:80]
                        if not reloc and outline is not None:
                            bmap.add_outline(cell, place_yaw, outline)                 # 11/09: remember the outline, not the top-face disc
                        elif not reloc:
                            bmap.stamps.append((cell[0], cell[1], r_obj + 0.005))
                        self.mark(f"k{k+1}:released", frames=c["release"]["frames"])
                        cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                        lift_tr = []
                        if P.get("slow_leave", True) and not P.get("place_leave_direct") and not low_:   # leave slowly first; trace where the block is relative to the hand (task-10 F2 / W11: skipped)
                            def _tr():
                                if self.f % 3 == 0:
                                    lift_tr.append(self.block_in_hand_mm(gt_name))
                            await self.fly([[cur_p[0], cur_p[1], cur_p[2] + 0.03]], qp, f"k{k+1}:leave_slow", [], on_frame=_tr, vmax=0.12, amax=P.get("leave_slow_a", 1.0))
                        c["leave_trace_block_in_hand_mm"] = lift_tr
                        t_leave_f_ = self.f                                       # M1a: sim frame when the hand stops leaving the part (post_release_in_bin_wait_s starts here)
                        if not reloc and (low_ or (P.get("place_verify_after_release") and P.get("place_leave_direct"))):   # task-10 F2 / W11: no rise of its own; the next leg rises anyway,
                            c["place_verify_after"] = dict(mode="deferred", t_release=round(self.f / 60.0, 2))                  # the map is looked at on its first fresh update (record only)
                            part_, _ = _pbm_polys(self, bmap, cell, place_yaw, outline, r_obj, 0.0)
                            pbm_lib()["arm_deferred_verify"](bmap, pbm_lib()["geom_of"](bmap), part_, c["place_verify_after"], on_verified=lambda c=c: c.__setitem__("place_verified", True),
                                                             gate=lambda pk=self, b_=bmap: pbm_hand_high(pk, b_))     # R08 E: judged only with the hand high over the bin
                            self._pbm_pending_rec = c["place_verify_after"]                                          # R08 E: a bin switch forwards frames to this map
                            bmap._pll_pending_polys = [[tuple(map(float, p_)) for p_ in poly_] for poly_ in part_]   # PLC-04a: full until the deferred check is done
                        elif P.get("place_verify_after_release") and not reloc:       # 11/15 task-10 (off by default): up over the bin, the map looks once more (record only)
                            c["place_verify_after"] = await pbm_verify_after(self, bmap, cell, place_yaw, outline, r_obj, qp, Zt, k)
                            if c["place_verify_after"].get("verified") is True:
                                c["place_verified"] = True
                        if P.get("place_jam_score") and not reloc and c.get("_jam_before") is not None:
                            c["jam"] = pbm_lib()["jam_events"](c.pop("_jam_before"), pbm_bin_truth(bmin, bmax, gt_name), skip=(gt_name,))
                        c["from_arrive_to_release_s"] = round((self.f - t_arr) / 60.0, 2)
                        c["holding_at_place"] = bool(self.hold_cmd - c["finger_deg_at_place"] >= P["min_lag_deg"])
                else:                                                         # do not carry a bad grasp: open, go up, look again
                    await self.open_to(0.0, 3.0, 30)
                    if tilt_ is not None and not c.get("stuck"):                  # X (Lin 11/17): slow out along the hand axis only to the pre point,
                                                                                  # (R12 T3: stuck = the hand never got to the pre point -> straight to abort_up)
                        tp_, tq_ = self.tcp(); tg_p_, tg_q_ = self.oc["_pose"]("/World/IKTarget")   # ISSUE-016: a blocked to_grasp target leaves
                        p0_, q0_, _ = abort_up_start(tp_, tq_, tg_p_, tg_q_, True)                   # the target ~45 mm off the hand -> extract
                        self._set_target(p0_, q0_)                                                  # stalls 15 s; start from the hand (as stuck)
                        qd = await self._tilt_exit(tilt_, k)                      # then abort_up fast (still tilted); rescan_view turns it back
                        c["exit"] = dict(slow_to=[round(float(v), 4) for v in tilt_["pre"]], kept_tilt_deg=(tilt_.get("rec") or {}).get("tilt_deg"))
                    if c.get("stuck"):                                            # ISSUE-002 MOT-06: the old target is 35+ mm / 20+ deg away from the
                        tp_, tq_ = self.tcp(); tg_p_, tg_q_ = self.oc["_pose"]("/World/IKTarget")   # stuck hand -> scale 0 for 15 s; start from the hand
                        p0_, q0_, q1_ = abort_up_start(tp_, tq_, tg_p_, tg_q_, True)
                        self._set_target(p0_, q0_); qd = q1_
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                    await self.fly([[cur_p[0], cur_p[1], Zt]], qd, f"k{k+1}:abort_up", [],      # 11/11 fix A (supervisor): a 2-point empty-hand leg through
                                   **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt]]))   # corner_profile has speed 0 (T ~ 3.5e5 s); with vmax it is a trapezoid
                    self.mark(f"k{k+1}:abort", pred=pred_c, contact=con_c, tugs=tugs)
                    c["finger_deg_at_place"] = None; c["from_arrive_to_release_s"] = round((self.f - t_arr) / 60.0, 2); c["holding_at_place"] = False
                ok_pick = c["holding_at_place"]
                c["ok"] = ok_pick
                tries[tid] = tries.get(tid, 0) + 1
                if reloc:
                    done_relocs[tid] = done_relocs.get(tid, 0) + 1
                elif ok_pick:
                    done_ids.add(tid)
                for t_ in live.tracker.tr:
                    if t_["id"] == tid and ok_pick and not reloc:
                        t_["picked"] = True
                if not ok_pick or reloc:                                           # failed grasp: forget the track, look again
                    fk = (round(g_[0] / 0.02), round(g_[1] / 0.02))
                    if not reloc and hasattr(failed_keys, "record"):              # 11/10: sort's PartFails, keyed by the object centre (as choose reads it)
                        failed_keys.record(q["obj"]["center_xyz_m"][:2], cls=c["cls"], yaw=float(pl["yaw_deg"]), grasp_xy=[float(g_[0]), float(g_[1])],
                                           why="stuck" if c.get("stuck") else "height not reached" if c.get("height_miss") else ("width check" if c.get("width_mismatch") and not firm and c["grip"]["holding"] else "not holding"),
                                           closed_mm=(c.get("grip_width_mm") or {}).get("closed"), retry_change=c.get("retry_change"),
                                           method=q.get("method"))                          # ISSUE-003c: fail_ledger entry
                    elif not reloc:
                        failed_keys[fk] = failed_keys.get(fk, 0) + 1
                    if not reloc and P.get("cloud_grasp") and q.get("cloud") and hasattr(failed_keys, "near"):    # S3-B2: what the next attempt (after the relook) may use
                        recs_ = failed_keys.near(q["obj"]["center_xyz_m"][:2])
                        if retry_runs(sum(int(r_.get("count", 1)) for r_ in recs_)):                  # failures 1, 2, 4, 5 only; the 3rd goes to the queue tail, the 6th is the residue (normal round / PartFails)
                            self._retry_stash = retry_stash_of(q, recs_)
                    t_ = next((t for t in live.tracker.tr if t["id"] == tid), None)
                    if t_ is not None:
                        live.tracker.tr.remove(t_)
                await self.frames(6)
                live.paused = False
                if c.get("tcp_at_close") is not None and not c.get("stuck"):                  # M2a-fresh: this cycle went down to the grasp height (closed, or not closed): the pile near it is no longer as every older frame saw it
                    disturb_add(live.__dict__.setdefault("disturb_log", []), live.sim_f / 60.0, c["tcp_at_close"][:2], "carry_drop" if c.get("drop_in_carry") else ("grasp" if c.get("ok") else "grasp_fail"))
                if P.get("chain") and not reloc:                               # 11/10 D
                    if cloud_chain_ is not None:                                  # 11/16 task-11: the carry-time cloud plan, collected now (frames keep running)
                        if t_leave_f_ is not None and not cloud_job_done(cloud_chain_) and hand_in_bin(self.tcp()[0], bmin, bmax):
                            wait_s_ = round((self.f - t_leave_f_) / 60.0, 2)      # M1a: the plan is not ready and the hand stands in the bin: rise to Zt over the bin first, then wait
                            cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                            await self.fly([[cur_p[0], cur_p[1], Zt]], qp, f"k{k+1}:post_release_up", [], **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt]]))
                            c["post_release_in_bin_wait_s"] = wait_s_; c["post_release_lift_s"] = round((self.f - t_leave_f_) / 60.0 - wait_s_, 2)
                        nq_ = await self._cloud_finish(cloud_chain_)
                        if t_leave_f_ is not None and "post_release_in_bin_wait_s" not in c:
                            c["post_release_in_bin_wait_s"] = round((self.f - t_leave_f_) / 60.0, 2) if hand_in_bin(self.tcp()[0], bmin, bmax) else 0.0   # M1a: plan ready at once -> the old path (no detour); record only
                        c["chain_next"] = dict(next_tid=None if nq_ is None else nq_["tid"], touch=False, slip=tugs > 1, cloud="done")
                    if P.get("queue") == "distance":                           # 11/10 Q1b (Lin 23:2x "piles; not so conservative"): in the queue the finger
                        c["next_touch"] = bool(touch_); touch_ = False        # range is recorded only, never a reason to go back to view A
                    slip_ = tugs > 1 and not (P.get("chain_slip_no_return") and ok_pick)   # 11/16 task-12 (off by default): slipped in the tug test but held to the place -> no forced view-A return (Lin: 鄰居本來就會被動到)
                    go_, why_ = chain_after_place(ok_pick, slip_, touch_, nq_ is not None)
                    c["chain"] = dict(go_straight=go_, back_to_view_a=why_)
                    if tugs > 1 and not slip_:
                        c["chain"]["slip_ignored"] = True
                    if go_:
                        pre_q = nq_
                    elif ok_pick and why_:                                    # good pick, but the next part may have been touched / the grasp slipped: look again
                        cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                        await self.fly([[cur_p[0], cur_p[1], Zt], va["position_m"]], va["quaternion_wxyz"], f"k{k+1}:view_check", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"])],
                                       on_frame=_open_view_hook(), **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt], va["position_m"]]))   # 11/11 fix A+: from Zt it is 2 points
                        await self.arrive(va["position_m"], 0.004, 90, va["quaternion_wxyz"])
                        if shared:
                            c["chain"]["look"] = await self.confirm_view(live, rescan_target=target)
                        else:
                            await self.scan(live, target, 0.6, 2.5)
                if not ok_pick and not reloc:                                 # S3-B1: a failed grasp is looked at again in place (up over the failure place), not from view A; no IK solution -> falls through to rescan_view below
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                    look_xy_ = [float(g_[0]), float(g_[1])] if firm else [float(cur_p[0]), float(cur_p[1])]     # carry failure: the hand is over a bin -> the grasp xy; else the hand is above the failure place after abort_up
                    if await self._relook_in_place(live, target, k, c, va, table_z, Zt, look_xy_, "carry_fail" if firm else "grasp_fail"):
                        cycles.append(c); k += 1
                        continue
                if not ok_pick or reloc:                                  # back to view A to find the object again (a moved neighbour: see where it is now)
                    cur_p, _ = self.oc["_pose"]("/World/IKTarget")
                    await self.fly([[cur_p[0], cur_p[1], Zt], va["position_m"]], va["quaternion_wxyz"], f"k{k+1}:rescan_view", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"])],
                                   **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt], va["position_m"]]))   # 11/11 fix A+: after abort_up it starts at Zt -> 2 points
                    if shared:                                                # S2c-1: same as view_check: arrive at view A, then confirm_view drops moved / missing (ghost) tracks
                        await self.arrive(va["position_m"], 0.004, 90, va["quaternion_wxyz"])
                        c["rescan_look"] = await self.confirm_view(live, rescan_target=target)
                    else:
                        await self.scan(live, target, 1.2 if reloc else 0.8, 2.5)
                cycles.append(c); k += 1
            live.hud = "done"
            ob_ = [(c_["k"], (c_.get("return_turn") or {}).get("over_basket", {}).get("camera")) for c_ in cycles]
            ob_ = [(k_, v_) for k_, v_ in ob_ if v_ is not None]
            if ob_:                                                             # W9c console line (record only)
                result["over_basket_camera_max"] = max(v_ for _, v_ in ob_)
                print(f"[run_live] chained returns {len(ob_)}: camera from view A when over the basket, max {result['over_basket_camera_max']} deg "
                      f"(k{max(ob_, key=lambda kv: kv[1])[0]}); > 10 deg: {sum(v_ > 10.0 for _, v_ in ob_)}")
            pw_ = [(c_["k"], c_["post_release_in_bin_wait_s"]) for c_ in cycles if c_.get("post_release_in_bin_wait_s") is not None]
            if pw_:                                                             # M1a: the hand standing still in the bin after the release (record only; the target is 0 above 1.0 s)
                result["post_release_in_bin_wait_max_s"] = max(v_ for _, v_ in pw_)
                print(f"[run_live] post-release in-bin wait: {len(pw_)} parts, max {result['post_release_in_bin_wait_max_s']} s (k{max(pw_, key=lambda kv: kv[1])[0]}); "
                      f"> 1.0 s: {sum(v_ > 1.0 for _, v_ in pw_)}; lifted first: {sum(1 for c_ in cycles if 'post_release_lift_s' in c_)}")
            keep_mask_off(self)                                                 # 11/11 C2
            Zt = P["transit_z"]                                                 # 11/11 A2: home at the normal transit height
            cur_p, _ = self.oc["_pose"]("/World/IKTarget")
            if shared and math.dist(cur_p, home_p) < 0.01:             # 11/10 speed A/B: already at view A (nothing picked) -> no dip to transit height and back
                result["to_home_skipped"] = True
            else:
                await self.fly([[cur_p[0], cur_p[1], Zt], [home_p[0], home_p[1], Zt], home_p], home_q, "to_home", [empty_fillet(Zt, getattr(self, "src_rim", None), P["fillet"]), P["fillet"]], on_frame=_open_view_hook())
            await self.arrive(home_p, 0.004, 60); self.mark("home")
            _rt("home")
            truth1 = self.truth()
            _rt("truth1")
            json.dump(self.watch_log, open(os.path.join(run, "truth_watch.json"), "w"))
            _rt("truth_watch_json")
            if P.get("save_tcp_log"):                                          # 11/10 E: (sim t, TCP xyz, target xyz, finger deg, target / TCP turn to go deg)
                json.dump([[round(float(v), 5) for v in r] for r in self.tcp_log], open(os.path.join(run, "tcp_log.json"), "w"))
            _rt("tcp_log_json")
            fc_ = [c_ for c_ in cycles if c_.get("fresh_check") is not None]
            result["fresh"] = dict(near_m=FRESH_NEAR_M, topz_drift_max_m=TOPZ_DRIFT_MAX_M, n_stale_leg_starts=sum(1 for c_ in fc_ if c_["fresh_check"]["stale"]),
                                   n_stale_descents=sum(1 for c_ in fc_ if c_["fresh_check"]["stale"] and (c_.get("pre_confirm") or {}).get("ok")),
                                   n_fresh_looks=sum(len(c_.get("fresh_looks") or []) for c_ in cycles), n_drift_looks=sum(1 for c_ in cycles if ((c_.get("pre_confirm") or {}).get("top_z_drift") or {}).get("exceeds") and not (c_.get("pre_confirm") or {}).get("ok")),
                                   n_checked=len(fc_))
            result.update(cycles=cycles, truth_before=truth0, truth_after=truth1, events=self.ev,
                          in_basket_after={n: bool(bmin[0] < p[0] < bmax[0] and bmin[1] < p[1] < bmax[1] and p[2] < bmax[2] + 0.02) for n, p in truth1.items()},
                          total_sim_s=round(self.f / 60.0, 2), wall_s=round(time.time() - self.t0, 1),
                          live=dict(app_frames=live.sim_f, cam_frames=live.n_frames, processed=live.n_proc,
                                    latency_ms_mean=round(float(np.mean(live.lat_ms[i_proc0:])), 0) if live.lat_ms[i_proc0:] else None, errors=live.errors[:5]))
            sm1_ = dict(getattr(live, "self_mask", None) or {})               # S2a: self_depth_mask = frames in THIS run where the depth self-exclusion dropped >= 1 valid point (record only)
            result["self_depth_mask"] = {k_: sm1_[k_] - sm0.get(k_, 0) for k_ in sm1_}
            if hasattr(self, "own_bin_box"):                                   # 11/10 Q3-6 (report only): each part against its own class's bin
                try:
                    result["in_own_bin_after"] = own_bin_after(truth1, self.own_bin_box)
                except Exception as e_:
                    result["in_own_bin_after"] = dict(error=repr(e_))
            _rt("result_update")
            # truth-vs-track report (stage truth only for the report)
            rows = []
            truth_end_ = truth1 if isinstance(truth1, dict) else {}
            for t in live.tracker.tr:
                nm = (getattr(self, "tid_truth", {}) or {}).get(t["id"])               # runB1:name-sync: a picked track keeps the name paired at its own grasp start
                if nm is None:                                                          # unpicked: the part still in the source basket now (end-of-round truth), else the round start
                    nm = nearest_in_source(truth_end_, t["center"], getattr(self, "src_inner", None), margin=0.02) or min(truth0, key=lambda n: math.dist(truth0[n][:2], t["center"][:2]))
                if nm not in truth0:
                    nm = min(truth0, key=lambda n: math.dist(truth0[n][:2], t["center"][:2]))
                rows.append(dict(track=t["id"], cls=t["class_name"], conf=round(t["conf"], 2), n=t["n"], truth=nm,
                                 err_xy_mm=round(1000 * math.dist(truth0[nm][:2], t["center"][:2]), 1), picked=t["picked"]))
            result["tracks_vs_truth"] = rows
            _rt("tracks_vs_truth")
            json.dump(live.obs_log[i_obs0:], open(os.path.join(run, "obs_log.json"), "w"))
            _rt("obs_log_json")
            if shared:
                result["proc_log"] = live.proc_log[i_proc0:]                  # 11/10: per processed frame (sim t, worker ms, still view frame, n obs)
                result["sync_windows"] = [list(w_) for w_ in (getattr(live, "sync_log", None) or [])]     # P-det (record only): still-scan windows [t_on, t_off] in sim seconds (whole sort; proc_log rows inside them are the 0.3 s-paced frames)
            result["done"] = True
        except Exception:
            result["error"] = traceback.format_exc(); result["done"] = True; result["events"] = self.ev; result["cycles"] = cycles      # 11/09: keep what was done before the error
        finally:
            g["MAX_JOINT_DELTA_PER_STEP"] = old_cap
            try:
                if live is not None and not shared:
                    await live.stop()
            except Exception:
                pass
            _rt("live_stop")
            if result.get("error") or not result.get("done"):                 # 11/11 R1+R3: error (or cancelled) path only; the normal path never enters here
                exc_after_error(self, live, shared, paused0, result, run, i_obs0)
            if P.get("pick_wall_check") or P.get("tilt_grasp"):                    # 11/11 R5 A1: every selection (record)
                result["pick_select"] = list(getattr(self, "pick_log", {}).values())
            if P.get("cloud_grasp"):                                               # 11/16 task-11 (record): every point-cloud planning round
                result["cloud_grasp"] = list(getattr(self, "cloud_log", []))
                result["nothing_relook"] = list(getattr(self, "nothing_relook_log", []))                     # M2b record: in-place relook rounds taken while nothing was graspable
                result["corner_push"] = list(getattr(self, "corner_push_log", []))                           # M2b-r3 record: every corner-part push check / push (trigger numbers, path, tube centre before / after, result)
            if getattr(self, "viewa_pts", None):                                   # 11/11 round 2 (record, for replays): every evaluated track's own view-A points
                try:
                    vp_ = self.viewa_pts
                    np.savez_compressed(os.path.join(run, "viewa_tracks.npz"), **{f"t{t_}": v_["pts"] for t_, v_ in vp_.items()})
                    json.dump({str(t_): v_["obs"] for t_, v_ in vp_.items()}, open(os.path.join(run, "viewa_tracks.json"), "w"), default=str)
                    result["viewa_tracks"] = sorted(vp_)
                except Exception as e_:
                    result["viewa_tracks"] = repr(e_)[:120]
            if getattr(self, "viewa_looks", None):                                 # engineer round 2 (record, for replay_gate.py): every look, every track
                try:
                    vl_ = self.viewa_looks
                    np.savez_compressed(os.path.join(run, "viewa_looks.npz"), **{f"l{l_}_t{t_}": p_ for l_, v_ in vl_.items() for t_, p_ in v_["pts"].items()})
                    json.dump({str(l_): {k_: v_ for k_, v_ in d_.items() if k_ != "pts"} for l_, d_ in vl_.items()}, open(os.path.join(run, "viewa_looks.json"), "w"),
                              default=lambda v_: v_.tolist() if hasattr(v_, "tolist") else str(v_))      # numpy -> lists / numbers (a replay reads them back)
                    result["viewa_looks"] = {str(l_): sorted(d_["pts"]) for l_, d_ in vl_.items()}
                except Exception as e_:
                    result["viewa_looks"] = repr(e_)[:120]
            if P.get("reach_table"):                                           # 11/11 R5 step 2: the parts the reach table kept out (record)
                result["reach"] = dict(unreachable=list(getattr(self, "reach_log", {}).values()))
            json.dump(result, open(os.path.join(run, "result.json"), "w"), indent=1, default=str)
            _rt("result_json")
            if rec and live is not None and live.rec_n:
                try:
                    subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", os.path.join(run, "frames", "f%05d.jpg"),
                                      "-c:v", "libx264", "-pix_fmt", "yuv420p", os.path.join(run, "wrist.mp4")])
                except Exception:
                    pass
            builtins._lab_live_last = run
            _rt("ffmpeg_popen")
            try:
                _write_html(run, result)
            except Exception:
                pass
            _rt("html")
        return result


_REACH = {}
_PBM = {}


def pbm_lib():
    """11/15 task-10: lab/place_by_map.py (pure) loaded once, found from THIS file's folder (_LP_DIR, as reach_lib)."""
    if not _PBM:
        p_ = os.path.join(os.path.dirname(os.path.dirname(_LP_DIR)), "lab", "place_by_map.py"); ns_ = {"__name__": "place_by_map", "__file__": p_}
        exec(compile(open(p_, encoding="utf-8").read(), p_, "exec"), ns_); _PBM.update(ns_)
    return _PBM


_CP = {}


def cp_lib():
    """M2b-r3: lab/corner_push.py (pure: corner-part push trigger / path / limits) loaded once, found from THIS file's folder (as cgl_lib)."""
    if not _CP:
        p_ = os.path.join(os.path.dirname(os.path.dirname(_LP_DIR)), "lab", "corner_push.py"); ns_ = {"__name__": "corner_push", "__file__": p_}
        exec(compile(open(p_, encoding="utf-8").read(), p_, "exec"), ns_); _CP.update(ns_)
    return _CP


_CGL = {}


def cgl_lib():
    """11/16 task-11: lab/cloud_grasp.py (point-cloud pose + grasp catalog, background PlanWorker) loaded once, found from THIS file's folder
    (_LP_DIR, as pbm_lib)."""
    if not _CGL:
        p_ = os.path.join(os.path.dirname(os.path.dirname(_LP_DIR)), "lab", "cloud_grasp.py"); ns_ = {"__name__": "cloud_grasp", "__file__": p_}
        exec(compile(open(p_, encoding="utf-8").read(), p_, "exec"), ns_); _CGL.update(ns_)
    return _CGL


def cloud_joint_margins():
    """11/16 task-11 更正 2 (record): the six arm joints' distance to their USD limits (deg) right now; the smallest and which joint"""
    try:
        art = builtins._arm310d_ik_follow_controller_registry["instance"]._art; nd = len(art.dof_names)
        pos = art.get_dof_positions(); pos = pos.numpy() if hasattr(pos, "numpy") else pos
        lo, hi = art.get_dof_limits(); lo = lo.numpy() if hasattr(lo, "numpy") else lo; hi = hi.numpy() if hasattr(hi, "numpy") else hi
        pos = list(np.asarray(pos).reshape(-1, nd)[0])[:6]; lo = list(np.asarray(lo).reshape(-1, nd)[0])[:6]; hi = list(np.asarray(hi).reshape(-1, nd)[0])[:6]
        m = [math.degrees(min(float(p) - float(a), float(b) - float(p))) for p, a, b in zip(pos, lo, hi)]; j = int(np.argmin(m))
        return dict(joint_margin_min_deg=round(m[j], 1), joint_margin_joint=str(list(art.dof_names)[j]), joint_margins_deg=[round(v, 1) for v in m])
    except Exception as e_:
        return dict(joint_margin_error=repr(e_)[:120])


CARRY_LIFT_CLEAR_M = 0.050                                             # spec03-003b: held part bottom over the wall top before the carry turns sideways
CARRY_TOP_EXTRA_M = 0.010                                              # spec03-003b: the carry height is at least need_z + this


def carry_need_z(rim, hang_m, hold_off, clear=CARRY_LIFT_CLEAR_M):
    """spec03-003b (pure): TCP height at which the held part's lowest point is `clear` over the source wall top. hang = the cloud plan's hang
    (TCP - the part's lowest view-A point) or, without a cloud plan, the grasp height over the floor (hold_off, an upper bound)."""
    rim = 0.7398 if rim is None else float(rim)
    hang = float(hold_off) if hang_m is None else max(float(hang_m), 0.0)
    return rim + hang + float(clear)


def lift_fillet(Zt, need_z, fillet):
    """spec03-003b (pure): the corner radius at the top of the vertical lift. fly() starts the sideways motion `radius` below the corner,
    so radius <= Zt - need_z keeps the held part over the wall top for the whole sideways motion (0 = a sharp corner)."""
    return float(max(0.0, min(float(fillet), float(Zt) - float(need_z))))


WALL_INNER = ((0.1709, -0.2389), (0.8089, 0.3691))                    # spec03-003b: true inner walls (lab/arm_fk.INNER; the stage box minus pick_wall_m is 7.6 mm narrower in x)
WALL_PEEL_TRIGGER_M = 0.015                                            # spec03-003b: own view-A points this close to a wall -> peel first
WALL_PEEL_M = 0.012                                                    # ... move this far away from the wall(s)
WALL_PEEL_UP_M = 0.012                                                 # ... while rising this much (diagonal: run 130957 -- a flat slide at the grasp
#                                                                        height dragged leaning parts along the wall, k15/k25/k31/k41)
WALL_PEEL_V, WALL_PEEL_A = 0.03, 0.3                                   # slow (m/s, m/s^2)


def wall_peel_vec(pts, inner, rim=None, trigger=WALL_PEEL_TRIGGER_M, dist=WALL_PEEL_M):
    """spec03-003b (pure): the horizontal part (dx, dy) m of the peel move (inward + WALL_PEEL_UP_M up) that takes a just-grasped part away from the source walls its own view-A points (below
    the wall top) come within `trigger` of; None = no wall near. Sum of the inward normals of the near walls, scaled to `dist` (a corner -> diagonal).
    Baseline / run 20261207-124828: held parts touched xp / xn / yn walls during lift_slow_tug (k13, k16)."""
    if pts is None or not len(pts) or inner is None:
        return None
    P_ = np.asarray(pts, float); P_ = P_[np.isfinite(P_).all(1)]
    rim = 0.7398 if rim is None else float(rim)
    P_ = P_[P_[:, 2] <= rim]
    if not len(P_):
        return None
    (x0, y0), (x1, y1) = inner; v = [0.0, 0.0]
    if P_[:, 0].min() - x0 < trigger: v[0] += 1.0
    if x1 - P_[:, 0].max() < trigger: v[0] -= 1.0
    if P_[:, 1].min() - y0 < trigger: v[1] += 1.0
    if y1 - P_[:, 1].max() < trigger: v[1] -= 1.0
    n = math.hypot(*v)
    return None if n < 1e-9 else [dist * v[0] / n, dist * v[1] / n]


EMPTY_HAND_CLEAR_M = 0.035                                             # spec03-003b: empty hand -- fingertips (12 mm past the TCP) 20+ mm over the wall top


def empty_fillet(Zt, rim, fillet, clear=EMPTY_HAND_CLEAR_M):
    """spec03-003b (pure): the first-corner radius of an empty-hand leg that rises out of the source basket / a bin (approach from a bin, back to
    view A, abort / rescan): sideways motion only once the TCP is `clear` over the source wall top (baseline-style finger hit on the yn wall end
    on the way back from the red bin, run 20261207-124828 k14)."""
    return lift_fillet(Zt, (0.7398 if rim is None else float(rim)) + float(clear), fillet)


CLOUD_CARRY_MARGIN_M = 0.030                                           # 11/16 task-11 (supervisor 00:55; task-08 GUI rule): carry = wall top + hang + 30 mm


def cloud_carry(pts, tcp_z, table_z, rim, transit_z, margin=CLOUD_CARRY_MARGIN_M, hang_override=None):
    """11/16 task-11 (pure): the carry height for a cloud plan = max(transit_z, rim + hang + margin); hang = TCP z - the part's own lowest
    view-A point (that point never below the floor). Never a reason to skip a part: the clearance over the wall is recorded.
    hang_override: the reverse check only (a hang estimated as 0)."""
    P_ = np.asarray(pts, float) if pts is not None and len(pts) else None
    low = max(float(table_z), float(np.min(P_[:, 2]))) if P_ is not None else float(table_z)
    hang = max(0.0, float(tcp_z) - low) if hang_override is None else float(hang_override)
    cz = max(float(transit_z), float(rim) + hang + margin)
    return dict(carry_z=round(cz, 4), hang_m=round(hang, 4), lowest_z=round(low, 4), rim=round(float(rim), 4), clear_mm=round(1000 * (cz - hang - float(rim)), 1))


def cloud_plan_to_pl(r, pm_, o, objs, table_z, rt_, rim=None, transit_z=None):
    """11/16 task-11 (pure): a lab/cloud_grasp plan -> the pl dict run_live drives (as _pick_select returns): grasp TCP, closing yaw, the
    opening, the pre-grasp above the highest view-A part. A tilted plan goes through pl["tilt"] (tilt_motion_plan / keep_plan) with
    lean_xy = the planned hand-top lean (-a horizontal), so the baseline motion tilts the way the plan does (fold_yaw's 180-deg twin keeps it);
    z_transfer from the offline reach table at that cell (recorded; None = the normal transit height)."""
    g = [float(v) for v in r["tcp"]]; yaw = float(r["yaw_deg"]); ts = float(r["tilt_deg"]); gap = float(r["open_m"])
    top = max([x.get("top_z_m") or (table_z + (x.get("height_mm") or 60) / 1000) for x in objs] + [g[2]])
    w_mm = None if r.get("width_m") is None else round(1000 * float(r["width_m"]), 1)
    pl = dict(ok=True, yaw_deg=round(yaw, 2), tcp_grasp=g, tcp_pre=[g[0], g[1], max(g[2] + 0.10, top + pm_.PRE_GRASP_ABOVE_M)],
              open_deg=round(pm_.open_deg_for_gap(gap), 1), open_gap_mm=round(1000 * gap, 1),
              tried=[dict(yaw_deg=round(yaw, 1), width_mm=w_mm, open_gap_mm=round(1000 * gap, 1), blocked_by=[])],
              cloud=dict(mode=r.get("mode"), kw=r.get("kw"), tilt_deg=ts, a=r.get("a"), c=r.get("c"), nb_hits=r.get("nb_hits"), own_hits=r.get("own_hits"), width_unmeasured=r.get("width_unmeasured"),
                         tilt_signed=r.get("tilt_signed"), direction=r.get("direction"), tilt_table=r.get("tilt_table"), tilt_table_ok=r.get("tilt_table_ok"), too_wide=r.get("too_wide"),
                         width_finger_m=r.get("width_finger_m"), width_finger=r.get("width_finger"),
                         tilt_est=r.get("tilt_est"), plate_on_top=r.get("plate_on_top"), frame=r.get("frame"), flags=r.get("flags"), meas=r.get("meas"), ms=r.get("ms")))
    if rim is not None and transit_z is not None:                          # the carry over the crate wall (recorded; run_live raises Zt to it)
        pl["cloud"]["carry"] = cloud_carry((o.get("_diag_arrays") or {}).get("pts"), g[2], table_z, rim, transit_z)
    if abs(ts) >= 0.5:
        zt = None; reach = None
        try:
            lk = rt_["tilt_lookup"](g[:2], yaw, o["class_name"], rt_["table"]); reach = dict(ok=lk.get("ok"), why=lk.get("why"), tilt=lk.get("tilt"))
            zt = lk.get("z_transfer") if lk.get("ok") else None
        except Exception as e_:
            reach = dict(error=repr(e_)[:120])
        if reach is not None:
            reach["z_transfer_table"] = zt                                  # task-14 (supervisor 16:06): recorded only, never lowers the carry
        a = r["a"]; pl["tilt"] = dict(tilt=int(round(abs(ts))), z_transfer=None, transit_080=True, yaw_eff=yaw, lean_xy=[-float(a[0]), -float(a[1])])
        pl["cloud"]["reach_table"] = reach
    return pl


def cloud_transit_z(zt_motion, carry):
    """task-14 (pure; supervisor 16:06): the carry height of a cloud plan = max(whatever the motion set, wall top + hang + 30 mm) --
    no z_transfer or later setting may push it below the carry (the -7.5 mm wall clearance of the T45 runs)."""
    if carry and carry.get("carry_z") is not None:
        return max(float(zt_motion), float(carry["carry_z"]))
    return float(zt_motion)


def _pbm_polys(pk, bmap, xy, yaw, outline, r_obj, gap_open):
    part = [bmap.outline_poly(xy, yaw, outline)] if outline is not None else [[(xy[0] + sx * r_obj, xy[1] + sy * r_obj) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]]
    fing = [[(float(c_[0]), float(c_[1])) for c_ in b] for b in pk.planner.finger_boxes(np.asarray(xy, float), yaw, 0.004, gap_open)]
    return part, fing


def pbm_z_place(pk, bmap, xy, yaw, outline, r_obj, gap_open, hold_off, z_old):
    L_ = pbm_lib(); part, fing = _pbm_polys(pk, bmap, xy, yaw, outline, r_obj, gap_open)
    with bmap.lock:
        top = bmap.top.copy()
    top, n_st = L_["mark_stale"](top, L_["geom_of"](bmap), getattr(bmap, "outlines", None))     # a just-placed part the map has not seen yet: unknown, not floor
    z, rec = L_["z_place_map"](top, L_["geom_of"](bmap), part, fing, hold_off, P["place_clear"], pk.planner.FINGER_DESCENT_M, z_old)
    rec["fresh"] = int(bmap.fresh); rec["stale_cells"] = n_st; return z, rec


def pbm_bin_truth(bmin, bmax, held):
    """scoring only (the sort's part_pose, PhysX truth): every part whose centre is inside this bin's box, except the held one"""
    out = {}
    try:
        names = globals()["part_names"](); pose = globals()["part_pose"]
    except Exception:
        return None
    for n_ in names:
        if n_ == held:
            continue
        try:
            p_ = [float(v) for v in pose(n_)]
        except Exception:
            continue
        if bmin[0] <= p_[0] <= bmax[0] and bmin[1] <= p_[1] <= bmax[1] and p_[2] <= bmax[2] + 0.05:
            out[n_] = p_
    return out


async def pbm_verify_after(pk, bmap, xy, yaw, outline, r_obj, q, Zt, k):
    """after the release: straight up to Zt over the spot (the map updates only with the hand high), wait at most 12 frames for a fresh map, then look"""
    L_ = pbm_lib(); bmap.reset_carry(); t0 = pk.f
    cur_p, _ = pk.oc["_pose"]("/World/IKTarget")
    await pk.fly([[cur_p[0], cur_p[1], Zt]], q, f"k{k+1}:verify_up", [], **degenerate_leg_kw(cur_p, [[cur_p[0], cur_p[1], Zt]]))
    n_ = 0
    while bmap.fresh < 1 and n_ < 12:
        await pk.frames(1); n_ += 1
    part, _ = _pbm_polys(pk, bmap, xy, yaw, outline, r_obj, 0.0)
    with bmap.lock:
        top = bmap.top.copy()
    v_, s_ = L_["verify_placed"](top, L_["geom_of"](bmap), part)
    return dict(verified=v_, fresh=int(bmap.fresh), waited_frames=n_, seen=s_["seen"], support_mm=round(1000 * s_["h"], 1), sim_s=round((pk.f - t0) / 60.0, 2))


PLACE_RELEASE_CLEAR_MM = 2.0   # 11/17 P3 ③: each pad this far off the part (closed width measured at the grasp) before the hand leaves. The release opening itself is
                               # measured width + place_release_margin_m 5 mm = 2.5 mm a side (021409: max 2.43-2.57 mm a side in the release traces); 0.5 mm kept for the reading


def release_clear_ok(gap_mm, part_w_mm, clear_mm=PLACE_RELEASE_CLEAR_MM):
    """P3 ③ (pure): the pad gap is wide enough to leave = each pad >= clear_mm off the part. Returns (ok, clearance each side mm)."""
    each = (float(gap_mm) - float(part_w_mm)) / 2.0
    return each >= clear_mm, round(each, 2)


async def pll_release_early(pk, gt_name, open_deg, part_w_mm, clear_mm=PLACE_RELEASE_CLEAR_MM, max_frames=45):
    """P3 ③: command the release opening, return as soon as release_clear_ok (the fingers keep opening while the hand leaves). Not clear within
    max_frames -> wait as fast_pick.release does (record early=False). Same keys as release() + early, gap_mm, clear_each_mm."""
    pk.grip["gripper_set_angle_deg"](open_deg); n = 0; gap = None; each = None
    while n < max_frames:
        await pk.frames(1); n += 1
        gap = pk.gap_mm_for_deg(pk.finger_deg()); ok, each = release_clear_ok(gap, part_w_mm, clear_mm)
        if ok:
            return dict(frames=n, dofs_end=[round(pk.finger_deg(), 2)], trace=[], early=True, gap_mm=round(gap, 1), clear_each_mm=each, part_w_mm=round(part_w_mm, 1))
    r = await pk.release(gt_name, open_deg=open_deg)
    r.update(early=False, gap_mm=None if gap is None else round(gap, 1), clear_each_mm=each, part_w_mm=round(part_w_mm, 1), frames=r.get("frames", 0) + n)
    return r


PBM_HAND_HIGH_M = 0.05   # R08 E: the deferred place check waits for a fresh map with the TCP this far above the bin rim (021409: 0.35 s after the
                         # release the TCP was still at 0.64-0.71 m, rim 0.695; the confirmed places had it at 0.80-0.84 before leaving the bin)


def pbm_hand_high(pk, bmap):
    """R08 E gate for arm_deferred_verify: (TCP z >= rim + PBM_HAND_HIGH_M, record)."""
    try:
        z = float(pk.tcp()[0][2])
    except Exception as e_:
        return True, dict(error=repr(e_)[:80])
    return z >= float(bmap.rim_z) + PBM_HAND_HIGH_M, dict(tcp_z=round(z, 3), sim_s=round(pk.f / 60.0, 2))


_PLL = {}


def pll_lib():
    """11/16 W11: lab/place_lowest.py (pure) loaded once, found from THIS file's folder (_LP_DIR, as pbm_lib)."""
    if not _PLL:
        p_ = os.path.join(os.path.dirname(os.path.dirname(_LP_DIR)), "lab", "place_lowest.py"); ns_ = {"__name__": "place_lowest", "__file__": p_}
        exec(compile(open(p_, encoding="utf-8").read(), p_, "exec"), ns_); _PLL.update(ns_)
    return _PLL


def _pll_top(bmap):
    """the map as it is now; a remembered placement the map has not seen yet = unseen (full)"""
    L_ = pll_lib()
    with bmap.lock:
        top = bmap.top.copy()
    top, n_ = L_["mark_unseen_placed"](top, L_["geom_of"](bmap), getattr(bmap, "outlines", None))
    if getattr(bmap, "_pbm_orig_update", None) is not None and getattr(bmap, "_pll_pending_polys", None):   # PLC-04a (R12 T4 a): a place whose deferred check is
        m_ = L_["poly_mask"](L_["geom_of"](bmap), bmap._pll_pending_polys)                                 # still pending = the map has not seen it with the hand
        n_ += int((m_ & np.isfinite(top)).sum()); top = np.where(m_, np.nan, top)                          # high: its outline is full, whatever the map shows there
    elif getattr(bmap, "_pll_pending_polys", None):
        bmap._pll_pending_polys = None                                                                     # checked (or no longer waiting): forget it
    return top, n_


def _pll_poly_fn(bmap, outline, r_obj):
    if outline is not None:
        return lambda xy, y: bmap.outline_poly(xy, y, outline)
    return lambda xy, y: [(xy[0] + sx * r_obj, xy[1] + sy * r_obj) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


PLACE_SRC_WALL_M = 0.010                                           # spec03-003b: the hand (open fingers, knuckles, palm) stays this far from the source wall's outer face


def place_x_hi(yaw, margin=PLACE_SRC_WALL_M):
    """spec03-003b (pure but for the cached geometry): the largest place TCP x at which the straight-down hand of closing yaw `yaw` stays `margin`
    clear of the source basket's outer xn face (the red / blue bins are 10 mm from it; baseline k20: the right outer finger touched it while
    placing). Hand = lab/arm_fk rigid gripper + link_6 points; wall = arm_fk WALLS["wall_xn"]. None geometry -> no bound (inf)."""
    try:
        G_ = cgl_lib(); AF_ = G_["AF"]
        if not AF_["AVAILABLE"]:
            return float("inf")
        c_ = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0]; q_, _, _ = G_["hand_quat"](c_, [0.0, 0.0, -1.0])
        return float(AF_["WALLS"]["wall_xn"][0][0]) - float(margin) - AF_["hand_extent"](G_["_qmat"](q_))[1]
    except Exception:
        return float("inf")


def pll_spot(pk, bmap, outline, r_obj, yaw0, cls, yaw_ok, when, yaws=None):
    """11/16 W11 + R4 + R4b: the lowest visible spot (lab/place_lowest.lowest_spot); whole outline inside the bin ranks first, one end over the wall
    (centre inside, at most one end per axis, support = wall top) is allowed only when no whole-inside spot exists (GOAL 2.4, DECISIONS #22 b).
    R4: tries P['place_yaw_offsets'] (with +-180 twin when wrist rejects a yaw), unblocking tilt_keep placements."""
    L_ = pll_lib(); pk._pll_why = None                                  # R08 E (supervisor 11/17): why the lowest spot was not used, recorded by the caller
    if yaws is None:
        yaws = []; rej = []
        for off in tuple(P.get("place_yaw_offsets", (0.0,))):
            cand = (yaw0 + off, yaw0 + off + 180.0, yaw0 + off - 180.0)
            y_ = next((v for v in cand if yaw_ok is None or yaw_ok(v)), None)
            if y_ is None:
                rej.append([round(v, 1) for v in cand])
            if y_ is not None and all(abs(y_ - w) > 1e-6 for w in yaws):
                yaws.append(y_)
    else:
        rej = []
    if not yaws:
        pk._pll_why = dict(why="wrist guard rejected every yaw", rejected=rej, outline=outline is not None); return None
    top, n_st = _pll_top(bmap)
    s = L_["lowest_spot"](top, L_["geom_of"](bmap), _pll_poly_fn(bmap, outline, r_obj), yaws, yaw0=yaw0, x_hi_fn=place_x_hi)
    if s is None:
        pk._pll_why = dict(why="no candidate at any yaw (outline longer than the bin on an axis, centre outside the bin, or x_hi excluded)", yaws=[round(v, 1) for v in yaws], outline_size=None if outline is None else [round(v, 3) for v in outline["size"]]); return None
    rec = dict({k_: v_ for k_, v_ in s.items() if k_ != "per_yaw"}, when=when, fresh=int(bmap.fresh), stale_cells=n_st, yaws=[round(v, 2) for v in yaws])
    return dict(xy=list(s["xy"]), yaw_deg=s["yaw_deg"], yaw_offset_deg=round(s["yaw_deg"] - yaw0, 2), gap_mm=None, n_stamps=len(bmap.stamps) + len(getattr(bmap, "outlines", [])),
                fallback=False, no_spot=False, box_full=False, via="lowest", lowest=rec)


PLL_COV_MIN = 0.8              # M3b (DECISIONS #24(c)): the flight spot is decided when the wrist camera has seen this share of the target bin's inner frame in THIS carry ...
PLL_NEAR_M = 0.05              # ... or when the TCP is inside the bin frame grown by this much and the map got >= PLL_NEAR_FRESH fresh updates (the camera looks into the bin from there)
PLL_NEAR_FRESH = 3
PLL_RECHECK_SUP_M = 0.02       # M3b (#24(c)): over the bin the support under the planned outline may exceed the planned support_m by this much before the spot is decided again
PLL_RECHECK_GAIN_M = 0.005     # M3b: the re-decided spot must be lower than the current support by more than this (the lowest_spot support step SUP_Q_M)
PLL_RECHECK_TRUST_M = 0.08     # M3e: a measured support >= this is at the height-map ceiling (rim 86 mm; an unseen cell counts as rim height) = not trusted as "something is really there"
PLL_RECHECK_PLAN_TOL_M = 0.003  # M3e: the new spot may be this much above the planned support_m (floor flatness noise: new spots on the bin floor read 0.0-2.4 mm)
PLL_RECHECK_FLOOR_M = 0.012    # M3e: a new spot this low is on the bin floor (= place_lowest occ_h): always a legal target, never a stack


def pll_recheck_decide(plan_m, new_m, meas_m):
    """M3e (pure): may the over-bin recheck swap the planned spot for the re-decided one? -> (move, why).
    Old rule moved whenever new + GAIN < measured, so a measured 84.5-86 mm (map ceiling / unseen cell) swapped a planned 48.6 mm spot for a DEEPER 59.6 mm one
    (run_20261218_123253 k15, k17: both stack_violation). Now: (1) the new spot is never higher than the plan (plan + 3 mm), unless it is on the bin floor (<= 12 mm);
    (2) it must still be lower than the measurement by more than GAIN; (3) a measurement >= 80 mm is not trusted: it moves the hand only to a bin-floor spot."""
    if new_m is None:
        return False, "no spot"
    if meas_m is not None and new_m + PLL_RECHECK_GAIN_M >= meas_m:
        return False, "no lower spot (stack stays)"
    if new_m > PLL_RECHECK_FLOOR_M and plan_m is not None and new_m > plan_m + PLL_RECHECK_PLAN_TOL_M:
        return False, "new spot %.1f mm is higher than the plan %.1f mm (stack stays)" % (1000 * new_m, 1000 * plan_m)
    if meas_m is not None and meas_m >= PLL_RECHECK_TRUST_M and new_m > PLL_RECHECK_FLOOR_M:
        return False, "measured %.1f mm >= %.0f mm is not trusted; new spot %.1f mm is not on the bin floor (stays)" % (1000 * meas_m, 1000 * PLL_RECHECK_TRUST_M, 1000 * new_m)
    return True, "moved"




def pll_ready(bmap, tp):
    """M3b (pure but for the map): is the over-bin map good enough to lock the spot? -> (ready, dict(cov, near, fresh, why)).
    cov = share of the target bin's inner frame written by the depth in this carry (BasketMap.seen_carry); ready = cov >= PLL_COV_MIN, or the TCP xy is inside the bin frame
    grown by PLL_NEAR_M and fresh >= PLL_NEAR_FRESH."""
    L_ = pll_lib(); g_ = L_["geom_of"](bmap); box = L_["inner_box"](g_, L_["BIN_WALL_M"], 0.0)
    cov = float(bmap.carry_coverage(box)); fresh = int(bmap.fresh)
    near = bool(box[0] - PLL_NEAR_M <= float(tp[0]) <= box[1] + PLL_NEAR_M and box[2] - PLL_NEAR_M <= float(tp[1]) <= box[3] + PLL_NEAR_M)
    why = "coverage" if cov >= PLL_COV_MIN else ("near_bin" if near and fresh >= PLL_NEAR_FRESH else None)
    return why is not None, dict(cov=round(cov, 3), near=near, fresh=fresh, why=why,
                                 dist_to_bin_centre_m=round(math.hypot(float(tp[0]) - 0.5 * (box[0] + box[1]), float(tp[1]) - 0.5 * (box[2] + box[3])), 3))


def hand_yaw_deg(pm, q):
    """M3b (pure): the closing yaw of a hand quaternion q = quat_down_with_yaw(yaw) * (small tilt): yaw = the world-z turn of q relative to quat_down_with_yaw(0)."""
    q0 = pm.quat_down_with_yaw(0.0); qi = (q0[0], -q0[1], -q0[2], -q0[3])
    d = pm.quat_multiply(tuple(q), qi)
    return math.degrees(2.0 * math.atan2(d[3], d[0]))


def carry_mask_fn(pk, live, outline, r_obj, gap_m):
    """M3b (DECISIONS #24(c), GOAL 2.1): live.carry_mask_fn for BasketMap -> f(q) = world-xy polygons of what the hand carries at joint angles q: the held part's measured outline
    (view-A footprint; a disc square when there is none) at the FK TCP, and the two finger footprints at the closed width. Only FK + the measured outline: no truth."""
    def f(q):
        p_, q_ = live.ap.tcp(q); yaw = hand_yaw_deg(pk.pm, q_); xy = (float(p_[0]), float(p_[1]))
        if outline is not None:
            part = BasketMap.outline_poly(xy, yaw, outline)
        else:
            part = [(xy[0] + sx * r_obj, xy[1] + sy * r_obj) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        return [part] + list(pk.planner.finger_boxes(np.asarray(xy, float), yaw, 0.004, gap_m))
    return f


def pll_retarget(pk, bmap, c, cell, yaw, outline, r_obj, tp, Zt, cls):
    """11/16 W11 retarget of the over-bin leg: when the hand is high AND the wrist camera has really looked into the target bin (M3b pll_ready = seen_carry coverage of the inner frame
    >= 80 %, or the TCP inside the bin frame + 5 cm with >= 3 fresh updates; before: any fresh >= 1 = a sliver of the bin), decide again with the yaw kept (the leg's
    orientation is fixed); afterwards keep returning the cell so fly() blends the end point all the way (it moves half the difference per call). Not ready -> None (the old fallback
    of the caller: stop near the bin and wait at most 12 frames in pll_final)."""
    rec = c["place_lowest"]
    if tp[2] < Zt - 0.03:
        return None
    if not rec.get("flight_done"):
        ok_, info_ = pll_ready(bmap, tp)
        if ok_:
            rec["flight_done"] = True
            s = pll_spot(pk, bmap, outline, r_obj, yaw, cls, None, "flight", yaws=[yaw])
            rec["flight_ready"] = dict(info_, tcp_xy=[round(float(v), 3) for v in tp[:2]])
            if s is not None:
                rec["decisions"].append(dict(s["lowest"], from_xy=[round(v, 4) for v in cell], tcp_xy=[round(float(v), 3) for v in tp[:2]], cov_at_decision=info_["cov"], ready_by=info_["why"],
                                             tcp_dist_to_bin_centre_m=info_["dist_to_bin_centre_m"]))
                rec["support_m"] = s["lowest"]["support_m"]; rec["poly"] = s["lowest"]["poly"]
                cell[0], cell[1] = s["xy"]
    return list(cell) if rec.get("flight_done") else None


async def pll_final(pk, bmap, c, cell, yaw, q, outline, r_obj, hold_off, Zt, k, cls, run):
    """11/16 W11, over the bin at Zt: no decision in flight yet -> wait at most 12 frames until the map is ready (M3b pll_ready) and decide (a new spot = a short move at Zt).
    M3b (#24(c)): the support under the outline on the map of this moment vs the planned support_m: more than 2 cm higher (something under the hand the flight map did not see)
    -> decide again once ('over_bin_recheck'); a new spot lower than the current support by > 5 mm = rise to Zt, move there, measure again; only when no spot is lower does the stack stay.
    Then the place height from the map of that moment: part bottom = highest point under the outline + 10 mm. Snapshot npz (record)."""
    L_ = pll_lib(); rec = c["place_lowest"]; n_ = 0
    Zm_ = max(float(Zt), L_["carry_clear_z"](L_["geom_of"](bmap), hold_off))   # M3c: every sideways move over the bin (new spot) keeps the held part's bottom >= 10 mm above the bin wall top (Zt is higher already; if not, rise first)
    rec["carry_clear"] = dict(rim_z=round(float(bmap.rim_z), 4), hold_off_mm=round(1000 * float(hold_off), 1), zt=round(float(Zt), 4), z_move=round(Zm_, 4),
                              part_bottom_over_rim_mm=round(1000 * (Zm_ - float(hold_off) - float(bmap.rim_z)), 1))

    async def _rise_to_zm():
        cur2_, _ = pk.oc["_pose"]("/World/IKTarget")
        if cur2_[2] < Zm_ - 0.005:
            await pk.fly([[cur2_[0], cur2_[1], Zm_]], q, f"k{k+1}:over_bin_clear_up", [], carrying=True)
    if not rec.get("flight_done"):
        tp_, _ = pk.tcp()
        while not pll_ready(bmap, tp_)[0] and n_ < 12:
            await pk.frames(1); n_ += 1; tp_, _ = pk.tcp()
        info_ = pll_ready(bmap, tp_)[1]
        s = pll_spot(pk, bmap, outline, r_obj, yaw, cls, None, "over_bin", yaws=[yaw])
        if s is not None:
            rec["decisions"].append(dict(s["lowest"], from_xy=[round(v, 4) for v in cell], waited_frames=n_, cov_at_decision=info_["cov"], ready_by=info_["why"],
                                         tcp_dist_to_bin_centre_m=info_["dist_to_bin_centre_m"]))
            rec["support_m"] = s["lowest"]["support_m"]; rec["poly"] = s["lowest"]["poly"]
            if math.dist(s["xy"], cell) > 0.005:
                cell[0], cell[1] = s["xy"]
    tp_, _ = pk.tcp()                                                   # M3d: flight_done or not, the descent starts right above the cell: the measured TCP xy > 5 mm off -> rise to Zm_, move, then measure/descend
    if math.dist(tp_[:2], cell) > 0.005:                                # (s1 k11: the flight decided late, fly() stopped half way 0.12 m off; the oblique descent swept a neighbour)
        await _rise_to_zm()
        await pk.fly([[cell[0], cell[1], Zm_]], q, f"k{k+1}:over_bin_move", [], carrying=True)
        rec["moved_at_zm"] = True                                       # M3d: the hand is back at Zm_ (not at the no-stop pre_z): the caller must still run carry_to_pre_place
    top, _ = _pll_top(bmap); poly = _pll_poly_fn(bmap, outline, r_obj)(cell, yaw)
    sup, seen = L_["support_under"](top, L_["geom_of"](bmap), poly)
    plan_ = rec.get("support_m")
    if plan_ is not None and sup - float(plan_) > PLL_RECHECK_SUP_M:             # M3b: the planned spot is not as low as planned: decide again, once
        rc_ = dict(from_xy=[round(v, 4) for v in cell], plan_support_mm=round(1000 * float(plan_), 1), sup_mm=round(1000 * sup, 1), moved=False)
        s = pll_spot(pk, bmap, outline, r_obj, yaw, cls, None, "over_bin_recheck", yaws=[yaw])
        if s is None:
            rc_["why"] = "no spot"
        else:
            rc_.update(new_xy=list(s["xy"]), new_support_mm=round(1000 * s["lowest"]["support_m"], 1))
            rec["decisions"].append(dict(s["lowest"], from_xy=[round(v, 4) for v in cell], recheck=True))
            mv_, why_ = pll_recheck_decide(plan_, s["lowest"]["support_m"], sup)
            if mv_:
                cur_, _ = pk.oc["_pose"]("/World/IKTarget")
                if cur_[2] < Zm_ - 0.005:
                    await pk.fly([[cur_[0], cur_[1], Zm_]], q, f"k{k+1}:over_bin_recheck_up", [], carrying=True)
                cell[0], cell[1] = s["xy"]
                await pk.fly([[cell[0], cell[1], Zm_]], q, f"k{k+1}:over_bin_recheck_move", [], carrying=True)
                rec["moved_at_zm"] = True
                rec["support_m"] = s["lowest"]["support_m"]; rec["poly"] = s["lowest"]["poly"]; rc_["moved"] = True
                top, _ = _pll_top(bmap); poly = _pll_poly_fn(bmap, outline, r_obj)(cell, yaw)
                sup, seen = L_["support_under"](top, L_["geom_of"](bmap), poly); rc_["sup_after_mm"] = round(1000 * sup, 1)
            else:
                rc_["why"] = why_
        rec["recheck"] = rc_
    lf_ = [d_["support_m"] for d_ in rec.get("decisions", []) if d_.get("support_m") is not None]   # ISSUE-002c: stale map -> last fresh height + 10 mm
    z = L_["place_tcp_z"](L_["geom_of"](bmap), sup, hold_off, fresh=int(bmap.fresh), last_fresh_m=max(lf_) if lf_ else None)
    rec.update(final=dict(xy=[round(v, 4) for v in cell], support_mm=round(1000 * sup, 1), seen=round(seen, 3), fresh=int(bmap.fresh), z=round(z, 4), poly=[list(map(float, p_)) for p_ in poly],
                          margin_mm=round(1000 * L_["poly_margin"](poly, L_["inner_box"](L_["geom_of"](bmap), L_["BIN_WALL_M"], 0.0)), 1)))
    if P.get("save_map_snapshot"):
        try:
            f_ = os.path.join(run, f"k{k+1}_bin_map_final.npz"); bmap.snapshot(f_); rec["final"]["npz"] = f_
        except Exception as e_:
            rec["final"]["npz"] = "error: " + repr(e_)
    return z


REORIENT_S = 1.0                                                     # v1 grasp_plan.py 460: turning a tilted hand back to straight down


def tilt_quat(pm, yaw, tilt_signed):
    """11/11 A2 (pure): quat_down_with_yaw(yaw) turned about the WORLD closing axis c = (cos yaw, sin yaw, 0) by tilt_signed deg; the hand axis
    becomes down*cos t + (c x down)*sin t = reach_table.tilt_frame (env_area._tilt_plans about_close); the closing axis stays horizontal (L1)."""
    h = math.radians(tilt_signed) / 2.0; c = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
    return list(pm.quat_multiply((math.cos(h), c[0] * math.sin(h), c[1] * math.sin(h), 0.0), pm.quat_down_with_yaw(yaw)))


def tilt_motion_plan(ti, g, yaw, base_xy, transit_z, top_z, ap, pm):
    """11/11 A2 (pure): the tilted pick of one part. ti = pl["tilt"] (|tilt|, z_transfer, transit_080); g = grasp TCP; yaw = the FINAL closing
    yaw (after the variant / fold). The sign leans the hand's top toward the base (as the offline table). Zt = min(transit_z, z_transfer).
    pre = on the hand axis at the straight path's pre height; e = on the axis at Zt - 5 mm; e_up = 5 mm above e (the turn leg)."""
    tilt = int(ti.get("tilt") or 0); zt_tab = ti.get("z_transfer")
    zt = float(transit_z) if zt_tab is None else min(float(transit_z), float(zt_tab))
    sgn = 1
    if tilt:
        c = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw))); side = (-c[1], c[0])
        ref = ti.get("lean_xy") or (base_xy[0] - g[0], base_xy[1] - g[1])     # 11/16 task-11: a cloud plan's own hand-top lean; none = toward the base (as before)
        sgn = 1 if (-side[0]) * ref[0] + (-side[1]) * ref[1] >= 0 else -1
    ts = sgn * tilt; t = math.radians(ts); c3 = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0)
    a = (-c3[1] * math.sin(t), c3[0] * math.sin(t), -math.cos(t))
    along = lambda z_: [g[0] - a[0] * (z_ - g[2]) / -a[2], g[1] - a[1] * (z_ - g[2]) / -a[2], z_]
    pre_z = min(zt, max(float(top_z) + float(ap.get("pre_above_m", 0.04)), float(g[2])))
    e = along(zt - 0.005)
    q = tilt_quat(pm, yaw, ts); q_down = list(pm.quat_down_with_yaw(yaw))
    rec = dict(tilt_deg=ts, yaw=round(yaw, 2), approach=[round(v, 5) for v in a], zt=round(zt, 4), z_transfer_table=zt_tab, transit_080=ti.get("transit_080"),
               pre=[round(v, 4) for v in along(pre_z)], e=[round(v, 4) for v in e], q=[round(v, 6) for v in q], reorient_s=REORIENT_S)
    return dict(zt=zt, q=q, q_down=q_down, a=a, pre=along(pre_z), e_app=along(zt), e=e, e_up=[e[0], e[1], zt], reorient_s=REORIENT_S, rec=rec)


def tilt_approach_legs(cur_p, t_, fillet, ap):
    """11/11 A2 (pure): leg 1 (fast) up to Zt if lower -> the point of the hand axis at Zt -> down the axis to the pre-grasp, turning to the tilted
    hand on the way; leg 2 (slow, approach v / a) down the axis to the grasp (run_live gives it the grasp point)."""
    pts, rad = [], []
    if cur_p[2] < t_["zt"] - 0.02:
        pts.append([cur_p[0], cur_p[1], t_["zt"]]); rad.append(fillet)
    pts += [list(t_["e_app"]), list(t_["pre"])]; rad += [fillet, 0.0]
    return [dict(pts=pts, radii=rad, q=t_["q"], vmax=None, amax=None, part="fast", pre_z=t_["pre"][2]),
            dict(pts=[list(t_["pre"])], radii=[], q=t_["q"], vmax=approach_va(ap, "descent")[0], amax=approach_va(ap, "descent")[1], part="slow",   # W15
                 pre_z=t_["pre"][2])]


def abort_up_start(tcp_p, tcp_q, tgt_p, tgt_q, stuck):
    """ISSUE-002 MOT-06 (pure): where abort_up starts. stuck -> (TCP position, TCP orientation, TCP orientation as the leg's end orientation):
    the IK target is reset onto the real hand, so the carrot starts with no position or turn lag (scale 1, not clamped to 0) and lifts with the
    hand's own orientation. Otherwise (tgt_p, tgt_q, None): unchanged (the caller keeps its qd; the normal abort_up command is not touched)."""
    if stuck:
        q_ = [float(v) for v in tcp_q]
        return [float(v) for v in tcp_p], q_, list(q_)
    return tgt_p, tgt_q, None


IN_BIN_Z_MARGIN_M = 0.03     # M1a: the hand counts as "in the bin" while its TCP xy is inside the bin box and its z is below the wall top + this


def hand_in_bin(tcp_xyz, bmin, bmax, margin=IN_BIN_Z_MARGIN_M):
    """M1a (pure): True while the TCP (xyz) is over the bin footprint and lower than the wall top + margin (bmin/bmax = the static bin box)."""
    return bool(bmin[0] < tcp_xyz[0] < bmax[0] and bmin[1] < tcp_xyz[1] < bmax[1] and tcp_xyz[2] < bmax[2] + margin)


def cloud_job_done(job):
    """M1a (pure): the background cloud plan of `job` (from _cloud_start) is ready (or there is no plan thread at all)."""
    w = job.get("w")
    return w is None or bool(w.done())


def degenerate_leg_kw(cur_p, pts, tol=0.002):
    """11/11 fix A+ (supervisor: only where the leg really degenerates; pure but reads P): {"vmax", "amax"} = P's v_free / a_free when
    P["abort_up_trapezoid"] is on AND the leg [cur_p] + pts has only 2 distinct points (neighbours closer than tol dropped); else {} (fast_pick.fly's
    own choice). W2 (Lin 11/16 "only fast"): tol 1e-6 -> 2 mm, the same rule as fast_pick.merge_close_points (MERGE_TOL_M), which fly now applies
    itself to every leg (a straight leg is a trapezoid there too). A first point 0.01-1 mm from cur_p passed 1e-6 and made rescan_view crawl."""
    if not P.get("abort_up_trapezoid"):
        return {}
    q_ = [np.asarray(cur_p, float)]
    for p_ in pts:
        p_ = np.asarray(p_, float)
        if float(np.linalg.norm(p_ - q_[-1])) >= tol:
            q_.append(p_)
    return {"vmax": P["v_free"], "amax": P["a_free"]} if len(q_) <= 2 else {}


class QuatWatch(list):
    """11/11 C2 fix (record only): fast_pick appends (t, truth()) every 3 frames; this list adds the parts' quaternions (picker.truth_q()) as a
    third column, so truth() keeps returning xyz to every consumer (block_in_hand_mm, ReleaseDebug, grasp_err, in_basket_after, ...)."""
    def __init__(self, rows, pk):
        super().__init__(rows); self._pk = pk

    def append(self, row):
        try:
            row = tuple(row) + (self._pk.truth_q(),)
        except Exception as e_:
            row = tuple(row) + ({"error": repr(e_)[:80]},)
        super().append(row)


def keep_plan(pl, g, base_xy, pm):
    """11/11 C2 tilt_keep (pure): the part's grasp tilt (|tilt| from the plan, the sign leaning the hand's top to the base, as tilt_motion_plan) at
    the FINAL grasp yaw; the hand's top lean direction (horizontal unit); the tilted quaternion; the lowest fingertip's drop below the pads."""
    tilt = int(pl["tilt"]["tilt"]); yaw = float(pl["yaw_deg"])
    c = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw))); side = (-c[1], c[0])
    ref = pl["tilt"].get("lean_xy") or (base_xy[0] - g[0], base_xy[1] - g[1])   # 11/16 task-11: as tilt_motion_plan
    sgn = 1 if (-side[0]) * ref[0] + (-side[1]) * ref[1] >= 0 else -1
    ts = sgn * tilt; lean = (-side[0] * sgn, -side[1] * sgn)                 # the hand's top (and the finger bodies) lean this way
    q = tilt_quat(pm, yaw, ts); drop = 0.027 / 2 * math.sin(math.radians(tilt))
    return dict(tilt=ts, yaw=yaw, lean=lean, q=q, tip_drop=drop, sh=0.060 * math.sin(math.radians(tilt)),
                rec=dict(tilt_deg=ts, grasp_yaw=round(yaw, 2), lean=[round(v, 4) for v in lean], tip_drop_mm=round(1000 * drop, 1)))


def keep_lean_at(keep, yaw):
    """the lean direction when the closing axis is at yaw (the hand turned about world z by yaw - grasp yaw)"""
    d = math.radians(float(yaw) - keep["yaw"]); l0 = keep["lean"]
    return (l0[0] * math.cos(d) - l0[1] * math.sin(d), l0[0] * math.sin(d) + l0[1] * math.cos(d))


def keep_lean_ok(keep, yaw, bmin, bmax, base_xy):
    """the hand's top leans toward the arm base at the place (as the offline bin reach, planC: top toward the base)"""
    l_ = keep_lean_at(keep, yaw); cx, cy = (bmin[0] + bmax[0]) / 2, (bmin[1] + bmax[1]) / 2
    return l_[0] * (base_xy[0] - cx) + l_[1] * (base_xy[1] - cy) > 0


def keep_q(pm, keep, yaw):
    """the tilted grasp quaternion turned about world z to the place yaw (the part stays flat)"""
    h = math.radians(float(yaw) - keep["yaw"]) / 2.0
    return list(pm.quat_multiply((math.cos(h), 0.0, 0.0, math.sin(h)), keep["q"]))


class _KeepFingers:
    """the planner seen through a tilted hand: finger_boxes widened toward the lean by FINGER_L sin t (the finger bodies above the tips)"""
    def __init__(self, planner, keep):
        self._p, self._k = planner, keep

    def __getattr__(self, n):
        return getattr(self._p, n)

    def finger_boxes(self, center_xy, yaw_deg, margin=None, gap_m=None):
        p = self._p; m = p.CLEARANCE_M if margin is None else margin; g = p.FINGER_GAP_OPEN_M if gap_m is None else gap_m
        a = math.radians(yaw_deg); u = np.array([math.cos(a), math.sin(a)]); off = g / 2 + p.FINGER_THICK_M / 2
        l_ = np.array(keep_lean_at(self._k, yaw_deg)); sh = self._k["sh"]
        return [p._rect_corners(np.asarray(center_xy, float) + s_ * off * u + l_ * sh / 2, (p.FINGER_THICK_M + 2 * m, p.FINGER_WIDTH_M + 2 * m + sh), yaw_deg)
                for s_ in (1, -1)]


def keep_mask_on(pk, bmap, keep):
    """this bin map's _mask sees the tilted fingers until keep_mask_off (instance override; the class method is untouched)"""
    keep_mask_off(pk)
    orig = type(bmap)._mask
    bmap._mask = lambda xy, r, yaw_deg, gap_m, planner, outline=None, orig=orig, bm=bmap: orig(bm, xy, r, yaw_deg, gap_m, _KeepFingers(planner, keep), outline)
    pk._keep_bmap = bmap


def keep_mask_off(pk):
    bm = getattr(pk, "_keep_bmap", None)
    if bm is not None and "_mask" in vars(bm):
        del bm._mask
    pk._keep_bmap = None


def plate_raise_pass(tried, own, cz, rt_, pm_, inner, rim, P):
    """11/11 C2 plate_raise_end (Lin: the pads may sit 2-6 mm over H/2 to clear the plate): every direction is blocked; the ones blocked by the
    part's own points (tilted) are tried again with the TCP raised 1, 2 .. mm; the smallest clear raise + 2 mm, at most 6 mm over (1); the walls
    checked at that height. Returns the ok_ tuples it opened (the rows get ok, z, plate_raise_mm)."""
    out = []
    for r in tried:
        ctx = r.get("_ctx")
        if not ctx:
            continue
        i_, y_pl, w, gap, tilt, lk, z_c, half_, drop = ctx; y = float(r["yaw"])
        for k in range(1, 7):
            dz = k / 1000.0
            n = own_points_tilted(own, cz[:2], y, tilt, gap, z_c + dz - pm_.FINGER_DESCENT_M, pm_.CLEARANCE_M,
                                  dims=(rt_["FINGER_T"], rt_["FINGER_W"], rt_["FINGER_L"]), descent=pm_.FINGER_DESCENT_M)
            if n <= 3:
                up = dz + 0.002
                if up > 0.006 + 1e-9 or z_c + up > half_ + 0.006 + 1e-9:
                    r["plate_raise_why"] = f"clears at +{1000 * dz:.0f} mm but +2 mm margin is over the 6 mm limit"; break
                zr = z_c + up
                if inner is not None:
                    ztop = max(zr + 0.10, (lk or {}).get("z_transfer") or 0.0)
                    wc = rt_["finger_wall_clear"]([cz[0], cz[1], zr], y, tilt, gap, inner, rim, ztop)
                    if wc < 0:
                        r["plate_raise_why"] = "raised: fingers outside the basket wall"; break
                    r["wall_mm"] = round(1000 * wc, 1)
                r.update(ok=True, z=round(zr, 4), plate_raise_mm=round(1000 * up, 1), raise_mm=round(1000 * (zr - z_c), 1) + r.get("raise_mm", 0.0),
                         pad_minus_half_h_mm=round(1000 * (zr - half_), 1), own_pts_raised=n, why_before=r.pop("why", None))
                out.append((i_, y_pl, w, gap, tilt, lk, r)); r["_dy"] = r.get("_dy", 0.0); r["_mode"] = r.get("_mode")
                break
        else:
            r.setdefault("plate_raise_why", "own points still under the fingers at +6 mm")
    return out


def own_points_tilted(pts, c_xy, yaw, tilt, gap, z_tip0, margin, dims=None, descent=0.0):
    """11/11 round 2 (pure): own view-A points under a TILTED open finger. Each finger = a box FINGER_T (along the closing axis c) x FINGER_W (across,
    m) x FINGER_L (up the hand axis), turned by tilt about c; its tip-edge centre at z_tip0, at c_xy +- c (gap/2 + FINGER_T/2). In the plane (h, z),
    h = the horizontal lean direction, the finger's section is a rectangle turned by t: its LOWER face at a horizontal offset d from the tip-edge
    centre is z_tip0 + w0' - (d + w0) tan t for -w0 <= d <= w0 (the tip face) and z_tip0 - w0' + (d - w0) / tan t beyond (the long side rising),
    with w0 = (W/2) cos t, w0' = (W/2) sin t (W = FINGER_W; the margin widens the c and d extents only). A point counts when inside the finger's
    c-extent (+margin) and the box's d-extent and higher than that lower face. dims = (FINGER_T, FINGER_W, FINGER_L) (engineer round 2: the
    reach_table constants; None = the round-2 literals); descent (engineer round 2): the tips move this far along the hand axis while closing, i.e.
    descent sin t towards -h, so d_min reaches that much further (0 = as round 2). Straight-down grasps keep own_points_in."""
    P_ = np.asarray(pts, float)
    t = math.radians(abs(tilt)); c = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    side = np.array([-c[1], c[0]]) * (1 if tilt >= 0 else -1)                 # tilt_frame: a_h = side * sin t -> the hand's top leans to -side
    h = -side
    T0, W, L = dims or (0.031, 0.027, 0.060)
    T_ = T0 + 2 * margin                                                      # the margin widens the footprint (c and d), not the finger's lower face
    w0, w0z = (W / 2) * math.cos(t), (W / 2) * math.sin(t)
    d_min, d_max = -w0 - margin - descent * math.sin(t), L * math.sin(t) + w0 + margin
    n = 0
    for s in (1, -1):
        tip = np.asarray(c_xy, float) + c * s * (gap / 2 + T0 / 2)
        rel = P_[:, :2] - tip
        along_c = rel @ c; d = rel @ h
        inside = (np.abs(along_c) <= T_ / 2) & (d >= d_min) & (d <= d_max)
        low = np.where(d <= w0, z_tip0 + w0z - (d + w0) * math.tan(t),            # the tip face: from (-w0, +w0z) down to (w0, -w0z)
                       z_tip0 - w0z + (d - w0) / max(math.tan(t), 1e-9))        # the long side rising away from the tip
        n += int((inside & (P_[:, 2] > low)).sum())
    return n


def own_points_in(boxes, pts, z_tip):
    """11/11 fix item 2 (1) (pure): how many of the part's own view-A points lie inside a finger footprint (convex quads) and higher than the
    lowest fingertip (they would be under a finger coming down)."""
    P_ = np.asarray(pts, float)
    P_ = P_[P_[:, 2] > z_tip]
    if len(P_) == 0:
        return 0
    inside = np.zeros(len(P_), bool)
    for b in boxes:
        b = np.asarray(b, float); ok = np.ones(len(P_), bool); sgn = None
        for i in range(len(b)):
            a_, c_ = b[i], b[(i + 1) % len(b)]
            cr = (c_[0] - a_[0]) * (P_[:, 1] - a_[1]) - (c_[1] - a_[1]) * (P_[:, 0] - a_[0])
            sgn = np.sign(cr) if sgn is None else sgn
            ok &= (cr * sgn) >= 0
        inside |= ok
    return int(inside.sum())


def source_rim(prim):
    """11/11 A2: the source crate's top z (its stage box max z; 0.7398 m in lab_cell_g1, not v1's 0.6856); None if not readable."""
    try:
        return round(float(globals()["_box"](prim)[1][2]), 4)
    except Exception:
        return None


def part_at_close_rec(name):
    """11/11 fix-A1 (report only, tilt_check C2): the target part's PhysX pose at the close (the sort's part_pose), never read by any decision."""
    try:
        return dict(name=name, pose=[round(float(v), 5) for v in globals()["part_pose"](name)])
    except Exception as e_:
        return dict(name=name, error=repr(e_)[:120])


def source_inner(prim, wall_m):
    """11/11 R5 A1: ((x0, y0), (x1, y1)) inner walls of the source basket = its stage box (the sort's _box) minus wall_m; None when the box
    cannot be read (then the wall check is skipped and that is recorded)."""
    try:
        lo, hi = globals()["_box"](prim)
        return [[round(lo[0] + wall_m, 4), round(lo[1] + wall_m, 4)], [round(hi[0] - wall_m, 4), round(hi[1] - wall_m, 4)]]
    except Exception:
        return None


def reach_lib():
    """11/11 R5 step 2: lab/reach_table.py (pure, area.json) loaded once, next to this file; its table loaded once."""
    if not _REACH:
        p_ = os.path.join(_LP_DIR, "reach_table.py"); ns_ = {"__name__": "reach_table", "__file__": p_}      # 11/13: next to THIS file (see _LP_DIR); ns_ = {"__name__": "reach_table", "__file__": p_}
        exec(compile(open(p_, encoding="utf-8").read(), p_, "exec"), ns_)
        _REACH.update(reach_decide=ns_["reach_decide"], table=ns_["load_table"]())
        _REACH.update({k_: ns_[k_] for k_ in ("tilt_lookup", "tilt_frame", "finger_wall_clear", "tilt_tip_drop", "FINGER_L", "FINGER_T", "FINGER_W") if k_ in ns_})   # 11/11 R5 A1
    return _REACH


def exc_after_error(pk, live, shared, paused0, result, run, i_obs0):
    """11/11 R1+R3 (P6c diag 3): after run_live failed.
    R1 recover_unpause (default on; P["recover_unpause"]=False = as before): run_live sets live.paused=True before the grasp and only the normal
    path sets it back, so after an error the shared Live stayed paused and every frame at view A was gated out (0 frames). Put back the entry value.
    R3 exception_logs (default on, record only): write truth_watch.json / tcp_log.json (if save_tcp_log, as the normal path) / obs_log.json too."""
    rec = {}
    if shared and live is not None and P.get("recover_unpause", True):
        try:
            rec["paused_at_error"] = bool(getattr(live, "paused", False)); live.paused = paused0; rec["paused_restored_to"] = paused0
        except Exception as e_:
            rec["unpause_error"] = repr(e_)
    if P.get("exception_logs", True):
        files = []
        for fn, get_, on_ in (("truth_watch.json", lambda: pk.watch_log, True),
                              ("tcp_log.json", lambda: [[round(float(v), 5) for v in r] for r in pk.tcp_log], bool(P.get("save_tcp_log"))),
                              ("obs_log.json", lambda: live.obs_log[i_obs0:], live is not None)):
            if not on_:
                continue
            try:
                json.dump(get_(), open(os.path.join(run, fn), "w")); files.append(fn)
            except Exception as e_:
                rec.setdefault("log_errors", {})[fn] = repr(e_)
        rec["logs_written"] = files
    rec.update(error_scoring_rec(pk))                                          # 11/11 corner 1a (report only): scoring on the error path too
    if rec:
        result["after_error"] = rec


def _write_html(run, r):
    """Small report: video + per-pick times + what ended up in the basket (stage truth is for this report only)."""
    rows = "".join(f"<tr><td>{c['k']}</td><td>{c['cls']}{' (moved aside)' if c.get('kind') == 'relocate' else ''}</td><td>{c['conf']:.2f}</td><td>{'yes' if c.get('ok') else 'no'}</td>"
                   f"<td>{c['from_arrive_to_release_s']}</td></tr>" for c in r.get("cycles", []))
    ev = {e["name"]: e["sim_s"] for e in r.get("events", [])}
    rel = [e["sim_s"] for e in r.get("events", []) if e["name"].endswith(":released")]
    gaps = ", ".join(f"{b - a:.1f}" for a, b in zip(rel, rel[1:])) or "-"
    tb, ta, inb = r.get("truth_before", {}), r.get("truth_after", {}), r.get("in_basket_after", {})
    moved = "".join(f"<tr><td>{n}</td><td>{'in basket' if inb.get(n) else 'on table'}</td></tr>" for n in ta if ta[n] != tb.get(n))
    html = f"""<!doctype html><meta charset=utf-8><title>detect_pick (video mode)</title>
<style>body{{font:14px system-ui;max-width:1000px;margin:24px auto;padding:0 16px}}td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left}}video{{max-width:100%}}</style>
<h2>detect_pick({r.get('target')!r}) -- video mode</h2>
<p>Scan {ev.get('scan_done', 0):.1f} s, total {r.get('total_sim_s')} sim-s. Seconds from arriving at an object to releasing it: see table.
Seconds from one release to the next: {gaps}.</p>
<video src="wrist.mp4" controls autoplay loop muted></video>
<table><tr><th>pick</th><th>class</th><th>conf</th><th>holding at the basket</th><th>arrive to release (s)</th></tr>{rows}</table>
<h3>Blocks that moved (stage truth, report only)</h3><table>{moved}</table>
<p>{r.get('error') or ''}</p>"""
    open(os.path.join(run, "index.html"), "w", encoding="utf-8").write(html)


def error_scoring_rec(pk):
    """11/11 corner 1a (report only, never a decision): on the error path the scoring (check_acceptance) needs every part vs its own class's bin
    and the start / end positions, as the normal path's in_own_bin_after / truth_before / truth_after."""
    out = {}
    if hasattr(pk, "own_bin_box"):
        try:
            ta_ = pk.truth(); out["truth_after"] = ta_; out["in_own_bin_after"] = own_bin_after(ta_, pk.own_bin_box)
            if getattr(pk, "_truth0_rec", None) is not None:
                out["truth_before"] = pk._truth0_rec
        except Exception as e_:
            out["in_own_bin_after_error"] = repr(e_)[:120]
    return out


def start_live(target="sphere", max_picks=12, rec=True):
    builtins._lab_live_task = asyncio.ensure_future(LivePicker().run_live(target, max_picks, rec))


def nearest_in_source(truth, xy, inner, margin=0.0):
    """runB1:name-sync (pure, report only): the stage name of the part nearest to xy among the parts that are in the source basket NOW (xy inside the inner box +- margin).
    truth = {name: [x, y, z]} read at the moment of the pick (never the round-start snapshot: parts already carried away are not candidates). No part in the box -> None.
    inner None (box unknown) -> every part is a candidate (the old behaviour)."""
    if not truth:
        return None
    cand = {n: p for n, p in truth.items() if inner is None or (inner[0][0] - margin <= p[0] <= inner[1][0] + margin and inner[0][1] - margin <= p[1] <= inner[1][1] + margin)}
    if not cand:
        return None
    return min(cand, key=lambda n: math.dist(cand[n][:2], xy[:2]))


LivePicker.nearest_in_source = staticmethod(nearest_in_source)       # runB1:name-sync: reachable from the sort's picker subclass (report only)
