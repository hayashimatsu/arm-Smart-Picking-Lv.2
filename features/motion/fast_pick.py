"""features/motion/fast_pick.py -- continuous-motion pick-and-place (phase 1: one detect(), then no stops except grasp and place).

What is different from grasp/pick.py:
  * ONE continuous IK-target trajectory per leg (rounded corners, trapezoid speed, set every frame by sim time);
    the arm only stops at the grasp point and at the place point.
  * IK slew cap raised (MAX_JOINT_DELTA_PER_STEP) so the TCP can follow ~1 m/s.
  * Gripper: ONE close command (contact angle from the measured width + squeeze), no 1-degree steps, no fixed waits.
  * No re-detect between picks, no basket depth photo, no return home between picks.
  * Place: the object is lowered onto the basket floor (in a grid cell) and released there -- no drop from height.
Reuses grasp/pick.py Picker (planner, gripper, pose helpers).

0b-B07: the old stand-alone run / start / plan-all entry and the per-frame release recorder are deleted; sort() reaches
this file only through FastPicker (-> LivePicker -> SortPicker).
"""
import asyncio, builtins, datetime, json, math, os, time, traceback, types
import numpy as np

def _project_root():
    """Project root: parent of lab/ when loaded with __file__ set, else parent of the folder holding the open scene."""
    f = globals().get("__file__")
    if f:
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(f))))
    import omni.usd
    return os.path.dirname(os.path.dirname(os.path.abspath(omni.usd.get_context().get_stage().GetRootLayer().realPath)))


ROOT = _project_root()
OUT = os.path.join(ROOT, "outputs", "lab", "fast")

P = dict(
    ik_cap=0.08,            # MAX_JOINT_DELTA_PER_STEP while this runs (rad per update, whole arm)
    v_free=1.0, a_free=4.0,         # TCP speed / accel when nothing is held
    v_carry=0.6, a_carry=1.2,       # holding an object
    v_final=0.35,                   # (unused) reserved
    transit_z=0.76,                 # TCP height for travel (basket rim 0.6856 + held object + margin)
    fillet=0.07, fillet_down=0.04,  # corner rounding radius (m)
    pre_above_top=0.06,             # TCP height above the tallest object top at the start of the descent
    floor_z=0.6035,                  # basket inner floor (estimate; calibrated from the run report)
    place_clear=0.003,              # object bottom this far above the floor when released
    squeeze_deg=5.0,                # firm squeeze: close command = contact angle(measured) + this (the pads self-centre the object)
    squeeze_extra_deg=3.0,          # extra closing per re-squeeze when the tug test shows the object is slipping
    tug_lift_m=0.012, tug_slip_deg=1.5, min_lag_deg=1.0,   # tug test: lift this far, finger must stay put and keep pushing against the object
    close_pre_deg=4.0,              # fast jump to (predicted contact - this), then a continuous ramp
    close_ramp_deg_per_frame=0.35, contact_lag_deg=1.5,
    wall_margin=0.06, grid=(4, 3),
    lag_lo=0.025, lag_hi=0.07,      # m: carrot slows between these TCP-to-target distances, stops at lag_hi
    rot_lo=6.0, rot_hi=20.0,        # deg: same for orientation lag
    width_tol_mm=(0.65, 6.0),        # a grasp is plausible when 0.65 x short side <= closed width <= planned width + 6 (the firm squeeze turns the object onto its true
                                    # short side, which can be narrower than the perceived one: lying cylinders were measured 49-55 mm, are 40 mm;
                                    # a 66 mm neighbour between the pads for a 40 mm target is still rejected). Evidence: batch2_clean1.json
    preshape_clear_m=0.04,          # pre-shape the gripper for the next object only when the TCP is within this of the travel height (the hand is then clear of the block just released)
    visual_refine=False,            # option, default OFF: False / "change" / "estimate" (lab/README-lab.md); see live_pick.py retarget()
    refine_z_m=(0.03, 0.30),        # corrections only while the TCP is this far above the grasp height (low = close to the object, hand not yet in the way)
    moved_m=0.012,                  # "change" mode: only when the depth blob is this far from the scanned position (the block moved after the scan)
    tight_margin=0.002,             # m: finger clearance in the last-resort tier (normal 0.006)
    touch_margin=-0.003,            # m: finger 'clearance' of the very last tier (negative = the fingers may touch a neighbour's edge by 3 mm)
    tight_open_margin=0.010,        # m: gripper opening = block width + this in the last-resort tiers (normal 0.020)
    max_relocations=6,              # neighbours that may be moved aside in one run when every target is blocked by one
    rot_speed=3.0,                  # rad/s: leg time is at least angle / rot_speed
    place_outline=False,            # 11/09 options for the place spot (defaults = before): True = check / remember the measured footprint, not the top-face disc
    place_rank="base",              # "base" = nearest free spot to the arm base; "clearance" = the free spot farthest from occupied cells (ties: nearest the base)
    place_yaw_offsets=(0.0,),       # closing-axis turns (deg) tried in order when no spot is free at the grasp yaw
    place_map_res_m=None,           # basket map cell size (None = 10 mm as before)
    place_wrist_guard=False,        # True = choose place_yaw or place_yaw +-180 so joint_6_t stays inside its range for grasp -> place -> home (11/09)
    place_release_open="full",      # "full" = open fully at the place (before); "grasp" = only as wide as for the grasp (width + OPEN_MARGIN): narrower fingers in the bin
    place_wall_m=None,              # bin map wall margin (None = 30 mm from the bin box as before; the box includes the 10 mm wall)
    place_gap_tiers=None,           # free-space margins tried in order (None = 15 / 8 / 3 mm as before)
    place_align_deg=None,           # None = keep the grasp yaw; else turn every part so its long side points this way (world deg) -- for place_rank "rows"
    place_release_margin_m=None,    # 11/10: None = before; else release opening = max(planned, measured after close) + this (lab/live_perception.release_gap_m),
                                    #   the spot is checked again with it after the tug test
    place_fallback=None,            # 11/10: None = the fixed fallback cells (before); "emptiest" = the emptiest map point, no_spot / box_full recorded
    width_check="abort",            # 11/10: "abort" = closed width out of tolerance aborts (before); "neighbor" = abort only if a neighbour is near the fingers
    grasp_arrive_s=None,            # 11/10: sim seconds the hand may take to reach the grasp point (None = 150 app frames as before; with 3 physics steps per frame that is 7.5 s)
    grasp_height_tol_m=None,        # 11/10: None = close wherever the hand is (before); else do not close when the TCP is more than this off the planned grasp height
    rotate_before_descent=False,    # 11/10 E: True = the wrist turn is finished at a pre-grasp / pre-place height above the spot; the last part of the descent is straight down
    approach=None,                  # 11/10 E: None = one leg down (before); dict(pre_above_m, v, a, lift_m): fast to pre_above_m above the part top, then a slow
                                    #   trapezoid (v m/s, a m/s2) straight down; after the tug test a slow lift of lift_m before the carry
    save_tcp_log=False,             # 11/10 E: True = tcp_log.json (sim t, TCP, target, finger deg, target / TCP turn to go deg) in every run_live folder
    choose_rank="near",             # 11/10 D: "near" = nearest graspable target (before); "clear" = the one with the most room around it first
    chain=False,                    # 11/10 D: True = after a good place fly straight to the next part planned during the carry; back to view A only after a
                                    #   failure, a slip in the tug test, or when the next part lies within this grasp's finger range + chain_touch_m
    chain_touch_m=0.006,
    save_map_snapshot=False,        # 11/10 G0: True = k<n>_bin_map.npz at every place decision (record only)
    fold_yaw=False,
    corner_limit=False,             # 11/10 G3 U2b: True = carry legs use speed_profile (normal and tangential acceleration <= a / sqrt 2 each)
    carry_lag_strict=False,         # 11/10 G3 U2c: True = no extra lag allowance (el, er) while carrying with several physics steps per frame
    j1_slow_ratio=None,             # 11/10 G3 U2c: e.g. 0.85 = while carrying, slow the carrot once joint 1 runs above this share of its speed limit
    ik_cap_scale=False,             # 11/10 G3: True = MAX_JOINT_DELTA_PER_STEP <= 0.95 x slowest joint limit / 60 (the follower's speed then stays under it)
    drop_detect_deg=None,           # 11/10 G2 U3: e.g. 2.5 = in the carry, the finger closing this much more within drop_window_s means the part fell
    drop_window_s=0.2,
    floor_filter_m=None,            # 11/10 G4 U1b: e.g. 0.003 = drop points lower than floor - this before the view-A footprint
    floor_filter_classes=(),        # 11/10 G4: classes the floor filter applies to (empty = every class)                 # 11/10 F1 (wrist plan A): True = grasp at the 180-deg twin yaw nearest the wrist's present angle; a place turn > 90 deg flips too
    outline_diag=False,             # 11/10 stage 4a: True = record footprint variants + the chosen target's mask / points (npz) at view A; never used by a decision
    step_follow=False,              # 11/10 P5 (Lin chose P4 A): True = during fly() only, the IK follower and the carrot update every physics step (R F7b:
                                    #   outputs/tests/20261110_R/r1_fly_f7.py); TCP / hand read from the PhysX link transform; restored after every leg
    stuck_detect=dict(window_s=0.75, scale_mean=0.05, lag_mm=35.0, carrot_mm=10.0, legs=("to_pre_grasp",)),   # R12 T3 (Lin 11/17「原地晃動、動彈不得」): an
                                    #   armed leg whose last window_s has the carrot waiting (mean scale <= scale_mean), the hand far behind (every lag >= lag_mm)
                                    #   and the carrot held (net move < carrot_mm) stops with abort_leg kind "stuck" (the caller clears it and takes the next part)
)


# ------------------------------------------------------------------ path helpers
def rounded_path(pts, radii, n=14):
    """Polyline through pts; interior corners i replaced by a quadratic Bezier of radius radii[i]. Returns dense (N,3)."""
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        d = min(radii[i], 0.5 * l1, 0.5 * l2)
        p0 = b - (b - a) / l1 * d; p2 = b + (c - b) / l2 * d
        for k in range(n + 1):
            t = k / n
            out.append((1 - t) ** 2 * p0 + 2 * t * (1 - t) * b + t ** 2 * p2)
    out.append(pts[-1])
    return np.array(out)


def trapezoid(L, vmax, amax):
    ta = vmax / amax
    if amax * ta * ta > L:
        ta = math.sqrt(L / amax); vmax = amax * ta; tc = 0.0
    else:
        tc = (L - amax * ta * ta) / vmax
    T = 2 * ta + tc

    def s(t):
        t = min(max(t, 0.0), T)
        if t < ta: return 0.5 * amax * t * t
        if t < ta + tc: return 0.5 * amax * ta * ta + vmax * (t - ta)
        td = T - t
        return L - 0.5 * amax * td * td
    return T, s


def speed_profile(path, vmax, amax):
    """11/10 G3 U2b (pure): a speed profile along the dense path (N,3) that keeps BOTH the tangential and the normal (v^2 / R) acceleration
    <= amax / sqrt(2) (so the total <= amax): node speed <= sqrt(a_n R) at curves (R = circumradius of 3 neighbouring points), forward /
    backward passes for a_t. Returns (T, s(t)) like trapezoid()."""
    path = np.asarray(path, float); seg = np.linalg.norm(np.diff(path, axis=0), axis=1); keep = np.r_[True, seg > 1e-9]
    path = path[keep]; seg = np.linalg.norm(np.diff(path, axis=0), axis=1); n = len(path)
    if n < 2 or seg.sum() < 1e-6:
        return trapezoid(max(float(seg.sum()), 1e-4), vmax, amax)
    a_c = amax / math.sqrt(2.0); vl = np.full(n, float(vmax)); vl[0] = vl[-1] = 0.0
    for i in range(1, n - 1):
        a_, b_, c_ = path[i - 1], path[i], path[i + 1]
        ab, bc, ca = np.linalg.norm(b_ - a_), np.linalg.norm(c_ - b_), np.linalg.norm(a_ - c_)
        area2 = np.linalg.norm(np.cross(b_ - a_, c_ - a_))
        if area2 > 1e-12:
            vl[i] = min(vl[i], math.sqrt(a_c * (ab * bc * ca / (2.0 * area2))))
    v = vl.copy()
    for i in range(1, n):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_c * seg[i - 1]))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_c * seg[i]))
    cum = np.r_[0.0, np.cumsum(seg)]; t = np.r_[0.0, np.cumsum(2 * seg / np.maximum(v[:-1] + v[1:], 1e-6))]
    acc = (v[1:] ** 2 - v[:-1] ** 2) / (2 * np.maximum(seg, 1e-12)); T = float(t[-1])

    def s(tt, t=t, cum=cum, v=v, acc=acc):                             # constant acceleration inside each segment (no speed jumps at the nodes)
        tt = min(max(tt, 0.0), T); i = min(int(np.searchsorted(t, tt, side="right")) - 1, len(acc) - 1); tau = tt - t[i]
        return float(min(cum[i + 1], cum[i] + v[i] * tau + 0.5 * acc[i] * tau * tau))
    return T, s


def rounded_path_curvature(pts, radii, n=14):
    """11/10 Q3 (pure): the same dense path as rounded_path(pts, radii, n) and, for every node, the curvature (1/m) of the rounded corner it lies on:
    the EXACT curvature of the quadratic Bezier B(t) = (1-t)^2 p0 + 2t(1-t) b + t^2 p2 at t = k/n, |B' x B''| / |B'|^3 (0 on straight lines and
    at the path ends). The corner is symmetric (both control legs d long), so its largest curvature is at t = 0.5 (a node for even n)."""
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0]]; kap = [0.0]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        d = min(radii[i], 0.5 * l1, 0.5 * l2)
        p0 = b - (b - a) / l1 * d; p2 = b + (c - b) / l2 * d
        dd = 2.0 * (p2 - 2.0 * b + p0)
        for k in range(n + 1):
            t = k / n
            out.append((1 - t) ** 2 * p0 + 2 * t * (1 - t) * b + t ** 2 * p2)
            d1 = 2.0 * (1 - t) * (b - p0) + 2.0 * t * (p2 - b); nd1 = float(np.linalg.norm(d1))
            kap.append(float(np.linalg.norm(np.cross(d1, dd))) / nd1 ** 3 if nd1 > 1e-12 else 0.0)
    out.append(pts[-1]); kap.append(0.0)
    return np.array(out), np.array(kap)


def corner_profile(path, kappa, vmax, amax):
    """11/10 Q3 free_corner_limit (pure): speed along the dense path (N,3) such that on every segment the TOTAL acceleration of the target,
    sqrt(a_t^2 + (v^2 kappa)^2), stays <= amax (no a / sqrt 2 split): kappa = the per-node curvature of rounded_path_curvature, a segment uses the
    larger of its two nodes (inside a symmetric Bezier the curvature is monotone between nodes) and its larger end speed; node speed
    <= sqrt(amax / kappa); a forward pass solves the accelerating segments, a backward pass the braking ones (the larger root of
    (x k)^2 + ((x - v0^2) / 2 ds)^2 = amax^2, x = v^2). Constant acceleration inside each segment, as speed_profile. Returns (T, s(t))."""
    path = np.asarray(path, float); kappa = np.asarray(kappa, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1); keep = np.r_[True, seg > 1e-9]
    path = path[keep]; kappa = kappa[keep]; seg = np.linalg.norm(np.diff(path, axis=0), axis=1); n = len(path)
    if n < 2 or seg.sum() < 1e-6:
        return trapezoid(max(float(seg.sum()), 1e-4), vmax, amax)
    ks = np.maximum(kappa[:-1], kappa[1:])                              # per segment
    kn = np.maximum(np.r_[ks, 0.0], np.r_[0.0, ks])                     # per node: the larger of its two segments
    vl = np.minimum(float(vmax), np.sqrt(amax / np.maximum(kn, 1e-12))); vl[0] = vl[-1] = 0.0
    if n == 2:                                                          # W2: a straight line has no corner; its only two nodes are the ends (speed 0),
        return trapezoid(float(seg.sum()), vmax, amax)                  # which gave speed 0 everywhere (T ~ 3.5e5 s)

    def x_max(x0, k, ds):                                              # largest x = v_end^2 with (x k)^2 + ((x - x0) / 2ds)^2 <= amax^2
        A = k * k + 1.0 / (4 * ds * ds); B = -2.0 * x0 / (4 * ds * ds); C = x0 * x0 / (4 * ds * ds) - amax * amax
        disc = B * B - 4 * A * C
        return max(x0, (-B + math.sqrt(max(disc, 0.0))) / (2 * A))
    x = vl ** 2
    for i in range(n - 1):
        x[i + 1] = min(x[i + 1], x_max(x[i], ks[i], seg[i]))
    for i in range(n - 2, -1, -1):
        x[i] = min(x[i], x_max(x[i + 1], ks[i], seg[i]))
    v = np.sqrt(np.maximum(x, 0.0))
    cum = np.r_[0.0, np.cumsum(seg)]; t = np.r_[0.0, np.cumsum(2 * seg / np.maximum(v[:-1] + v[1:], 1e-6))]
    acc = (v[1:] ** 2 - v[:-1] ** 2) / (2 * np.maximum(seg, 1e-12)); T = float(t[-1])

    def s(tt, t=t, cum=cum, v=v, acc=acc):
        tt = min(max(tt, 0.0), T); i = min(int(np.searchsorted(t, tt, side="right")) - 1, len(acc) - 1); tau = tt - t[i]
        return float(min(cum[i + 1], cum[i] + v[i] * tau + 0.5 * acc[i] * tau * tau))
    return T, s


MERGE_TOL_M = 0.002          # W2 (Lin 11/16 "only fast, no switch"): consecutive leg points closer than this are one point
STRAIGHT_STEP_M = 0.01       # W2: corner_profile gets a node at least every this far on the straight parts


def rounded_path_dense(pts, radii, n=14, step=STRAIGHT_STEP_M):
    """W2 (pure): the same path as rounded_path(pts, radii, n) (same corners, same lines) and its per-node curvature as rounded_path_curvature, but
    every straight part split into pieces <= step long (curvature 0 at the added nodes). corner_profile keeps one constant acceleration per
    segment: one long straight segment from rest to a corner, or from a corner to rest, was crossed at half the speed it could reach (a 0.4 m
    line into view A took ~0.8 s where the trapezoid takes ~0.45 s). Returns (path (N,3), kappa (N,))."""
    path, kap = rounded_path_curvature(pts, radii, n)
    out, ko = [path[0]], [kap[0]]
    for i in range(1, len(path)):
        a, b = path[i - 1], path[i]; l = float(np.linalg.norm(b - a))
        if kap[i - 1] == 0.0 or kap[i] == 0.0 or l > 2.5 * step:      # a straight piece: a path end, or between two corners (Bezier steps are short)
            m = int(math.ceil(l / step))
            for j in range(1, m):
                out.append(a + (b - a) * (j / m)); ko.append(0.0)
        out.append(b); ko.append(kap[i])
    return np.array(out), np.array(ko)


def merge_close_points(pts, radii=None, tol=MERGE_TOL_M):
    """W2 (pure): the leg's corner points with every near-duplicate removed. pts[0] (the IK target now) and pts[-1] (the leg's end) are kept exactly;
    an interior point closer than tol to the last kept point is dropped, and interior points closer than tol to the end are dropped. radii (one per
    point, as fly passes them to rounded_path) follow their points. A point 0.01-1 mm from its neighbour made a corner of that size: its curvature
    capped the speed of the whole next segment (rescan_view 13 s / > 15 s for 0.26 m). Returns (pts, radii) as lists."""
    pts = [np.asarray(p, float) for p in pts]
    radii = [0.0] * len(pts) if radii is None else [float(r) for r in radii]
    if len(pts) <= 2:
        return pts, radii
    kp, kr = [pts[0]], [radii[0]]
    for p, r in zip(pts[1:-1], radii[1:-1]):
        if float(np.linalg.norm(p - kp[-1])) >= tol:
            kp.append(p); kr.append(r)
    while len(kp) > 1 and float(np.linalg.norm(pts[-1] - kp[-1])) < tol:
        kp.pop(); kr.pop()
    return kp + [pts[-1]], kr + [radii[-1]]


def leg_profile(p0, pts, radii, carrying=False, vmax=None, amax=None, P_=None):
    """W2 (pure; fly's path and speed, also used by the offline replay): the leg p0 -> pts with corner radii (one per pts entry), near-duplicate
    points merged (merge_close_points), then the speed profile fly has always used: carrying + corner_limit -> speed_profile; empty hand, no vmax /
    amax, free_corner_limit -> corner_profile; else trapezoid. A leg that is a straight line after the merge (2 points) is a trapezoid in every case.
    s(t) never passes the path's end (a leg shorter than 0.1 mm runs the 0.1 mm trapezoid; its carrot used to be pushed up to 0.1 mm past the end).
    Returns dict(path, seg, cum, L, T, s, v, a, pts)."""
    P_ = P if P_ is None else P_
    pl, rl = merge_close_points([p0] + [np.asarray(p, float) for p in pts], [0.0] + list(radii) + [0.0])
    path = rounded_path(pl, rl)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); L = float(cum[-1])
    v, a = (P_["v_carry"], P_["a_carry"]) if carrying else (P_["v_free"], P_["a_free"])
    v, a = vmax or v, amax or a
    if len(pl) == 2:
        T, s = trapezoid(max(L, 1e-4), v, a)
    elif carrying and P_.get("corner_limit"):                           # 11/10 G3 U2b: slow through the corners (normal acceleration <= a)
        T, s = speed_profile(path, v, a)
    elif not carrying and vmax is None and amax is None and P_.get("free_corner_limit"):   # 11/10 Q3: empty-hand fast legs: total acceleration
        path, kap_ = rounded_path_dense(pl, rl)                                           # <= a_free_corner, Bezier curvature; W2: the same path
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); L = float(cum[-1])   # with nodes on its lines
        T, s = corner_profile(path, kap_, v, P_.get("a_free_corner", 4.0))
    else:
        T, s = trapezoid(max(L, 1e-4), v, a)
    return dict(path=path, seg=seg, cum=cum, L=L, T=T, s=(lambda t, s0=s, L=L: min(max(s0(t), 0.0), L)), v=v, a=a, pts=pl)


def scaled_ik_cap(ik_cap, vlims, margin=0.95):
    """11/10 G3 (pure): the follower moves at most MAX_JOINT_DELTA_PER_STEP * k per update and an update is k / 60 s of sim, so its joint speed is
    at most 60 * cap rad/s whatever k is. Cap it so that this is <= the slowest arm joint's limit (x margin)."""
    if vlims is None or not len(vlims):
        return ik_cap
    return min(float(ik_cap), margin * float(np.min(vlims)) / 60.0)


def _joint_vel_limits():
    """rad/s of the 6 arm joints from USD physxJoint:maxJointVelocity (deg/s), in articulation dof order (as lab/sort_parts.joint_vel_limits)."""
    import omni.usd
    from pxr import Usd
    art = builtins._arm310d_ik_follow_controller_registry["instance"]._art; names = list(art.dof_names)[:6]
    st = omni.usd.get_context().get_stage(); lim = {}
    for p_ in Usd.PrimRange(st.GetPrimAtPath("/World/ArmWithHandOnly")):
        a_ = p_.GetAttribute("physxJoint:maxJointVelocity")
        if a_ and a_.HasAuthoredValue() and p_.GetName() in names:
            lim[p_.GetName()] = float(a_.Get()) * math.pi / 180.0
    return np.array([lim[n] for n in names]) if len(lim) == 6 else None


class _StepPose:
    """0b-B11: the follower's TCP / hand poses = FK of the reported arm joint angles (arm_pose.read_q -> arm_pose.tcp / hand); the fixed
    hand->TCP offset was read once at start by arm_pose.load_static_from_stage. No PhysX link-transform / fabric TCP read here any more."""
    def __init__(self, inst):
        self.inst = inst

    def hand(self):
        p, q = arm_pose.hand(arm_pose.read_q()); return np.asarray(p, float), np.asarray(q, float)

    def tcp(self):
        p, q = arm_pose.tcp(arm_pose.read_q()); return np.asarray(p, float), np.asarray(q, float)


def _qmul(a, b):          # wxyz
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qrot(q, v):
    return _qmul(_qmul(q, np.r_[0.0, v]), _qconj(q))[1:]


GRIP_DEG_RANGE = (0.0, 47.0)    # T1: the gripper's travel (features/motion/gripper_controller.py DEG_MIN / DEG_MAX; pick.py GRIPPER_CLOSE_DEG 47)


def clamp_grip_deg(deg, rng=GRIP_DEG_RANGE):
    """T1 (pure; G0 11/17: 5 x ValueError "target -0.008 deg outside gripper travel"): a gripper command inside the travel. close_once's first command
    max(finger now, predicted contact - close_pre_deg) went below 0 when the finger rested on its open stop (it reads -0.0007 .. -0.013 deg there:
    the joint sits a hair past its 0 limit) and the predicted contact was under close_pre_deg (a wide part). 0 is "fully open", what was meant."""
    return min(max(float(deg), rng[0]), rng[1])


def stuck_window(rows, cfg):
    """R12 T3 (pure): rows = this leg's tcp_log rows so far (t, TCP xyz, target xyz, ..., scale at [10]); cfg = P["stuck_detect"]. True when the last
    cfg["window_s"] seconds are 'stuck': mean scale <= scale_mean, every lag TCP-target >= lag_mm, the target's net move < carrot_mm. Offline on G0 + 021409
    (outputs/tests/20261117_weisung_fix/R12/T3/t3_window.py): both G0 stuck legs fire 0.65 / 0.85 s after the stall began; 0 of 105 normal armed legs."""
    if not cfg or not rows or rows[-1][0] - rows[0][0] < cfg["window_s"] - 1e-9:
        return False
    win = [r for r in rows if r[0] >= rows[-1][0] - cfg["window_s"] + 1e-9]
    sc = [r[10] if r[10] is not None else 1.0 for r in win]
    return (sum(sc) / len(sc) <= cfg["scale_mean"] and min(1000.0 * math.dist(r[1:4], r[4:7]) for r in win) >= cfg["lag_mm"]
            and 1000.0 * math.dist(win[0][4:7], win[-1][4:7]) < cfg["carrot_mm"])


def carrot_scale(lag, rlag, el, er, P_):
    """ISSUE-002 (pure; the formula fly / _fly_step have always used, moved here unchanged so the offline replay runs it): the carrot's time
    scale 0..1 from the TCP-to-target lag (m) and the orientation lag (deg), with the per-update allowances el (m) / er (deg). 0 = the carrot
    waits (lag >= lag_hi + el or rlag >= rot_hi + er)."""
    return max(0.0, min(1.0, (P_["lag_hi"] + el - lag) / (P_["lag_hi"] - P_["lag_lo"]), (P_["rot_hi"] + er - rlag) / (P_["rot_hi"] - P_["rot_lo"])))


def lag_allowance(v, spf, rot_speed, carrying, carry_lag_strict, label):
    """R5 (pure; fly and _fly_step share it): the per-update lag allowances (el m, er deg) for carrot_scale. The carrot moves spf sim frames per
    update, so normally allow that much more lag (0 when spf = 1). 0 / 0 when something is held and carry_lag_strict (11/10 G3 U2c), and on an
    empty-hand descent onto the pile (label's last part "to_pre_grasp"): there the arm lagged 57 mm, the allowance kept the carrot at full speed,
    the carrot stopped first and the arm coasted 78 mm past the end into the pile (140009, grasp 10)."""
    if carrying and carry_lag_strict:
        return 0.0, 0.0
    if not carrying and str(label).split(":")[-1] == "to_pre_grasp":
        return 0.0, 0.0
    return v * (spf - 1) / 60.0, math.degrees(rot_speed) * (spf - 1) / 60.0


def stuck_armed(label, cfg):
    """R12 T3: the detector runs only on the legs named in cfg["legs"] (by the label's last part, e.g. "k3:to_pre_grasp" -> "to_pre_grasp")."""
    return bool(cfg) and str(label).split(":")[-1] in tuple(cfg.get("legs", ()))


def _quat_angle(a, b):
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))))


def return_turn_plan(a1, a3, T, rot_speed):
    """W9 (pure; Lin 11/16: on the way back from a place the wrist first turns back to its view-A angle, keeps it, and turns to the grasp angle
    just before the pre-grasp point, done on arrival). a1 = turn to q_via, a3 = turn q_via -> the end (rad); T = the leg time (s). Each turn needs
    a / rot_speed seconds; the leg becomes max(T, both needs) long; what is left over is split in three (a bit more time for each turn, the rest
    held at q_via). Returns (T leg, w1, w3): the first turn takes the first w1 of the leg time, the last turn the last w3, q_via is held between."""
    n1, n3 = a1 / rot_speed, a3 / rot_speed
    T2 = max(float(T), n1 + n3)
    if T2 <= 1e-9:
        return T2, 0.5, 0.5
    spare = (T2 - n1 - n3) / 3.0
    return T2, (n1 + spare) / T2, (n3 + spare) / T2


def entry_time(path, cum, s, T, box):
    """W9c (pure): the carrot time at which the leg's path first enters box = ((x0, y0), (x1, y1)) in xy (the source basket's inner box seen from
    above); None when it never does or starts inside. path / cum = the dense path and its arc length, s(t) = the leg's speed profile on [0, T]."""
    (x0, y0), (x1, y1) = box
    inside = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    if inside(path[0]):
        return None
    i = next((j for j in range(1, len(path)) if inside(path[j])), None)
    if i is None:
        return None
    lo_, hi_ = 0.0, 1.0                                                  # the crossing inside segment i-1 -> i
    for _ in range(40):
        m = 0.5 * (lo_ + hi_)
        if inside(path[i - 1] + m * (path[i] - path[i - 1])):
            hi_ = m
        else:
            lo_ = m
    s_e = float(cum[i - 1] + hi_ * (cum[i] - cum[i - 1]))
    a, b = 0.0, float(T)                                                  # s is non-decreasing in t
    for _ in range(60):
        m = 0.5 * (a + b)
        if s(m) >= s_e:
            b = m
        else:
            a = m
    return b


def entry_turn_plan(a1, a3, T, rot_speed, t_enter, early=0.8):
    """W9c (pure; Lin 11/16 "between the place and being back over the basket, turn it straight"): turn 1 (a1 rad, to q_via) must be done BEFORE the
    carrot enters the basket's xy box at t_enter, turn 2 (a3, to the grasp angle) happens over the basket and ends on arrival; each needs
    a / rot_speed s. Before the entry the leg is slowed only if turn 1 needs longer than the time to the entry (then the part before the entry runs
    slower), the same for turn 2 after it. Turn 1 ends at max(its need, early x the entry time), turn 2 starts at the end minus max(its need,
    early x the time after the entry): a little margin for the hand's own turning lag. Returns dict(T, te, w1, w3, k_pre, k_post): the new leg
    time, the new entry time, the time fractions of turn 1 / turn 2 (three_phase_slerp) and the old-time-per-new-time factors before / after the
    entry (1 = not slowed); old time tau(t) = t k_pre before te, t_enter + (t - te) k_post after."""
    n1, n3 = a1 / rot_speed, a3 / rot_speed
    te = min(max(float(t_enter), 0.0), float(T)); post = float(T) - te
    te2 = max(te, n1); post2 = max(post, n3); T2 = te2 + post2
    t1 = min(te2, max(n1, early * te2)); t3 = min(post2, max(n3, early * post2))
    return dict(T=T2, te=te2, w1=t1 / T2 if T2 > 1e-12 else 0.5, w3=t3 / T2 if T2 > 1e-12 else 0.5,
                k_pre=te / te2 if te2 > 1e-12 else 1.0, k_post=post / post2 if post2 > 1e-12 else 1.0)


def three_phase_slerp(q0, q_via, q1, ft, w1, w3, slerp):
    """W9 (pure): the orientation at time fraction ft (0..1) of a leg planned by return_turn_plan: q0 -> q_via (short arc) over [0, w1], q_via
    held, q_via -> q1 (short arc) over [1 - w3, 1]."""
    ft = min(max(float(ft), 0.0), 1.0)
    if ft <= w1:
        return slerp(q0, q_via, ft / w1) if w1 > 1e-12 else list(q_via)
    if ft < 1.0 - w3:
        return list(q_via)
    return slerp(q_via, q1, (ft - (1.0 - w3)) / w3) if w3 > 1e-12 else list(q1)


def load_arm_pose():
    """0b-B11: the ONE copy of features/motion/arm_pose.py for the whole project (it holds module state: _S, _stage_loaded). pick.py gets it by name
    `arm_pose` (load_picker_class); live_pick / ik_controller must take this same object, not exec their own."""
    p = os.path.join(ROOT, "features", "motion", "arm_pose.py"); m = types.ModuleType("arm_pose"); m.__file__ = p
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), m.__dict__)
    builtins._arm310d_arm_pose = m                                              # 0b-B12: the IK follower (ik_controller._on_update) takes this same copy from here
    return m


arm_pose = load_arm_pose()


def load_picker_class():
    p = os.path.join(ROOT, "features", "grasp", "pick.py"); g = dict(__file__=p, __name__="lab_pick_ns", NO_AUTORUN=True, arm_pose=arm_pose)      # NO_AUTORUN kept for older copies of pick.py
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g)
    return g["Picker"], g


Picker, _PK = load_picker_class()


def physics_steps_per_frame():
    """Physics steps (1/60 s each) the timeline advances per app frame: 1 with the default timeline (60 time codes/s);
    2 when time codes/s and /persistent/simulation/minFrameRate are both 30 (11/08: physics costs ~1.2 ms per step,
    rendering ~25-35 ms per frame, so 2 steps per frame brings sim time close to wall time)."""
    import carb, omni.timeline
    tc = omni.timeline.get_timeline_interface().get_time_codes_per_seconds()
    mfr = carb.settings.get_settings().get("/persistent/simulation/minFrameRate") or 60
    return max(1, int(round(60.0 * min(1.0 / tc, 1.0 / mfr))))


class FastPicker(Picker):
    def __init__(self):
        super().__init__()
        import omni.usd
        arm_pose.load_static_from_stage(omni.usd.get_context().get_stage())     # 0b-B11: base / hand->TCP / hand->camera fixed offsets, read once at start (2nd call is a no-op)
        self.f = 0                       # sim frames (60 per sim second)
        self.spf = physics_steps_per_frame()   # sim frames per app frame (1 = old behaviour)
        self.ev = []                     # (name, sim_s)
        self.tcp_log = []                # (sim_s, x, y, z, target x, y, z)
        self.cur_tgt = None
        self.retargets = 0
        self.watch = False                # report-only: stage truth every 3 frames (debug)
        self.watch_log = []
        self._wire_gripper_report()

    def _wire_gripper_report(self):
        """0b-B08: the gripper is read only through the report layer (gPO / gOBJ / gCU) and commanded through its gPR (0-255 counts):
        every gripper_set_angle_deg(deg) goes out as whole gPR counts and is echoed to the report layer."""
        self.rr = _PK["_module"](os.path.join(ROOT, "features", "motion", "robotiq_report.py"), "robotiq_report")
        self.rq = self.rr.KitFingerReader()
        _set_raw = self.grip["gripper_set_angle_deg"]
        def _set_gpr(deg):
            if deg < 0.0 or deg > self.rr.DEG_MAX:
                raise ValueError(f"target {deg} deg outside gripper travel [0.0, {self.rr.DEG_MAX}]")
            gpr = self.rr.deg_to_gpo(deg); self.rq.command_gpr(gpr)
            return _set_raw(self._gpr_deg(gpr))
        self.grip["gripper_set_angle_deg"] = _set_gpr

    def truth(self):
        """Report only: world positions of the test blocks (the original /World/object cube is skipped when it is removed)."""
        import omni.usd
        from pxr import UsdGeom
        from isaacsim.core.experimental.prims import RigidPrim
        st = omni.usd.get_context().get_stage(); out = {}
        tb = st.GetPrimAtPath("/World/TestBlocks")
        paths = [str(c.GetPath()) for c in tb.GetChildren() if c.IsA(UsdGeom.Gprim)] if tb.IsValid() else []
        ob = st.GetPrimAtPath("/World/object")
        if ob.IsValid() and ob.IsActive():
            paths.append("/World/object")
        for p in paths:
            pos, _ = self.oc["_cached_prim"](RigidPrim, p).get_world_poses(); out[p.split("/")[-1]] = [round(float(v), 4) for v in pos.numpy()[0]]
        return out

    def mark(self, name, **kw):
        self.ev.append(dict(name=name, sim_s=round(self.f / 60.0, 3), **kw))

    async def frames(self, n):
        import omni.kit.app
        app = omni.kit.app.get_app()
        for _ in range(-(-n // self.spf)):                    # n sim frames, spf of them per app frame
            await app.next_update_async(); self.f += self.spf
            if getattr(self, "dbg", None) is not None:
                self.dbg.sample(self.dbg_label)
            if self.watch and self.f % 3 == 0:
                self.watch_log.append((round(self.f / 60.0, 3), self.truth()))

    def _set_target(self, p, q):
        self.oc["_pose"]("/World/IKTarget", [float(v) for v in p], [float(v) for v in q])
        self.cur_tgt = np.asarray(p, float)

    async def fly(self, pts, q1, label, radii, carrying=False, retarget=None, on_frame=None, vmax=None, amax=None, q_via=None, via_box=None):
        """One continuous leg: IK target follows the rounded polyline pts (pts[0] = current target) with a trapezoid
        speed profile; orientation slerps to q1 along the path. Ends at rest at pts[-1] (carrot only)."""
        p0, q0 = self.oc["_pose"]("/World/IKTarget")
        lp_ = leg_profile(p0, pts, radii, carrying, vmax, amax)            # W2: near-duplicate points merged before the path is built
        path, seg, cum, L, T, s, v = lp_["path"], lp_["seg"], lp_["cum"], lp_["L"], lp_["T"], lp_["s"], lp_["v"]
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
        if ang / P["rot_speed"] > T:                         # rotation is the slow part: stretch the leg
            T2 = ang / P["rot_speed"]; k = T / T2; s0 = s; T = T2; s = lambda t, s0=s0, k=k: s0(t * k)
        self._leg_orient = lambda fp, ft, q0=q0, q1=q1: self.oc["_slerp"](q0, q1, fp)          # as before: the turn spread along the path
        self.last_turn_plan = None
        if q_via is not None:                                  # W9 (Lin 11/16): turn to q_via first, hold it, turn to q1 just before the end
            a1_, a3_ = _quat_angle(q0, q_via), _quat_angle(q_via, q1)
            te_ = entry_time(path, cum, s, T, via_box) if via_box is not None else None
            if te_ is None:                                    # no basket box / never enters it: turns by leg time (W9b)
                T3, w1, w3 = return_turn_plan(a1_, a3_, T, P["rot_speed"])
                if T3 > T:
                    k = T / T3; s1 = s; T = T3; s = lambda t, s1=s1, k=k: s1(t * k)
            else:                                              # W9c (Lin 11/16 22:3x): turn 1 done BEFORE the hand is over the basket
                pl_ = entry_turn_plan(a1_, a3_, T, P["rot_speed"], te_); w1, w3 = pl_["w1"], pl_["w3"]
                if pl_["T"] > T + 1e-9:                        # slower only on the part (before / after the entry) that needs it
                    s1 = s; s = lambda t, s1=s1, te=pl_["te"], t_e=te_, kp=pl_["k_pre"], kq=pl_["k_post"]: s1(t * kp if t <= te else t_e + (t - te) * kq)
                    T = pl_["T"]
                self.last_turn_plan = dict(pl_, t_enter_before=round(te_, 3), turn1_deg=round(math.degrees(a1_), 1), turn2_deg=round(math.degrees(a3_), 1))
            self._leg_orient = lambda fp, ft, q0=q0, q1=q1, qv=q_via, w1=w1, w3=w3: three_phase_slerp(q0, qv, q1, ft, w1, w3, self.oc["_slerp"])
        if P.get("step_follow"):                                   # 11/10 P5: F7b during this leg only (the loop below is not used then)
            return await self._fly_step(path, seg, cum, L, T, s, q0, q1, v, label, carrying, retarget, on_frame, p0)
        f0 = self.f; n_i = 0; tau = 0.0; scale = 1.0; held = 0
        i_st = len(self.tcp_log); arm_st = stuck_armed(label, P.get("stuck_detect"))   # R12 T3
        while True:
            tau += scale * self.spf / 60.0
            sv = s(tau); i = min(int(np.searchsorted(cum, sv, side="right")) - 1, len(seg) - 1)
            u = (sv - cum[i]) / max(seg[i], 1e-9)
            p = path[i] + u * (path[i + 1] - path[i])
            qt = self._leg_orient(min(1.0, sv / max(L, 1e-9)), min(1.0, tau / max(T, 1e-9)))
            self._set_target(p, qt)
            await self.frames(1)
            tp, tq = self.tcp()
            jr = self.joint_ratios()
            if on_frame is not None:
                on_frame()
            # the carrot waits for the arm: time advances only while the TCP is within lag_hi of the target
            lag = math.dist(tp, p); rlag = self.pm.quat_angle_deg(tq, qt)
            el, er = lag_allowance(v, self.spf, P["rot_speed"], carrying, P.get("carry_lag_strict"), label)   # the carrot moves spf sim frames per update (see lag_allowance)
            scale = carrot_scale(lag, rlag, el, er, P)
            if scale < 0.999: held += 1
            self.tcp_log.append((self.f / 60.0, *tp, *p, self.finger_deg(), round(self.pm.quat_angle_deg(qt, q1), 2), round(self.pm.quat_angle_deg(tq, q1), 2),   # 11/10: + turn to go
                                 round(scale, 3), held, *([round(float(x), 3) for x in jr] if jr is not None else [None] * 6)))   # 11/10 G1 U2a: scale, held, j1-j6 speed / limit
            if arm_st and not getattr(self, "abort_leg", None) and stuck_window(self.tcp_log[i_st:], P["stuck_detect"]):   # R12 T3: stuck in place
                self.abort_leg = dict(kind="stuck", leg=label, t_leg=round((self.f - f0) / 60.0, 2), lag_mm=round(1000.0 * math.dist(tp, p), 1))
            if getattr(self, "abort_leg", None):                               # 11/10 G2: a drop detected in the carry -> stop this leg here
                break
            if retarget is not None:                          # live correction of the END point (mm-level), blended along the rest of the path
                new = retarget(tp)
                if new is not None:
                    dxy = np.asarray(new[:2], float) - path[-1][:2]
                    if np.linalg.norm(dxy) > 0.0015:
                        w = np.clip((cum - sv) / max(L - sv, 1e-6), 0.0, 1.0)
                        path[:, :2] += 0.5 * dxy[None, :] * w[:, None]; self.retargets += 1
            if tau >= T:
                break
            if n_i == 0 and tau > 0.5:                        # watchdog: target moved but the arm did not follow
                n_i = 1
                if math.dist(tp, self.tcp_log[-min(len(self.tcp_log), -(-30 // self.spf))][1:4]) < 0.003 and math.dist(p, p0) > 0.05:   # 30 sim frames back
                    raise RuntimeError(f"arm not following IK target in {label}: tcp={list(tp)}, target={list(p)}")
            if self.f - f0 > 900:
                raise RuntimeError(f"leg {label} too slow (>15 s)")
        self.leg_held = held
        self.mark(label, leg_s=round((self.f - f0) / 60.0, 2), len_m=round(L, 3), held_frames=held)

    async def _fly_step(self, path, seg, cum, L, T, s, q0, q1, v, label, carrying, retarget, on_frame, p0):
        """11/10 P5 step_follow (R F7b, outputs/tests/20261110_R/r1_fly_f7.py swap_step_carrot): for this leg only, the follower's app-update
        subscription is replaced by one call of its _on_update per physics step (its per-update limits at k = 1), the carrot advances 1/60 s x scale
        per physics step (0b-B12: the follower's own TCP / hand / Jacobian are FK of the joint angles of that tick, nothing swapped for them; _StepPose.tcp()
        feeds the carrot's lag only). Per app frame as fly(): tcp_log, on_frame, abort_leg, retarget, watchdog.
        Restored in `finally` (also on exceptions): _steps_per_update, one app-update subscription, physics-step subscription removed."""
        import omni.kit.app
        from omni.physx import get_physx_interface
        inst = builtins._arm310d_ik_follow_controller_registry["instance"]; gl = inst._on_update.__globals__
        saved = dict(spu=gl["_steps_per_update"]); old_sub = None; sub = None      # 0b-B12: the follower reads TCP / hand / Jacobian from FK itself; only the step count is swapped
        tpose = _StepPose(inst)
        el, er = lag_allowance(v, self.spf, P["rot_speed"], carrying, P.get("carry_lag_strict"), label)     # as fly(): the same lag allowance
        st = dict(tau=0.0, scale=1.0, held=0, p=None, qt=None, sv=0.0, calls=0, err=None)
        fol0 = dict(running=inst._running, error_count=inst._error_count)                  # record only

        def carrot(tau):
            sv = s(tau); i = min(int(np.searchsorted(cum, sv, side="right")) - 1, len(seg) - 1)
            u = (sv - cum[i]) / max(seg[i], 1e-9)
            return path[i] + u * (path[i + 1] - path[i]), self._leg_orient(min(1.0, sv / max(L, 1e-9)), min(1.0, tau / max(T, 1e-9))), sv

        def scale_of(tp, tq, p, qt):
            lag = math.dist(tp, p); rlag = self.pm.quat_angle_deg(tq, qt)
            sc = carrot_scale(lag, rlag, el, er, P)
            return sc

        def cb(dt):
            try:
                if st["tau"] < T and not getattr(self, "abort_leg", None):
                    tp, tq = tpose.tcp(); st["scale"] = scale_of(tp, tq, st["p"], st["qt"])
                    if st["scale"] < 0.999: st["held"] += 1
                    st["tau"] = min(T, st["tau"] + st["scale"] / 60.0); st["p"], st["qt"], st["sv"] = carrot(st["tau"]); self._set_target(st["p"], st["qt"])
                inst._on_update(None); st["calls"] += 1
            except Exception as exc:
                st["err"] = f"{type(exc).__name__}: {exc}"
        try:
            st["p"], st["qt"], st["sv"] = carrot(0.0); self._set_target(st["p"], st["qt"])
            gl["_steps_per_update"] = lambda: 1
            old_sub = inst._sub; old_sub.unsubscribe(); inst._sub = None
            sub = get_physx_interface().subscribe_physics_step_events(cb)
            f0 = self.f; n_i = 0
            i_st = len(self.tcp_log); arm_st = stuck_armed(label, P.get("stuck_detect"))   # R12 T3
            while True:
                await self.frames(1)
                tp, tq = self.tcp()
                jr = self.joint_ratios()
                if on_frame is not None:
                    on_frame()
                p, qt = st["p"], st["qt"]
                self.tcp_log.append((self.f / 60.0, *tp, *p, self.finger_deg(), round(self.pm.quat_angle_deg(qt, q1), 2), round(self.pm.quat_angle_deg(tq, q1), 2),
                                     round(st["scale"], 3), st["held"], *([round(float(x), 3) for x in jr] if jr is not None else [None] * 6)))
                if arm_st and not getattr(self, "abort_leg", None) and stuck_window(self.tcp_log[i_st:], P["stuck_detect"]):   # R12 T3: as fly()
                    self.abort_leg = dict(kind="stuck", leg=label, t_leg=round((self.f - f0) / 60.0, 2), lag_mm=round(1000.0 * math.dist(tp, p), 1))
                if st["err"] is not None or not inst._running:
                    raise RuntimeError(f"step_follow in {label}: {st['err'] or 'follower stopped'}; follower last error: {str(inst._last_error)[-300:]}")
                if getattr(self, "abort_leg", None):
                    break
                if retarget is not None:
                    new = retarget(tp)
                    if new is not None:
                        dxy = np.asarray(new[:2], float) - path[-1][:2]
                        if np.linalg.norm(dxy) > 0.0015:
                            w = np.clip((cum - st["sv"]) / max(L - st["sv"], 1e-6), 0.0, 1.0)
                            path[:, :2] += 0.5 * dxy[None, :] * w[:, None]; self.retargets += 1
                if st["tau"] >= T:
                    break
                if n_i == 0 and st["tau"] > 0.5:
                    n_i = 1
                    if math.dist(tp, self.tcp_log[-min(len(self.tcp_log), -(-30 // self.spf))][1:4]) < 0.003 and math.dist(p, p0) > 0.05:
                        raise RuntimeError(f"arm not following IK target in {label}: tcp={list(tp)}, target={list(p)}")
                if self.f - f0 > 900:
                    raise RuntimeError(f"leg {label} too slow (>15 s)")
        finally:
            if sub is not None:
                sub.unsubscribe()
            gl["_steps_per_update"] = saved["spu"]
            if old_sub is not None and inst._running:
                inst._sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(inst._on_update, name="arm310d_ik_follow_controller_update")
        self.leg_held = st["held"]
        self.mark(label, leg_s=round((self.f - f0) / 60.0, 2), len_m=round(L, 3), held_frames=st["held"], step_follow_calls=st["calls"],
                  follower_before=fol0, follower_after=dict(running=inst._running, error_count=inst._error_count))

    def joint_ratios(self):
        """11/10 G1 U2a: |joint speed| / limit of the 6 arm joints (None if unavailable)."""
        try:
            if getattr(self, "_jvlim", None) is None:
                self._jvlim = _joint_vel_limits()
            if self._jvlim is None:
                return None
            art = builtins._arm310d_ik_follow_controller_registry["instance"]._art
            return np.abs(art.get_dof_velocities().numpy()[0][:6]) / self._jvlim
        except Exception:
            return None

    async def arrive(self, xyz, tol=0.003, max_frames=150, q=None):
        n = 0
        while n < max_frames:
            p, tq = self.tcp()
            if math.dist(p, xyz) <= tol and (q is None or self.pm.quat_angle_deg(tq, q) <= 2.0):
                break
            await self.frames(1); n += 1
        return n

    # -------------------------------------------------------------- gripper
    # 0b-B08: gripper reads = the report layer only (features/motion/robotiq_report.py). Opening = gPO (0-255 counts, 47 deg = 255),
    # object detected = gOBJ == 2 (the finger is held back by the object while closing), command = gPR.
    def gripper_report(self):
        """One report-layer reading (gPO, gOBJ, gCU, gPR) for this sim frame."""
        return self.rq.step(self.f / 60.0)

    def finger_deg(self):
        """Gripper opening in degrees = report-layer gPO x 47 / 255 (1 count = 0.18 deg)."""
        return self.rr.gpo_to_deg(self.gripper_report().gPO)

    def finger_deg_last(self):
        """S2a (read wiring only): the LAST gripper report's opening in degrees (gPO x 47 / 255) WITHOUT stepping the report layer (no new reading, no
        gOBJ / drop-flag side effect). Before the very first report of this picker there is nothing to protect (no command yet, gOBJ 0), so that one
        reading is taken here. For the wrist-camera finger mask (Live.finger_deg_fn)."""
        rep = getattr(self.rq.core, "_last", None)
        if rep is None:
            rep = self.gripper_report()
        return self.rr.gpo_to_deg(rep.gPO)

    def _gpr_deg(self, gpr):
        """gPR counts -> the degrees actually commanded (never above the travel)."""
        return min(self.rr.DEG_MAX, self.rr.gpo_to_deg(gpr))

    def _q_deg(self, deg):
        """A degree command rounded to whole gPR counts (what the gripper really receives)."""
        return self._gpr_deg(self.rr.deg_to_gpo(deg))

    async def close_once(self, width_mm):
        """Jump to (predicted contact - close_pre_deg), then ramp the command continuously (no settle waits) until the
        report layer says an object is detected (gOBJ == 2: the finger lags the command by contact_lag_deg); then command
        contact + squeeze_deg and hold. Contact = the gPO of that frame."""
        theta_c = self.planner.open_deg_for_gap(width_mm / 1000.0)
        cmd = clamp_grip_deg(max(self.finger_deg(), theta_c - P["close_pre_deg"]))   # T1: a finger resting on its open stop reads ~ -0.01 deg
        self.grip["gripper_set_angle_deg"](cmd)
        n = 0
        for _ in range(-(-12 // self.spf)):                   # arrive at the pre-contact angle
            await self.frames(1); n += 1
            if abs(self.finger_deg() - cmd) < 0.5: break
        contact = None
        while cmd < _PK["GRIPPER_CLOSE_DEG"] and n < 80:
            cmd = min(_PK["GRIPPER_CLOSE_DEG"], cmd + P["close_ramp_deg_per_frame"] * self.spf)
            self.grip["gripper_set_angle_deg"](cmd); await self.frames(1); n += 1
            rep = self.gripper_report()
            if rep.gOBJ == 2:
                contact = self.rr.gpo_to_deg(rep.gPO); break
        if contact is not None:
            cmd = self._q_deg(clamp_grip_deg(min(_PK["GRIPPER_CLOSE_DEG"], contact + P["squeeze_deg"])))
            self.grip["gripper_set_angle_deg"](cmd)
            for _ in range(-(-12 // self.spf)):                  # stay put while the pads squeeze: a slightly misaligned object turns flat between them
                await self.frames(1); n += 1
        a = self.finger_deg()
        cmd = self._q_deg(cmd)                                   # what the gripper really received (whole gPR counts)
        self.hold_cmd = cmd
        lag = cmd - a
        return dict(theta_contact_pred=round(theta_c, 2), contact_deg=None if contact is None else round(contact, 2),
                    cmd_deg=round(cmd, 2), achieved_deg=round(a, 2), lag_deg=round(lag, 2), frames=n,
                    holding=bool(contact is not None and lag >= P["min_lag_deg"]))

    def gap_mm_for_deg(self, deg):
        """Pad gap (mm) at a finger angle: the planner's GAP_CURVE read the other way round."""
        pts = sorted(self.planner.GAP_CURVE)
        return float(np.interp(deg, [p[0] for p in pts], [p[1] for p in pts]))

    def short_side_mm(self, obj):
        fp = self.planner.footprint(obj)
        return 2000.0 * fp[2] if fp[0] == "circle" else 1000.0 * min(fp[2])

    def grip_firm(self):
        """(achieved deg, lag deg): the finger is held back by the object by `lag` degrees while the command pushes = a firm grip."""
        a = self.finger_deg(); return a, self.hold_cmd - a

    async def squeeze_more(self, extra):
        self.hold_cmd = self._q_deg(min(_PK["GRIPPER_CLOSE_DEG"], self.hold_cmd + extra))
        self.grip["gripper_set_angle_deg"](self.hold_cmd)
        await self.frames(8)
        return self.grip_firm()

    @staticmethod
    def _rot(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def block_in_hand_mm(self, gt_name):
        """Report only: where the released block is, in the TCP frame (mm). Constant while the hand moves = still stuck to the hand."""
        gp = self.truth().get(gt_name); tp, tq = self.tcp()
        return None if gp is None else [round(1000 * float(v), 1) for v in self._rot(tq).T @ (np.asarray(gp) - np.asarray(tp))]

    async def release(self, gt_name=None, max_frames=45, open_deg=0.0):
        """Open fully (or to open_deg, 11/09 option) and WAIT until the opening (report-layer gPO) is open and still, recording a trace for the report.
        0b-B08: only gPO is looked at (no follower joints). Still = gPO changed <= 1 count for 3 frames in a row; open = gPO within 2 deg of open_deg (0 = fully open)."""
        self.grip["gripper_set_angle_deg"](open_deg); n = 0; trace = []; stable = 0; prev = None
        open_gpo = self.rr.deg_to_gpo(max(open_deg, 0.0) + 2.0)
        while n < max_frames:
            await self.frames(1); n += 1
            g = self.gripper_report().gPO
            trace.append(dict(n=n, dofs=[round(self.rr.gpo_to_deg(g), 2)], block_in_hand_mm=self.block_in_hand_mm(gt_name) if (gt_name and n % 3 == 0) else None))
            moving = prev is None or abs(g - prev) > 1
            stable = 0 if moving else stable + 1; prev = g
            if n >= 6 and stable >= 3 and g <= open_gpo:
                break
        return dict(frames=n, dofs_end=[round(self.rr.gpo_to_deg(g), 2)], trace=[t for t in trace if t["block_in_hand_mm"] is not None])

    async def open_to(self, deg, thresh=3.0, max_frames=30):
        self.grip["gripper_set_angle_deg"](deg); n = 0
        while n < max_frames:
            await self.frames(1); n += 1
            if n >= 4 and self.finger_deg() <= deg + thresh:
                break
        return n

    # -------------------------------------------------------------- planning
    def basket_cells(self, bmin, bmax, base_xy):
        nx, ny = P["grid"]; m = P["wall_margin"]
        x0, x1, y0, y1 = bmin[0] + m, bmax[0] - m, bmin[1] + m, bmax[1] - m
        cells = [[x0 + (x1 - x0) * (i + .5) / nx, y0 + (y1 - y0) * (j + .5) / ny] for i in range(nx) for j in range(ny)]
        return sorted(cells, key=lambda c: math.dist(c, base_xy))
