"""features/sort/sort_parts.py -- layout(seed, count) and sort() for the three-part lab cell (S0, 2026-11-09; simulation only).

Loaded by lab/api2.py into the lab namespace (FastPicker, LivePicker, Live, P ... already defined there), always from disk.

layout(seed, count)  (test preparation, session layer only, never saved)
  * class counts as reference/smart_picking_v1 layout_gen.class_counts: 8 = 3/3/2, the class with 2 = CLASSES[seed % 3];
    finishes count//2 black, the rest galvanized, shuffled
  * every part UPRIGHT (stable pose 0, the pose the single-pick tests used); turn about the vertical uniform 0-360 deg
  * centre = a reachable cell of scenes/area.json +- 10 mm; top-view outlines (parts/stable_pose_geometry.json, pose 0 convex hull)
    >= 30 mm apart and inside area.json basket_inner (already 50 mm inside the basket walls); rng = default_rng([seed, count, attempt])
  * the part outlines are used ONLY to place the test parts, never by the arm's decisions (D5)
  * dropped 5 mm above the basket floor with the timeline playing (edit target = session layer first, so the picture follows PhysX)
sort()
  * one cycle = baseline LivePicker.run_live(cls, max_picks=1) with home = view A: at view A scan + decide -> grasp -> the bin of
    the class -> back to view A (D7). Classes in a fixed order; a class ends after 2 cycles in a row without a part in the bin
    (or at once when nothing of it is tracked). Ends when every class has ended.
  * grasp settings of the 11/09 single picks (outputs/tests/20261108_single_pick/run_pick.py, ported here because outputs/ is not in git)
  * result.json: picks[] in the structure tools/check_acceptance.py reads; physical (PhysX truth, report only) and system columns apart
"""
import asyncio, builtins, datetime, json, math, os, time, traceback
import numpy as np

SORT_VERSION = "2026-11-09 S0"
SROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__") or __file__)), "..", ".."))
CLASSES = ("flange_round", "bracket_mid", "bracket_end")
BINS = {"flange_round": "/World/Bins/red", "bracket_mid": "/World/Bins/blue", "bracket_end": "/World/Bins/yellow"}
PARTS = "/World/Parts"
ORIGINAL_PARTS = [f"{c}_{f}" for c in CLASSES for f in ("galvanized", "black")]      # the 6 prims of scenes/layers/parts_demo.usda
FLOOR_Z = 0.6047                     # source basket floor (perception/config.json table_z_m, 11/08)
DROP_DZ = 0.005                      # lowest point this far above the floor before the drop
GAP, CELL_JITTER, TRIES, PLACE_ATTEMPTS = 0.03, 0.01, 1500, 200
# FIX-1 (Lin 11/26 A+B): layout() must not block the Kit main thread, and a count that cannot stand upright is poured as a pile.
# fill = sum of the pose-0 outlines grown by GAP/2 / basket_inner area (tests/test_layout_feasibility.py). Measured 11/26: 8 parts ~0.43,
# 26 parts ~1.38. 0.55 = estimate (random sequential packing of discs jams at ~0.547); above it upright sampling is not even tried.
UPRIGHT_FILL_MAX = 0.55
PLAN_YIELD_EVERY = 50              # upright sampling tries between two awaits of one Kit frame (lab/pile_layout YIELD_EVERY style)
PLAN_WALL_S = 60.0                   # upright sampling wall clock limit -> TimeoutError (no silent minutes-long hang)
# ISSUE-001c (11/25): ONE settings dict for sort(). The 13 layered dicts (P_SET, P_EXTRA, SPEED, STAGE3, Q4, PICK_RULES, C2_RULES,
# TUBE_RULES, CORNER290, WIDTH, REACH, INTEGRATED(=CLOUD), R13) are merged here with their key names and the values G1 ran with
# (tests/baselines/p_g1_settings.json = P_G1; tests/test_config_single_source.py compares key by key). apply_config() writes it into P.
# Value history (who / when) of each key: git log -p features/sort/sort_parts.py before ISSUE-001c.
DEFAULT_CONFIG = dict(
    # -- was P_SET: grasp settings of the 11/09 single picks (outputs/tests/20261109_post_archive_pick/run_110413/result.json)
    transit_z=0.80, floor_z=0.6052, max_relocations=0,
    # -- was P_EXTRA: straight into P
    v_carry=1.0, a_carry=4.0, tug_a=1.2,                                 # W15 (Lin 11/17): a_carry 1.2 -> 4.0; tug / back_down keep 1.2
    place_outline=True, place_rank="rows", place_yaw_offsets=(0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0, -90.0),
    place_map_res_m=0.005,
    place_wrist_guard=True, place_gap_tiers=(0.008, 0.003), place_release_open="grasp", place_wall_m=0.02,
    place_release_margin_m=0.005, width_check="neighbor",
    outline_diag=True, grasp_arrive_s=1.0, grasp_height_tol_m=0.005,
    save_tcp_log=True,
    rotate_before_descent=True, approach=dict(pre_above_m=0.06, v=0.12, a=0.6, lift_m=0.03,   # v / a: lift_slow, extract (a -> approach_a below)
                                              descent_v=1.0, descent_a=8.0,             # W15 (Lin 11/17): to_grasp at task-07's top level (empty hand)
                                              place_v=1.0, place_a=4.0),                # W15: carry_to_place at task-07's top level (carrying)
    fold_yaw=True, save_map_snapshot=True,
    drop_detect_counts=14, drop_window_s=0.2,    # 0b-B09: backup signal in report-layer counts (14 = about 2.5 deg); the main signal (gOBJ 2 -> 3) goes with it
    corner_limit=False, carry_lag_strict=False, j1_slow_ratio=None, ik_cap_scale=False,   # 11/10 P5: G3 four off
    step_follow=True,                                                    # 11/10 P5 (Lin P4 A): F7b during fly() (fast_pick default False)
    squeeze_deg=9.5,                                                     # 11/11 Lin; fast_pick default 5.0 unchanged
    MAX_ATTEMPTS=6,                                                      # R1b / DECISIONS #14(c), #17(b): 3 attempts round 1 + 3 attempts round 2, then gave_up
    floor_filter_m=0.003, floor_filter_classes=("bracket_mid", "bracket_end"),
    abort_up_trapezoid=True,                                             # 11/11 1e: live_pick abort_up leg as a trapezoid
    # -- was SPEED (11/10 speed A / B / C / D, Q1)
    steps_per_frame=3, final_checks_max=2,                               # sort always shares one Live
    chain_same_class=True,                                               # run_live(cls, max_picks=view-A count): same class one after another
    queue="distance",                                                    # 11/10 Q1: one queue over every class, nearest the arm base first (None = class loop)
    # -- was STAGE3 (11/10 Q3, on since 11/11): off = no key in P
    free_corner_limit=True, a_free_corner=8.0,
    short_leg_a=True, approach_a=1.2, leave_slow_a=2.0,                  # short legs: approach a 0.6 -> 1.2, leave_slow 1.0 -> 2.0
    report_defer=True,                                                   # timing of run_live's bookkeeping only (record)
    # -- was Q4 (11/11): flange_round closing axis along grasp -> place / smallest wrist turn
    round_yaw_along_carry=True, round_no_wrist_turn=True,
    # -- was PICK_RULES + C2_RULES + TUBE_RULES (11/11 1e): recorded as settings["pick_rules"]
    pick_wall_check=True, tilt_grasp=True,
    tilt_keep=True, plate_raise_end=True, viewa_all_pts=True, truth_quat=True,
    vertical_tube_rule=True, mid_tube_m1=True,
    # -- was CORNER290 (11/12 seed 290, Lin "O2 + O1"): off = keep080 False / carry_sag_m None
    keep080=True, carry_sag_m=0.0126,
    # -- was WIDTH (11/12 W1): tube centre / width from the 0.5-99.5 percentiles of the view-A top layer; None = 2-98
    tube_width_pct=0.5,
    # -- was REACH (11/11 R5 step 2 (c)): view-A reach table, default off (Lin decides)
    reach_table=False,
    # -- was INTEGRATED / CLOUD (11/17 integration step 7, Lin 11/16): each one off alone = False / None (no key in P)
    cloud_grasp=True,                                                    # pick + grasp from the view-A points only (lab/cloud_grasp.py)
    retarget_mode="delta",                                               # the descent follows the part's MOVE, not its centre
    width_from_cloud=True,                                               # the close / width check against the measured finger-layer width
    place_lowest=True,                                                   # the lowest visible spot in the bin (lab/place_lowest.py)
    chain_slip_no_return=True, exhausted_direct_view_a=True, tug_into_lift=True,   # task-12 1 / 2 / 3
    place_no_stop=True, place_release_early=True, tug_into_lift_keep=True,         # 11/17 P3 1 / 3 / 5
    # -- was R13 (11/11 R1 / R3): default on = no key in P (live_pick's default); off is written
    recover_unpause=True, exception_logs=True,
)
_P_SET_KEYS = ("transit_z", "floor_z", "max_relocations")               # result.json settings["P_set"] (same shape as G1)
_P_EXTRA_KEYS = ("v_carry", "a_carry", "tug_a", "place_outline", "place_rank", "place_yaw_offsets", "place_map_res_m", "place_wrist_guard",
                 "place_gap_tiers", "place_release_open", "place_wall_m", "place_release_margin_m", "width_check",
                 "outline_diag", "grasp_arrive_s", "grasp_height_tol_m", "save_tcp_log", "rotate_before_descent", "approach", "fold_yaw",
                 "save_map_snapshot", "drop_detect_counts", "drop_window_s", "corner_limit", "carry_lag_strict", "j1_slow_ratio",
                 "ik_cap_scale", "step_follow", "squeeze_deg", "floor_filter_m", "floor_filter_classes", "abort_up_trapezoid")
_STAGE3_KEYS = ("free_corner_limit", "a_free_corner", "short_leg_a", "approach_a", "leave_slow_a", "report_defer")
_PICK_RULE_KEYS = ("pick_wall_check", "tilt_grasp", "tilt_keep", "plate_raise_end", "viewa_all_pts", "truth_quat", "vertical_tube_rule", "mid_tube_m1")
_INTEGRATED_KEYS = ("cloud_grasp", "retarget_mode", "width_from_cloud", "place_lowest", "chain_slip_no_return", "exhausted_direct_view_a",
                    "tug_into_lift", "place_no_stop", "place_release_early", "tug_into_lift_keep")
# 11/10 (supervisor dispatch, Lin approved): wrist turns 0, +-15 ... +-90 deg (smallest first) only when the grasp yaw has no spot;
# release opening = max(planned, measured) + 5 mm; no spot -> the emptiest point (no fixed fallback cells)
# 11/09 Lin chose B (keep the grasp yaw, turn only when no spot; no alignment) and asked for denser bins:
# outputs/tests/20261109_s0_place/density.py variant B3 = 3 flange / 3 bracket_mid / 3-4 bracket_end per bin in 5/5 seeds, 0-4 of 15 parts turned
# 11/09 Lin: place by the measured outline, in rows from the corner nearest the arm, every long side along world y (offline comparison
# outputs/tests/20261109_s0_place/compare_place.py: rows-along-y fit 3 flange / 2 bracket_mid / 4 bracket_end per bin in 5/5 seeds; "any free spot" 2-3 flanges)
# ISSUE-001b (11/25): the bracket_mid class override (turn the plan +90 deg, width 60 mm afterwards) is gone. lab/cloud_grasp.select_grasp()
# now makes the mid's closing axis perpendicular to the plate's long axis itself, with the opening from the cloud (tests/test_mid_perpendicular.py).


SOUT = os.path.join(SROOT, "outputs", "sort")
_ST = "_sort_parts_state"            # builtins: last layout + one basket map per bin (bins emptied by layout)


def _state():
    if not hasattr(builtins, _ST):
        setattr(builtins, _ST, dict(layout=None, maps={}))
    return getattr(builtins, _ST)


# ------------------------------------------------------------------ layout plan (pure numpy, also runs outside Isaac)
def _geometry():
    g = json.load(open(os.path.join(SROOT, "parts", "stable_pose_geometry.json")))
    hull = {}
    for c in CLASSES:
        p0 = next(p for p in g[c]["poses"] if p["index"] == 0)
        assert p0["up_in_part_frame"][2] > 0.99, f"{c} pose 0 is not upright"
        hull[c] = np.asarray(p0["footprint"], float)
    a = json.load(open(os.path.join(SROOT, "scenes", "area.json")))
    return hull, np.asarray(a["reachable_cells"], float), a["basket_inner"]


def _dense(poly, step=0.002):
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


def _rotz2(deg):
    t = math.radians(deg); return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def class_counts(seed, n):
    c = {k: n // 3 for k in CLASSES}
    for i in range(n - 3 * (n // 3)):                     # 8 -> 3/3/2 with CLASSES[seed % 3] = 2 (as reference layout_gen for 8)
        c[CLASSES[(seed + 1 + i) % 3]] += 1
    return c


def _grown_area(poly, r):
    """Area of a convex outline grown by r (Minkowski sum with a disc): A + perimeter * r + pi r^2."""
    x, y = poly[:, 0], poly[:, 1]
    a = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return a + float(np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1).sum()) * r + math.pi * r * r


def upright_fill(seed, count):
    """FIX-1 A1: can `count` upright parts fit in basket_inner at all? No rng is used (plan_layout's draws stay the same)."""
    hull, _, inner = _geometry()
    counts = class_counts(seed, count)
    need = sum(counts[c] * _grown_area(hull[c], GAP / 2) for c in CLASSES)
    area = (inner["x"][1] - inner["x"][0]) * (inner["y"][1] - inner["y"][0])
    return dict(need_m2=round(need, 4), inner_m2=round(area, 4), ratio=round(need / area, 3), max_ratio=UPRIGHT_FILL_MAX,
                feasible=bool(need / area <= UPRIGHT_FILL_MAX), rule="sum of pose-0 outlines grown by GAP/2 / basket_inner area")


def plan_layout(seed, count=8, attempt=0):
    """Synchronous plan (offline checks). Same draws and result as plan_layout_gen; in Kit use plan_layout_async."""
    g = plan_layout_gen(seed, count, attempt)
    while True:
        try:
            next(g)
        except StopIteration as e:
            return e.value


async def plan_layout_async(seed, count=8, attempt=0):
    """FIX-1 A2: the upright plan, one Kit frame awaited every PLAN_YIELD_EVERY tries; TimeoutError after PLAN_WALL_S."""
    g = plan_layout_gen(seed, count, attempt, deadline=time.monotonic() + PLAN_WALL_S)
    while True:
        try:
            next(g)
        except StopIteration as e:
            return e.value
        await _frames(1)


def plan_layout_gen(seed, count=8, attempt=0, deadline=None):
    """Generator: yields None every PLAN_YIELD_EVERY tries (never touches the rng), returns the layout dict."""
    hull, cells, inner = _geometry()
    k = 0
    x0, x1 = inner["x"]; y0, y1 = inner["y"]
    rng = np.random.default_rng([int(seed), int(count), int(attempt)])
    counts = class_counts(seed, count)
    classes = [c for c in CLASSES for _ in range(counts[c])]
    finishes = ["black"] * (count // 2) + ["galvanized"] * (count - count // 2); rng.shuffle(finishes)
    spec = []
    for i, (cls, fin) in enumerate(zip(classes, finishes)):
        idx = sum(1 for c in classes[:i] if c == cls) + 1
        spec.append((f"{cls}_{fin}_{idx:02d}", cls, fin))
    spec = [spec[i] for i in rng.permutation(len(spec))]
    spec.sort(key=lambda s: -float(np.ptp(hull[s[1]], axis=0).max()))          # largest first
    for a in range(PLACE_ATTEMPTS):
        placed, out = [], []
        for name, cls, fin in spec:
            for _ in range(TRIES):
                k += 1
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"layout seed {seed} count {count}: upright sampling over PLAN_WALL_S = {PLAN_WALL_S} s "
                                       f"(round {a + 1}/{PLACE_ATTEMPTS}, {len(out)}/{len(spec)} placed)")
                if k % PLAN_YIELD_EVERY == 0:
                    yield None
                yaw = float(rng.uniform(0, 360)); P = hull[cls] @ _rotz2(yaw).T
                c = (P.min(0) + P.max(0)) / 2
                cell = cells[rng.integers(len(cells))] + rng.uniform(-CELL_JITTER, CELL_JITTER, 2)
                xy = P - c + cell
                if xy[:, 0].min() < x0 or xy[:, 0].max() > x1 or xy[:, 1].min() < y0 or xy[:, 1].max() > y1:
                    continue
                d = _dense(xy)
                if any(np.min(np.linalg.norm(d[:, None, :] - d2[None, :, :], axis=2)) < GAP for d2 in placed):
                    continue
                placed.append(d)
                origin = cell - c
                out.append(dict(name=name, cls=cls, finish=fin, yaw_deg=round(yaw, 2), origin_xy=[round(float(v), 5) for v in origin],
                                centre_xy=[round(float(v), 4) for v in cell], outline_xy=np.round(xy, 4).tolist()))
                break
            else:
                break
        if len(out) == len(spec):
            return dict(seed=int(seed), count=int(count), attempt=int(attempt), placement_tries=a + 1, counts=counts,
                        finishes={f: finishes.count(f) for f in sorted(set(finishes))}, pose="upright (stable pose 0)",
                        rules=dict(gap_m=GAP, inside="scenes/area.json basket_inner (50 mm inside the walls)", cell_jitter_m=CELL_JITTER,
                                   cells=len(cells), rng="default_rng([seed, count, attempt])"), basket_inner=inner, parts=out)
    raise RuntimeError(f"layout seed {seed} count {count}: not placed in {PLACE_ATTEMPTS} tries")


# ------------------------------------------------------------------ Isaac side
async def _frames(n):
    import omni.kit.app
    for _ in range(n):
        await omni.kit.app.get_app().next_update_async()


def part_names():
    """Active parts under /World/Parts (the layout's, or the original 6 if no layout ran)."""
    import omni.usd
    st = omni.usd.get_context().get_stage(); root = st.GetPrimAtPath(PARTS)
    return [p.GetName() for p in root.GetChildren() if p.IsActive()] if root.IsValid() else []


def part_pose(name):
    """PhysX pose of a part: [x, y, z, qw, qx, qy, qz] (report only)."""
    from omni.physx import get_physx_interface
    t = get_physx_interface().get_rigidbody_transformation(f"{PARTS}/{name}")
    x, y, z = [float(v) for v in t["position"]]; qx, qy, qz, qw = [float(v) for v in t["rotation"]]
    return [x, y, z, qw, qx, qy, qz]


_BOX_CACHE = {}                                                          # 0b-B15-final: the fixed source basket / bin boxes are read from the stage once per sort (sort_run start), never during the pick


def _box(path):
    """Fixed box (min, max) of a static prim (source basket / target bins; GOAL section 2 point 1: read once at start). Cached per path; _reset_boxes() re-reads at the start of a sort."""
    if path not in _BOX_CACHE:
        import omni.usd
        from pxr import UsdGeom, Usd
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            omni.usd.get_context().get_stage().GetPrimAtPath(path)).ComputeAlignedRange()
        _BOX_CACHE[path] = ([float(v) for v in r.GetMin()], [float(v) for v in r.GetMax()])
    lo, hi = _BOX_CACHE[path]
    return list(lo), list(hi)


def _reset_boxes():
    """0b-B15-final: drop the cache and pre-read every static box once (called at the start of sort_run, before the first pick)."""
    _BOX_CACHE.clear()
    return _boxes()


def where_is(xyz, boxes):
    """'red' / 'blue' / 'yellow' / 'source' / 'elsewhere' from a PhysX position and the bin / basket boxes (report only)."""
    for k, (lo, hi) in boxes.items():
        if lo[0] < xyz[0] < hi[0] and lo[1] < xyz[1] < hi[1] and xyz[2] < hi[2] + 0.02:
            return k
    return "elsewhere"


def _boxes():
    b = {BINS[c].rsplit("/", 1)[-1]: _box(BINS[c]) for c in CLASSES}
    b["source"] = _box("/World/container_h20")
    return b


async def apply_layout(lay, steps=None):
    """Session layer only. Original 6 parts off, the previous layout's parts removed, the new parts dropped and settled."""
    import omni.usd, omni.timeline
    from pxr import Usd, UsdGeom, Gf
    st = omni.usd.get_context().get_stage(); tl = omni.timeline.get_timeline_interface(); sl = st.GetSessionLayer()
    tl.stop(); await _frames(10)                                       # rigid bodies are (re)created on play
    steps_info = set_steps_while_stopped(steps) if steps else None     # 11/10 speed C: only here, while stopped (views rebuilt on play)
    st.SetEditTarget(Usd.EditTarget(sl))                               # the picture follows PhysX (11/08, history/failures.md row 72)
    removed = []; others = [l for l in st.GetLayerStack(includeSessionLayers=False)]
    with Usd.EditContext(st, sl):
        root = st.GetPrimAtPath(PARTS)
        for ch in list(root.GetAllChildren()):
            n = ch.GetName(); path = ch.GetPath()
            if n in ORIGINAL_PARTS:
                ch.SetActive(False)
            elif sl.GetPrimAtPath(path) and not any(l.GetPrimAtPath(path) for l in others):
                st.RemovePrim(path); removed.append(n)                       # only prims that exist in the session layer alone (ours)
        for p in lay["parts"]:
            path = f"{PARTS}/{p['name']}"
            prim = st.DefinePrim(path, "Xform")
            prim.GetReferences().AddReference(os.path.join(SROOT, "parts", "usd", f"{p['cls']}.usd"))
            vs = prim.GetVariantSets().GetVariantSet("finish")
            if vs:
                vs.SetVariantSelection(p["finish"])
            x = UsdGeom.Xformable(prim)
            t = prim.GetAttribute("xformOp:translate"); r = prim.GetAttribute("xformOp:rotateZ")
            if not t:
                t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).GetAttr()
            if not r:
                r = x.AddRotateZOp(UsdGeom.XformOp.PrecisionFloat).GetAttr()
            t.Set(Gf.Vec3d(p["origin_xy"][0], p["origin_xy"][1], FLOOR_Z + DROP_DZ)); r.Set(float(p["yaw_deg"]))
            x.GetXformOpOrderAttr().Set(["xformOp:translate", "xformOp:rotateZ"])
    s = _state(); s["layout"] = lay; s["maps"] = {}                    # every bin is empty now (its parts are gone)
    builtins._lab_basket = None; builtins._lab_basket_empty = True
    tl.play(); await _frames(180)                                      # ~3 s sim: the parts settle
    boxes = _boxes(); settled = {}
    for p in lay["parts"]:
        try:
            pose = part_pose(p["name"]); settled[p["name"]] = dict(xyz=[round(v, 4) for v in pose[:3]], at=where_is(pose, boxes),
                                                                   below_floor_mm=round(1000 * (FLOOR_Z - pose[2]), 1))
        except Exception as e:
            settled[p["name"]] = dict(error=repr(e))
    return dict(removed=removed, settled=settled, boxes=boxes, steps=steps_info)


def _load_wall_counter():
    """features/sort/wall_contact_counter.py namespace (WallContactCounter: PhysX wall contacts, record only), always the latest from disk."""
    p = os.path.join(SROOT, "features", "sort", "wall_contact_counter.py"); ns = {"NO_AUTORUN": True, "__file__": p}
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), ns)
    return ns


def _load_truth_probe():
    """tools/truth_probe.py (the scoreboard-side observer, write-only): only its public hooks come back (B04b: bin_contacts.json; check_sim_truth R4)."""
    import types
    p = os.path.join(SROOT, "tools", "truth_probe.py"); ns = {"__file__": p}
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), ns)
    return types.SimpleNamespace(on_run_start=ns["on_run_start"], on_sample=ns["on_sample"], on_run_end=ns["on_run_end"],
                                 on_poses=ns["on_poses"], on_final=ns["on_final"])


truth_probe = _load_truth_probe()


def write_wall_contacts(run_dir, wall, start_error=None):
    """spec-02 (record only): stop the wall contact counter (unsubscribe, session layer back), write <run_dir>/wall_contacts.json (every
    episode) atomically and return the result.json summary. Never raises; a counter that did not start gives ok=False + the error (no zeros)."""
    path = os.path.join(run_dir, "wall_contacts.json")
    if wall is None:
        return dict(ok=False, error=start_error or "wall contact counter not started", detail=None)
    try:
        wall.stop()
    except Exception:
        start_error = (start_error or "") + "stop: " + traceback.format_exc()
    try:
        rep = wall.report(); summ = wall.summary()
        with open(path + ".tmp", "w") as f:
            json.dump(dict(task="wall_contacts", run_dir=run_dir, **rep), f, indent=1, default=str)
        os.replace(path + ".tmp", path)
        summ["detail"] = path
        if start_error:
            summ["cleanup_error"] = start_error
        return summ
    except Exception:
        return dict(ok=False, error=traceback.format_exc(), detail=None)


def _load_pile():
    """lab/pile_layout.py namespace (as features/entry/api2.layout_pile loads it), always the latest from disk."""
    p = os.path.join(SROOT, "lab", "pile_layout.py"); ns = {"NO_AUTORUN": True, "__file__": p}
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), ns)
    return ns


async def layout_run(seed=None, count=8):
    seed = int(time.time()) % 100000 if seed is None else int(seed)
    fill = upright_fill(seed, count)                                   # FIX-1 A1: no rng, so count=8 draws are unchanged
    route = dict(mode="upright" if fill["feasible"] else "pile", feasibility=fill)
    print(f"layout seed {seed} count {count}: upright fill {fill['ratio']} (max {fill['max_ratio']}) -> {route['mode']}")
    if not fill["feasible"]:                                           # FIX-1 B: pour a pile like layout_pile(seed, count); sort() follows it
        r = await _load_pile()["layout_pile_run"](seed, count, globals(), getattr(builtins, "_pile_wave_size", None))
        lay = _state().get("layout")
        if lay is not None and lay.get("run_dir") == r.get("run_dir"):
            lay["route"] = route
            json.dump(lay, open(os.path.join(r["run_dir"], "layout.json"), "w"), indent=1, default=str)
        r.update(mode="pile", route=route)
        return r
    t0 = time.monotonic()
    lay = await plan_layout_async(seed, count)                         # FIX-1 A2: awaits a frame every PLAN_YIELD_EVERY tries
    route["plan_wall_s"] = round(time.monotonic() - t0, 3)
    run = os.path.join(SOUT, datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"_s{seed}_n{count}"); os.makedirs(run, exist_ok=True)
    res = await apply_layout(lay, steps=DEFAULT_CONFIG["steps_per_frame"])     # 11/10 speed C: the sort flow's layout sets it (default None = unchanged)
    lay.update(mode="upright", route=route, run_dir=run, applied=res)
    json.dump(lay, open(os.path.join(run, "layout.json"), "w"), indent=1)
    _state()["layout"] = lay
    n_src = sum(1 for v in res["settled"].values() if v.get("at") == "source")
    ok = n_src == count and all(v.get("below_floor_mm", 99) <= 3.0 for v in res["settled"].values())
    print(f"layout seed {seed}: {lay['counts']} -> {n_src}/{count} in the source basket after the settle"
          f"{'' if ok else '  (CHECK: not all in the basket / through the floor)'}  {run}/layout.json")
    if ok:
        print("READY: call sort()")
    return dict(seed=seed, counts=lay["counts"], in_source=n_src, ok=ok, run_dir=run, mode="upright")


# ------------------------------------------------------------------ sort
def make_class(LivePicker, joint_log=None, wall=None):
    """The 11/08-09 single-pick TestPicker (outputs/tests/20261108_single_pick/run_pick.py), ported: destination bin, PhysX truth of the
    layout's parts (report only), wall clock in mark(), joint speed peak in frames(), the class variant in choose().
    ISSUE-002d0 (record only): joint_log = a list shared by every picker of this class (the sort's queue rounds); frames() appends one row
    per sim frame (t, leg, round, q, |qd|, raw ratio); sort_run writes it once at the run end (write_joint_log). None = no log.
    spec-02 (record only): wall = the sort's WallContactCounter (features/sort/wall_contact_counter.py); mark() / frames() / the gripper
    opening tell it the active picker, the pick marks and the end of a hold. None = no wall count. Nothing the arm does changes.
    S2a-2: SortPicker.view_a_log (class attribute, set by sort_run; None = no log) = a list shared by every picker; scan / confirm_view append one record per view-A open check (record only)."""
    class SortPicker(LivePicker):
        dest = None
        view_a_log = None
        _jl_n = 0                                                             # ISSUE-002d0: pickers that logged so far (round number)

        def basket_box(self):
            return _box(self.dest)

        def own_bin_box(self, name):
            """11/10 Q3-6 (report only): (bin label, bmin, bmax) of the bin of this part's class (name = layout name, class prefix)."""
            cls = next((c for c in CLASSES if name.startswith(c + "_")), None)
            return None if cls is None else (BINS[cls].rsplit("/", 1)[-1],) + tuple(_box(BINS[cls]))

        def use_bin(self, cls):
            """11/10 Q1 (queue): the next part goes to the bin of ITS class. The map of the bin in hand is stored back into the sort state
            first, then the remembered map of the new bin is handed to run_live (none yet = an empty bin). True = the bin changed."""
            if self.dest == BINS[cls]:
                return False
            st = _state(); prev = getattr(self, "dest_cls", None)
            if prev is not None:
                st["maps"][prev] = getattr(builtins, "_lab_basket", None)
            self.dest = BINS[cls]; self.dest_cls = cls
            builtins._lab_basket = st["maps"].get(cls); builtins._lab_basket_empty = cls not in st["maps"]
            if not hasattr(self, "bin_log"):
                self.bin_log = []
            self.bin_log.append(dict(cls=cls, stored=prev, map_known=builtins._lab_basket is not None))
            return True

        def truth(self):
            from isaacsim.core.experimental.prims import RigidPrim
            out = {}
            for n in getattr(self, "names", None) or part_names():
                pos, _ = self.oc["_cached_prim"](RigidPrim, f"{PARTS}/{n}").get_world_poses()
                out[n] = [round(float(v), 4) for v in pos.numpy()[0]]
            return out

        def truth_q(self):
            """11/11 C2 fix (record only): every part's PhysX quaternion [qw, qx, qy, qz]; truth() stays 3 values (every consumer uses xyz)."""
            from isaacsim.core.experimental.prims import RigidPrim
            out = {}
            for n in getattr(self, "names", None) or part_names():
                _, q_ = self.oc["_cached_prim"](RigidPrim, f"{PARTS}/{n}").get_world_poses()
                out[n] = [round(float(v), 5) for v in q_.numpy()[0]]
            return out

        def mark(self, name, **kw):
            self.ev.append(dict(name=name, sim_s=round(self.f / 60.0, 3), wall_s=round(time.time() - self.t0, 3), **kw))
            if wall is not None:                                              # spec-02: record only
                try:
                    wall.on_mark(self, name, **kw)
                except Exception as e:
                    self.wall_err = repr(e)

        async def open_to(self, *a, **kw):
            """spec-02 (record only): the gripper starts opening -> the wall counter's holding window ends; then the base open_to as is."""
            if wall is not None:
                wall.on_gripper_open(self)
            return await LivePicker.open_to(self, *a, **kw)

        async def _view_a_open_check(self, where):
            """S2a-2 (Lin 2026-12-15 round 5 Q5): every look at view A starts with an open gripper (GOAL 1.2 #4: half-open fingers in the picture are
            read as a part). The flights to view A already open it in flight (live_pick._open_view_hook); this is the wait that is only paid when
            they did not: finger_deg() (gripper's own report) > 1.0 deg and the gripper does not report holding something (gOBJ != 2) -> open_to(0.0, 1.0, 30).
            Record only: one dict per check in view_a_log (where, finger deg on entry, waited?, waited sim s, finger deg at the look)."""
            deg0 = float(self.finger_deg()); held = False; waited = False; f0 = self.f
            if deg0 > 1.0:
                try:
                    held = self.gripper_report().gOBJ == 2
                except Exception:
                    held = False
                if not held:
                    await self.open_to(0.0, 1.0, 30); waited = True
            if self.view_a_log is not None:
                ev_ = getattr(self, "ev", None)
                self.view_a_log.append(dict(where=where, after=(ev_[-1]["name"] if ev_ else None), sim_s=round(self.f / 60.0, 3), finger_deg_in=round(deg0, 2),
                                       waited=waited, held_skip=held, wait_sim_s=round((self.f - f0) / 60.0, 3) if waited else 0.0,
                                       finger_deg_at_look=round(float(self.finger_deg()), 2)))

        async def scan(self, *a, **kw):
            if not getattr(self, "_va_in_confirm", False):                    # confirm_view's own re-scan: already checked on entry
                await self._view_a_open_check("scan")
            return await LivePicker.scan(self, *a, **kw)

        async def confirm_view(self, *a, **kw):
            await self._view_a_open_check("confirm_view")
            self._va_in_confirm = True
            try:
                return await LivePicker.confirm_view(self, *a, **kw)
            finally:
                self._va_in_confirm = False

        async def release(self, *a, **kw):
            if wall is not None:                                              # spec-02 (record only), as open_to
                wall.on_gripper_open(self)
            return await LivePicker.release(self, *a, **kw)

        async def fly(self, pts, q1, label, *a, **kw):
            """ISSUE-002b: remember the leg in progress (fly marks its label only at the end) so a speed peak is named after it."""
            prev = getattr(self, "_leg_now", None); self._leg_now = label
            try:
                return await LivePicker.fly(self, pts, q1, label, *a, **kw)
            finally:
                self._leg_now = prev

        def _leg_name(self):
            return getattr(self, "_leg_now", None) or (self.ev[-1]["name"] if self.ev else None)

        async def frames(self, n):
            if wall is not None:                                              # spec-02: contacts of these frames belong to this picker
                wall.bind(self)
            for _ in range(-(-n // self.spf)):                                # S3-P2: n sim frames = ceil(n / spf) app frames (as FastPicker.frames)
                await LivePicker.frames(self, 1)
                qd = q = None; r = float("nan")                               # ISSUE-002d0: this frame's values only (None = not read)
                try:
                    if getattr(self, "_vlim", None) is None:
                        self._vlim = joint_vel_limits(); self.jpeak = 0.0; self.jpeak_at = None
                        self.jpeak_posdiff = 0.0; self.jpeak_posdiff_at = None; self._q_prev = None
                    ctrl = builtins._arm310d_ik_follow_controller_registry["instance"]
                    qd = np.abs(ctrl._art.get_dof_velocities().numpy()[0][:6])
                    r = float(np.max(qd / self._vlim)) if self._vlim is not None else float("nan")
                    if r > self.jpeak:
                        self.jpeak = r; self.jpeak_at = (self._leg_name(), [round(float(v), 3) for v in qd])
                except Exception as e:
                    self.jpeak_err = repr(e)
                try:                                                          # ISSUE-002b: record only, the verdict stays on the raw peak
                    q = np.array(ctrl._art.get_dof_positions().numpy()[0][:6], float)
                    if self._q_prev is not None:
                        dt = (self.f - self._q_prev[0]) / 60.0
                        rp = posdiff_ratio(self._q_prev[1], q, dt, self._vlim)
                        if rp > self.jpeak_posdiff:
                            self.jpeak_posdiff = rp
                            self.jpeak_posdiff_at = (self._leg_name(), [round(float(v), 3) for v in np.abs(q - self._q_prev[1]) / dt])
                    self._q_prev = (self.f, q)
                except Exception as e:
                    self.jpeak_posdiff_err = repr(e)
                try:                                                          # ISSUE-002d0: record only, one row per app frame (spf sim frames)
                    if joint_log is not None:
                        if getattr(self, "_jl_round", None) is None:
                            SortPicker._jl_n += 1; self._jl_round = SortPicker._jl_n
                        joint_log.append(dict(t=self.f / 60.0, leg=self._leg_name(), round=self._jl_round,
                                              q=None if q is None else [round(float(v), 5) for v in q],
                                              qd=None if qd is None else [round(float(v), 5) for v in qd], raw=r))
                except Exception as e:
                    self.joint_log_err = repr(e)

        def choose(self, live, target, tcp_xy, table_z, exclude_ids, failed_keys=None):
            """Baseline choose, the plan as chosen (ISSUE-001b: no class override afterwards). 11/10: a part that failed before is tried
            again; retry_change only records what changed (ISSUE-003c: the planner excludes the fail_ledger methods and, with none left,
            falls back to the best T4 plan (Lin D1), so the MAX_ATTEMPTS cap is the only stop rule -- no abandon here)."""
            excl = set(exclude_ids); self.retry_info = None
            while True:
                q, n = LivePicker.choose(self, live, target, tcp_xy, table_z, excl, failed_keys)
                if q is None:
                    break
                tgt = target if target is not None else q["obj"]["class_name"]     # 11/10 Q1: queue (target None) = the part's own class
                cxy = q["obj"]["center_xyz_m"][:2]
                fails = failed_keys.near(cxy) if isinstance(failed_keys, PartFails) else []
                ch = retry_change(fails, q["plan"]["tcp_grasp"][:2], q["plan"]["yaw_deg"]) or "same yaw and position (ledger fallback)"
                q["retry_change"] = ch; self.retry_info = dict(change=ch, earlier_failures=len(fails), yaw_deg=round(float(q["plan"]["yaw_deg"]), 2))
                break
            if q is not None:                                                  # report only (never used for a decision)
                tr = self.truth()
                # runB1:name-sync (report only): only the parts still in the source basket NOW are candidates (live_pick re-pairs at every grasp start, chained picks included)
                self.target_name = (getattr(self, "nearest_in_source", None) or (lambda *a, **k: None))(tr, q["obj"]["center_xyz_m"], getattr(self, "src_inner", None), margin=0.02) or (min(tr.items(), key=lambda kv: np.hypot(kv[1][0] - q["obj"]["center_xyz_m"][0], kv[1][1] - q["obj"]["center_xyz_m"][1]))[0] if tr else None)
                if not hasattr(self, "target_names"):
                    self.target_names = {}
                self.target_names[q["tid"]] = self.target_name                 # 11/10 D: per track (one run_live may pick several parts), report only
            return q, n
    return SortPicker


def write_joint_log(run_dir, rows):
    """ISSUE-002d0 (record only): the per-frame joint rows of the whole sort -> <run_dir>/joint_log.json, once, atomically (.tmp + os.replace).
    Returns a summary for result.json; a failure is returned (error text), never raised, so sort() goes on."""
    path = os.path.join(run_dir, "joint_log.json")
    try:
        with open(path + ".tmp", "w") as f:
            json.dump(dict(task="joint_log", fps=60, fields=dict(t="sim s = self.f / 60 (per picker)", leg="leg in progress (_leg_name)",
                                                                round="picker number in this sort (queue round)", q="6 joint positions (rad)",
                                                                qd="6 |joint velocities| (rad/s, as the raw peak uses)", raw="max(|qd| / vlim)"),
                           rows=rows), f, default=str)
        os.replace(path + ".tmp", path)
        return dict(path=path, rows=len(rows), error=None)
    except Exception:
        return dict(path=path, rows=len(rows), error=traceback.format_exc())


def posdiff_ratio(q_prev, q, dt, vlim):
    """ISSUE-002b: speed ratio from positions, max |q - q_prev| / dt / vlim over the 6 arm joints (rad, s, rad/s); dt <= 0 -> nan."""
    if not dt > 0:
        return float("nan")
    return float(np.max(np.abs(np.asarray(q, float) - np.asarray(q_prev, float)) / dt / np.asarray(vlim, float)))


def joint_vel_limits():
    """rad/s of the 6 arm joints from USD physxJoint:maxJointVelocity (deg/s), in articulation dof order."""
    import omni.usd
    from pxr import Usd
    ctrl = builtins._arm310d_ik_follow_controller_registry["instance"]
    names = list(ctrl._art.dof_names)[:6]
    st = omni.usd.get_context().get_stage(); lim = {}
    for p in Usd.PrimRange(st.GetPrimAtPath("/World/ArmWithHandOnly")):
        a = p.GetAttribute("physxJoint:maxJointVelocity")
        if a and a.HasAuthoredValue() and p.GetName() in names:
            lim[p.GetName()] = float(a.Get()) * np.pi / 180.0
    return np.array([lim[n] for n in names]) if len(lim) == 6 else None


async def to_pose(oc, p1, q1, secs=3.0):
    import omni.kit.app, omni.timeline
    app = omni.kit.app.get_app(); tl = omni.timeline.get_timeline_interface()
    p0, q0 = oc["_pose"]("/World/IKTarget"); ts = tl.get_current_time()
    while True:
        await app.next_update_async()
        u = min(1.0, (tl.get_current_time() - ts) / secs); s = u * u * (3 - 2 * u)
        oc["_pose"]("/World/IKTarget", (np.asarray(p0) + s * (np.asarray(p1) - np.asarray(p0))).tolist(), oc["_slerp"](q0, q1, s))
        if u >= 1.0:
            break
    for _ in range(60):
        await app.next_update_async()


async def back_to_view_a(oc, va, pk, tol_m=0.03):
    """11/10: after an error, the sort's own to_pose leg back to view A; ok when the TCP is within tol_m of it (unverified offline)."""
    try:
        await to_pose(oc, va["position_m"], va["quaternion_wxyz"])
        try:                                                              # S2a-2 (c): at view A, high above the bin; open (non-blocking) only when the gripper does not report holding
            if pk.gripper_report().gOBJ != 2:
                pk.grip["gripper_set_angle_deg"](0.0)
        except Exception:
            pass
        d = math.dist(pk.tcp()[0], va["position_m"])
        return d <= tol_m, d
    except Exception:
        return False, None


def split_run_live(res):
    """11/10 D (pure): a run_live result with several picks -> one result-like dict per pick, so every pick is one record (system and report
    columns per part). Events of pick k are those named 'k<k>:...'; 'scan_done' of piece k = its own leg start (the first piece keeps the real
    scan_done), 'home' = the next piece's leg start (the last keeps the real home): turn_wall of a piece = its own share of the time.
    One pick (or none) -> [res] unchanged."""
    cyc = res.get("cycles") or []
    if len(cyc) <= 1:
        return [res]
    ev = res.get("events", []); out = []
    starts = {c["k"]: next((e for e in ev if e["name"] == f"k{c['k']}:leg_start"), None) for c in cyc}
    for i, c in enumerate(cyc):
        mine = [e for e in ev if e["name"].startswith(f"k{c['k']}:")]
        first = dict(starts[c["k"]] or {}, name="scan_done") if i > 0 else next((e for e in ev if e["name"] == "scan_done"), None)
        nxt = starts.get(cyc[i + 1]["k"]) if i + 1 < len(cyc) else next((e for e in ev if e["name"] == "home"), None)
        last = dict(nxt, name="home") if nxt is not None else None
        pre = [e for e in ev if not e["name"].startswith("k") and e["name"] not in ("scan_done", "home")] if i == 0 else []
        events = pre + ([first] if first else []) + mine + ([last] if last else [])
        out.append(dict(res, cycles=[c], events=events, piece=i))
    return out


def summarize(res, cls):
    """run_pick.summarize: one run_live (= one cycle) -> one picks[] row of check_acceptance.py."""
    ev = {e["name"]: e for e in res.get("events", [])}
    s = dict(cls=cls, run_dir=res.get("run_dir"), error=res.get("error"), cycles=[])
    a, b = ev.get("scan_done"), ev.get("home")
    if a and b:
        s["turn_sim_s"] = round(b["sim_s"] - a["sim_s"], 2); s["turn_wall_s"] = round(b["wall_s"] - a["wall_s"], 2)
    s["legs"] = [dict(name=e1["name"], sim_s=round(e1["sim_s"] - e0["sim_s"], 2), wall_s=round(e1["wall_s"] - e0["wall_s"], 2))
                 for e0, e1 in zip(res.get("events", []), res.get("events", [])[1:]) if "wall_s" in e0 and "wall_s" in e1]
    for c in res.get("cycles", []):
        s["cycles"].append({k: c.get(k) for k in ("k", "cls", "conf", "ok", "plan_grasp", "grasp_err_mm", "grip_width_mm", "width_mismatch", "tug", "cell",
                                                  "holding_at_place", "from_arrive_to_release_s", "retargets",
                                                  "grasp_yaw_deg", "place_yaw_deg", "spot", "place_search_ms", "outline", "place_changes", "wrist_guard", "release_gap_mm",
                                                  "place_verified", "release_width", "spot_recheck", "width_check", "retry_change", "outline_diag", "finger_at_grasp")})
        for k_ in ("pre_confirm", "pre_confirm_fail", "relook_up"):         # S2c-2/S2c-2b records (only when the pre-height depth check ran / failed); smoke 20261215-213211 showed summarize dropped them; S3-B1 relook_up = in-place look after a failed grasp
            if c.get(k_) is not None:
                s["cycles"][-1][k_] = c[k_]
        for k_ in ("retry_alt",):                                          # S3-B2 record: how the attempt after a failed grasp was chosen (path 5 = one-part replan from the new view, DECISIONS #20 (a) / not found)
            if c.get(k_) is not None:
                s["cycles"][-1][k_] = c[k_]
        for k_ in ("round_yaw", "round_place"):                            # 11/11 Q4 records (only when the switch made them)
            if c.get(k_) is not None:
                s["cycles"][-1][k_] = c[k_]
        for k_ in ("place_z_map", "place_z_map_pre", "place_verify_after", "jam", "place_lowest", "place_stall"):   # 11/15 task-10 / 11/16 W11 records (only when a switch made them)
            if c.get(k_) is not None:
                s["cycles"][-1][k_] = c[k_]
        if (c.get("chain") or {}).get("slip_ignored") or (c.get("chain") or {}).get("decided_during_look") or c.get("decided_during_look"):   # 11/16 task-12 records (only when a switch made them)
            s["cycles"][-1]["chain"] = c.get("chain"); s["cycles"][-1]["decided_during_look"] = bool(c.get("decided_during_look") or (c.get("chain") or {}).get("decided_during_look"))
        for k_ in ("hand_at_close", "tcp_at_close", "part_at_close"):      # 11/11 R5 A1 records for tilt_check (only when a rule switch made hand_at_close)
            if c.get("hand_at_close") is not None and c.get(k_) is not None:
                s["cycles"][-1][k_] = c[k_]
    s["in_dest_after"] = res.get("in_basket_after"); s["truth_before"] = res.get("truth_before"); s["truth_after"] = res.get("truth_after")
    ae_ = res.get("after_error") or {}
    if any(k_ in ae_ for k_ in ("truth_before", "truth_after", "in_own_bin_after")):   # 11/11 corner 1a (scoring, report only): the error path's truth
        s["after_error_scoring"] = {k_: ae_.get(k_) for k_ in ("truth_before", "truth_after", "in_own_bin_after")}   # (check_acceptance reads it)
    if res.get("in_own_bin_after") is not None:
        s["in_own_bin_after"] = res["in_own_bin_after"]                  # 11/10 Q3-6 report only: each part against its own class's bin
    s["names"] = [e["name"] for e in res.get("events", [])]
    return s


TRUTH_KEYS = ("physical", "physical_target_in_dest", "in_dest_after", "truth_before", "truth_after", "poses_after", "target_name", "grasp_err_mm")
SAME_PART_M = 0.025                  # two grasp plans of one class within 25 mm = the same part (the arm's own failed_keys use a 20 mm grid)


def _err_line(e):
    return (str(e).strip().splitlines() or [""])[-1][:200]


def pick_left(ce, cls):
    """11/11 R5 A1 (pure, report text only): (n, text) when cls ended "nothing graspable" and every recorded skip of cls was the A1 selection
    ("needs a tilted grasp" = the motion is A2 / "no grasp direction meets the rules"); else (0, None). Changes no decision."""
    if "nothing graspable" not in str((ce or {}).get("why")):
        return 0, None
    sk = [x for x in ((ce or {}).get("skipped") or []) if x.get("cls") == cls]
    keys = ("needs a tilted grasp", "no grasp direction meets the rules")
    if not sk or not all(str(x.get("reason", "")).startswith(keys) for x in sk):
        return 0, None
    n = len({x.get("track") for x in sk})
    kinds = sorted({k for x in sk for k in keys if str(x.get("reason", "")).startswith(k)})
    return n, " / ".join(("needs a tilted grasp (motion not in lab yet)" if k == keys[0] else "no direction meets L1-L3 + reach") for k in kinds)


def reach_left(doc, cls, ce):
    """11/11 R5 step 2b (pure, report text only; supervisor: "say it as it is, not 'no usable frames'"): the number of parts of cls the reach
    table kept out, when cls ended "nothing graspable" and every recorded skip of cls was "unreachable (reach table)"; else 0. Changes no decision."""
    rr = (doc.get("reach") or {}).get("unreachable") or []
    if not rr or "nothing graspable" not in str((ce or {}).get("why")):
        return 0
    sk = [x for x in ((ce or {}).get("skipped") or []) if x.get("cls") == cls]
    if not sk or not all(str(x.get("reason", "")).startswith("unreachable (reach table)") for x in sk):
        return 0
    return sum(1 for r in rr if r.get("cls") == cls)


def _attempts_of(picks):
    """Grasp attempts in a sort doc's picks (system fields only), in order; cycle = 1-based picks index. Shared by honest_counts / build_part_ledger."""
    attempts = []
    for i, p in enumerate(picks, 1):
        names = p.get("names") or []; cyc = p.get("cycles") or []
        legs = any(n.endswith(":leg_start") for n in names)
        for c in cyc:
            g = c.get("plan_grasp")
            if g is not None and legs:
                attempts.append(dict(cycle=i, cls=p.get("cls"), xy=[float(g[0]), float(g[1])], ok=bool(c.get("ok")),
                                     why=None if c.get("ok") else ("height not reached" if c.get("height_miss") else ("width check" if c.get("width_mismatch") else "not holding")),
                                     grip=c.get("grip_width_mm"), retry=c.get("retry_change")))
        if not cyc and legs:                                            # errored before 11/09 kept the cycle rows: an attempt, position unknown
            att_ok = any(n.endswith(":released") for n in names)
            attempts.append(dict(cycle=i, cls=p.get("cls"), xy=None, ok=att_ok, why=None if att_ok else "error", grip=None))
    return attempts


def _group_parts(attempts):
    """Group attempts into parts as the arm itself identifies a part (retry_change match, else class + grasp position within SAME_PART_M)."""
    parts = []
    for a in attempts:
        prt = None
        if a.get("retry") in ("yaw", "position"):                       # 11/10: the system matched this attempt to an earlier failure (PartFails at choose):
            prt = next((q for q in reversed(parts) if q["cls"] == a["cls"] and not q["tries"][-1]["ok"]), None)   # same part, even if it moved
        if prt is None and a["xy"] is not None:
            prt = next((q for q in parts if q["cls"] == a["cls"] and q["xy"] is not None and math.dist(q["xy"], a["xy"]) <= SAME_PART_M), None)
        if prt is None:
            prt = dict(cls=a["cls"], xy=a["xy"], tries=[]); parts.append(prt)
        prt["tries"].append(a); prt["xy"] = a["xy"]
    return parts


def pick_seconds(picks):
    """ISSUE-003d: wall seconds of every attempt (one picks[] row each) -> [(seconds, clock)]. turn_wall_s (Live on, scan_done -> home) when
    recorded. A row without it (an errored turn, or the last piece of a split run_live) gets the rest of its run_live: run_live_wall_s of
    the segment minus the turn_wall_s of the segment's other rows, so its time is never dropped (Lin 11/24: retries are not excluded) and
    a run_live shared by several picks is never counted twice. Segment = rows piece.index 0..of-1 (split_run_live); a row without piece
    is its own segment. clock = 'run_live_wall_s' when the row is alone in its run_live, else 'run_live_rest'."""
    out = []; i = 0
    while i < len(picks):
        pc = picks[i].get("piece") or {}
        n = int(pc.get("of") or 1) if pc.get("index") == 0 else 1
        seg = picks[i:i + n]
        tot = max(float(q.get("run_live_wall_s") or 0.0) for q in seg)
        known = sum(float(q["turn_wall_s"]) for q in seg if q.get("turn_wall_s") is not None)
        has_rl = any(q.get("run_live_wall_s") is not None for q in seg)
        for q in seg:
            if q.get("turn_wall_s") is not None:
                out.append((float(q["turn_wall_s"]), "turn_wall_s"))
            elif has_rl:
                out.append((max(tot - known, 0.0), "run_live_wall_s" if len(seg) == 1 else "run_live_rest"))
            else:
                out.append((0.0, None))
        i += len(seg)
    return out


def _ledger_row(rid, cls, tries, gave_up):
    """tries = [dict(pick=, seconds=, ok=, clock=)] -> one part_ledger row; seconds = sum of every attempt (failed ones included), no rounding."""
    return dict(id=rid, cls=cls, seconds=sum(t["seconds"] for t in tries), retries=len(tries) - 1, attempts=tries, gave_up=bool(gave_up))


def build_part_ledger(doc):
    """ISSUE-003d (pure; sort_run writes it as doc["part_ledger"]): one row per part the arm tried, from system fields only (principle 19).
    Part identity = _group_parts (as honest_counts). seconds = sum of pick_seconds over all its attempts (retries and the failed attempts of
    a gave-up part included); retries = attempts - 1; gave_up = its last attempt was not placed. A picks[] row with several cycles is
    counted once (its seconds go to the first attempt). Time outside attempts (view-A looks, recovery) is in no row: pile_score prints it."""
    picks = doc.get("picks") or []; seen = set(); rows = []; secs = pick_seconds(picks)
    for k, q in enumerate(_group_parts(_attempts_of(picks)), 1):
        tries = []
        for t in q["tries"]:
            ip = t["cycle"] - 1
            s, clk = secs[ip] if ip not in seen else (0.0, "same pick")
            seen.add(ip); tries.append(dict(pick=ip, seconds=s, ok=bool(t["ok"]), clock=clk))
        rows.append(_ledger_row(k, q["cls"], tries, not q["tries"][-1]["ok"]))
    return rows


def honest_counts(doc):
    """11/10 stage 0: what the SYSTEM did, from a sort result doc. Pure function; reads only system fields (never TRUTH_KEYS: principle 19).
    Part identity = class + grasp plan position (within SAME_PART_M), as the arm itself identifies a part. Expected part counts come from the
    layout plan names (doc['parts'], the test input), not from PhysX."""
    picks = doc.get("picks") or []; looks = doc.get("empty_looks") or []
    classes = list((doc.get("settings") or {}).get("class_order") or CLASSES)
    expected = {c: sum(1 for n in (doc.get("parts") or []) if n.startswith(c + "_")) for c in classes}
    fallback, no_spot, box_full, pv_none, placed, errors, attempts = [], [], [], [], [], [], []
    for i, p in enumerate(picks, 1):
        names = p.get("names") or []; cyc = p.get("cycles") or []
        if p.get("error"):
            errors.append(dict(cycle=i, cls=p.get("cls"), error=_err_line(p["error"])))
        for c in cyc:
            sp = c.get("spot") or {}
            went = any(n.endswith(":at_place") for n in names)
            if sp.get("fallback"):
                fallback.append(i)
            if sp.get("no_spot"):
                no_spot.append(i)
            if sp.get("box_full"):
                box_full.append(i)
            if went:
                placed.append(i)
                if c.get("place_verified") is None:
                    pv_none.append(i)
        if not cyc and any(n.endswith(":leg_start") for n in names):   # errored before 11/09 kept the cycle rows: an attempt, position unknown
            if any(n.endswith(":at_place") for n in names):
                placed.append(i); pv_none.append(i)
    attempts = _attempts_of(picks)
    parts = _group_parts(attempts)                                     # group attempts into parts (shared with build_part_ledger, ISSUE-003d)
    abandoned = []
    for q in parts:
        if not q["tries"][-1]["ok"]:
            fails = [t for t in q["tries"] if not t["ok"]]
            abandoned.append(dict(cls=q["cls"], grasp_xy=None if q["xy"] is None else [round(v, 4) for v in q["xy"]], failed_cycles=[t["cycle"] for t in fails],
                                  reason="; ".join(f"cycle {t['cycle']}: {t['why']} (closed {(t['grip'] or {}).get('closed')} mm, planned {(t['grip'] or {}).get('planned')} mm)" for t in fails)))
    by_pos = list(abandoned)
    if isinstance(doc.get("abandoned"), dict):                          # 11/10: the sort's own list (PartFails: MAX_ATTEMPTS = 3 failures, ISSUE-003c) decides
        abandoned = [dict(cls=c, grasp_xy=a.get("xy"), failed_cycles=None, reason="; ".join(str(f.get("why") or f.get("abandoned")) for f in a.get("failures", [])))
                     for c, lst in doc["abandoned"].items() for a in lst]
    class_end = {}
    for c in classes:
        seq = [(i, p) for i, p in enumerate(picks, 1) if p.get("cls") == c]
        lk = next((l for l in looks if l.get("cls") == c), None); ce = (doc.get("class_ends") or {}).get(c)
        att = sum(1 for q in parts if q["cls"] == c)
        row = dict(expected_by_layout=expected.get(c), cycles=len(seq), parts_attempted=att, never_attempted=max(0, (expected.get(c) or 0) - att))
        if ce is not None:                                              # 11/10 speed A: ended by the view-A count (shared tracker), no empty look
            lks, li = doc.get("looks") or [], ce.get("look"); lk_ = lks[li] if isinstance(li, int) and 0 <= li < len(lks) else None
            ok_look = ce.get("look_valid") if "look_valid" in ce else bool(lk_ and lk_.get("frames", 0) >= lk_.get("k", 1))
            row["end"] = ce.get("why") + ("" if ok_look else " -- but that look had no usable frames (看不到畫面): not a count")
            row["view_a_clear"] = ce.get("n") == 0 and bool(ok_look)
            n_rt = reach_left(doc, c, ce)                                  # 11/11 R5 step 2b (report text only): every skip of this class was the reach table
            if n_rt:
                row["end"] = f"{n_rt} left unreachable (reach table)"; row["reach_left"] = n_rt
            n_ps, why_ps = pick_left(ce, c)                                    # 11/11 R5 A1 (report text only): every skip of this class was the rules / tilt
            if n_ps:
                row["end"] = f"{n_ps} left: {why_ps}"; row["pick_left"] = n_ps
        elif lk is not None:
            nt = lk.get("n_target")
            row["end"] = ("view A: nothing of the class seen" if nt == 0 else
                          f"view A: {nt} seen but none graspable" if nt else "view A: nothing graspable (n seen not recorded)")
            row["view_a_clear"] = nt == 0
        elif not seq:
            row["end"] = "never started"; row["view_a_clear"] = False
        else:
            last = seq[-2:]
            if len(last) == 2 and all(not p.get("system_ok") for _, p in last):
                row["end"] = "2 cycles in a row without a system ok" + (" (errors)" if all(p.get("error") for _, p in last) else "")
            else:
                row["end"] = "sort stopped (" + str((doc.get("system") or {}).get("stop") or "max_cycles / exception") + ")"
            row["view_a_clear"] = False
        class_end[c] = row
    out = dict(cycles=len(picks), placements=len(placed), fallback=len(fallback), fallback_cycles=fallback, no_spot=len(no_spot), box_full=len(box_full),
               place_verified_none=len(pv_none), place_verified_none_of=len(placed), place_verified_none_cycles=pv_none,
               error_cycles=len(errors), errors=errors, abandoned=abandoned, n_abandoned=len(abandoned), abandoned_by_position=by_pos, class_end=class_end,
               never_attempted={c: r["never_attempted"] for c, r in class_end.items() if r["never_attempted"]})
    fc = doc.get("final_checks") or []
    fin_looks = [l for l in (doc.get("looks") or []) if str(l.get("at", "")).startswith("final")]
    fc_valid = (fc[-1].get("look_valid") if fc and "look_valid" in fc[-1] else (bool(fin_looks) and fin_looks[-1].get("frames", 0) >= fin_looks[-1].get("k", 1))) if fc else True
    final_ok = not fc or (not any((fc[-1].get("counts") or {}).values()) and fc_valid)
    looks_ = doc.get("looks") or []                                         # S2h: a look that a later retake rescued (retake look at = f"{base} retake {n}", frames >= k) is not blind any more
    rescued = {str(l.get("at", "")).split(" retake ")[0] for l in looks_ if " retake " in str(l.get("at", "")) and "frames" in l and l.get("frames", 0) >= l.get("k", 1)}
    blind = [l for l in looks_ if "frames" in l and l.get("frames", 0) < l.get("k", 1) and str(l.get("at", "")).split(" retake ")[0] not in rescued]
    clean = not (fallback or pv_none or abandoned or errors or blind) and all(r["view_a_clear"] for r in class_end.values()) and final_ok
    out["blind_looks"] = [l.get("at") for l in blind]
    out["final_check"] = fc[-1] if fc else None
    out["autonomous_complete"] = bool(clean)
    if clean:
        out["end_reason"] = "nothing left"
    else:
        why = []
        if fallback: why.append(f"fallback spot {len(fallback)}x (cycles {fallback})")
        if pv_none: why.append(f"place not verified {len(pv_none)}/{len(placed)} placements")
        if abandoned: why.append(f"{len(abandoned)} parts abandoned")
        if errors: why.append(f"{len(errors)} cycles with an error")
        why += [f"{c}: {r['end']}" for c, r in class_end.items() if not r["view_a_clear"]]
        if blind:
            why.insert(0, f"view A saw no usable frames (看不到畫面) at {len(blind)} look(s): {[l.get('at') for l in blind]}")
        if not final_ok:
            why.append(f"final view-A check still counts {fc[-1].get('counts')}" if fc_valid else "final view-A check had no usable frames (看不到畫面)")
        out["end_reason"] = "; ".join(why)
    return out


# ------------------------------------------------------------------ spec03-003b decision (g): gave_up = a physical fact (Lin 12/06)
def physical_gave_up(names, physical):
    """spec03-003b (g) (pure): the parts that did NOT end in the bin of their class, from the sort's final PhysX poses (doc["physical"]["final"],
    report / scoring only -- never read by a decision of the arm). A part with no final pose (or physical failed) counts as gave_up: never silent.
    -> [dict(id, name, cls, at, xyz, why)]"""
    fin = (physical or {}).get("final") or {}
    out = []
    for n in names:
        c = next((c_ for c_ in CLASSES if n.startswith(c_ + "_")), None); f = fin.get(n) or {}; at = f.get("at")
        want = BINS[c].rsplit("/", 1)[-1] if c else None
        if c is None or at != want:
            out.append(dict(id=n, name=n, cls=c, at=at, xyz=f.get("xyz"),
                            why="physical: " + ("no final pose" if at is None else f"in {at}, not {want}")))
    return out


def started_outside(lay):
    """spec03-003b (g) (pure): the layout's parts that had already settled outside the source basket before the sort (the same rule as
    tools/pile_score.py score(): layout applied.settled at not in (None, "source")). The arm never had them: outside the gave_up scope (recorded)."""
    lay = lay or {}
    st = (lay.get("applied") or {}).get("settled") or lay.get("settled") or {}
    return [p["name"] for p in lay.get("parts") or [] if p["name"] in st and (st[p["name"]] or {}).get("at") not in (None, "source")]


def apply_physical_gave_up(doc, names, outside=()):
    """spec03-003b (g): gave_up / abandoned / part_ledger[*].gave_up become the physical fact; the old position-based records (PartFails
    failures, abandon(xy, "s2"), the old gave_up rows: id, cls, why, xy, attempts) move -- never deleted -- to doc["gave_up_history"].
    Ledger row -> part: the target_name of its last attempt's pick (scoring only); unknown name -> gave_up only if some part is physically
    not in its bin and the row's own last attempt failed. Returns the physical list."""
    if "gave_up_history" not in doc:
        doc["gave_up_history"] = [dict(g) for g in (doc.get("gave_up") or [])]
    outside = [n for n in outside or () if n in names]
    doc["gave_up_scope"] = dict(n=len(names) - len(outside), started_outside=outside, rule="as tools/pile_score.py: parts the layout left outside the basket are not scored")
    phys = physical_gave_up([n for n in names if n not in outside], doc.get("physical"))
    doc["gave_up"] = phys
    ab = {}
    for g in phys:
        ab.setdefault(g["cls"], []).append(dict(xy=None if not g.get("xyz") else list(g["xyz"][:2]), cls=g["cls"], name=g["name"], failures=[dict(why=g["why"])]))
    doc["abandoned"] = ab                                                 # honest_counts' n_abandoned = the physical count
    bad = {g["name"] for g in phys}; picks = doc.get("picks") or []
    for r in doc.get("part_ledger") or []:
        att = r.get("attempts") or []
        r.setdefault("gave_up_by_attempts", bool(r.get("gave_up")))
        ip = att[-1].get("pick") if att else None
        tn = picks[ip].get("target_name") if isinstance(ip, int) and 0 <= ip < len(picks) else None
        r["gave_up"] = (tn in bad) if tn else bool(bad and r["gave_up_by_attempts"])
        r["part_name"] = tn
    return phys


# ------------------------------------------------------------------ 11/10 stage 2: a failed part is tried again from view A (system data only)
class PartFails(dict):
    """Failed grasps per part, kept by sort across cycles of one class and handed to run_live(failed_keys=...).
    run_live's skip rule (gave_up_at) asks gave_up(xy) = MAX_ATTEMPTS (3) failures (ISSUE-003c); get(key) with key = object centre on its
    20 mm grid counts every failure recorded within NEAR_M of that grid point (a part seen a few mm apart from one view to the next is the
    same part; parts are > 60 mm apart). Records come from run_live (record(), with the failed method -> fail_ledger)."""
    NEAR_M = 0.035

    def __init__(self):
        super().__init__(); self.records = []; self.deferred = []

    def __bool__(self):
        return bool(self.records)

    def near(self, xy):
        return [r for r in self.records if math.dist(r["xy"], xy) <= self.NEAR_M]

    def get(self, fk, default=0):
        n = sum(r.get("count", 1) for r in self.near((fk[0] * 0.02, fk[1] * 0.02)))
        return n or default

    def record(self, xy, **info):
        self.records.append(dict(xy=[round(float(xy[0]), 4), round(float(xy[1]), 4)], count=1, **info))

    def defer_back(self, xy, why="s2", **info):
        """R1b: move part to the back of the queue without adding a failure attempt or gave_up."""
        p = [round(float(xy[0]), 4), round(float(xy[1]), 4)]
        for r in self.deferred:
            if math.dist(r["xy"], p) <= self.NEAR_M and r.get("why") == why:
                r.update(info); return
        self.deferred.append(dict(xy=p, why=why, **info))

    def is_deferred(self, xy):
        return any(math.dist(r["xy"], xy) <= self.NEAR_M for r in self.deferred)

    def clear_deferred(self):
        self.deferred.clear()

    def attempts(self, xy):
        """ISSUE-003c: failed attempts recorded near xy"""
        return sum(r.get("count", 1) for r in self.near(xy))

    ROUND_ATTEMPTS = 3          # DECISIONS #19b / #14(c): round 1 = failures 1-3, round 2 = failures 4-6

    def round_records(self, xy):
        """DECISIONS #19b: the failure records near xy that belong to the round of the NEXT attempt (round = failures_so_far // 3; records in time order,
        a record with count c occupies c attempts). After 3 failures the next attempt opens round 2 -> []. Earlier rounds are not excluded."""
        recs = self.near(xy)
        rnd = sum(int(r.get("count", 1)) for r in recs) // self.ROUND_ATTEMPTS
        out, seen = [], 0
        for r in recs:
            if seen // self.ROUND_ATTEMPTS == rnd:
                out.append(r)
            seen += int(r.get("count", 1))
        return out

    def ledger(self, xy):
        """ISSUE-003c / DECISIONS #19b: the fail_ledger of the part at xy = the methods (cloud_grasp.method_key) that failed in the round of the next attempt
        (a no_alt record, method None, takes an attempt but adds no method; round 2 starts with every method open)"""
        return {r["method"] for r in self.round_records(xy) if r.get("method")}

    def gave_up(self, xy):
        """ISSUE-003c: MAX_ATTEMPTS failed attempts -> gave_up (never selected again in this seed)"""
        return self.attempts(xy) >= max_attempts()

    def abandoned(self):
        out = []
        for r in self.records:
            if any(math.dist(r["xy"], a["xy"]) <= self.NEAR_M for a in out):
                continue
            grp = self.near(r["xy"])
            if sum(g.get("count", 1) for g in grp) >= max_attempts():          # ISSUE-003c: was >= 2
                out.append(dict(xy=r["xy"], cls=r.get("cls"), failures=[{k: v for k, v in g.items() if k != "xy"} for g in grp]))
        return out

    def gave_up_list(self):
        """ISSUE-003c: the new gave_up record (the old abandoned / part_fails keep their form)"""
        out = []
        for a in self.abandoned():                                          # ISSUE-003h Q4-3: top-level why ("s2" when S2 deferred it, else the last failure's why)
            f_ = a["failures"]; ab_ = [f.get("abandoned") for f in f_ if f.get("abandoned")]
            out.append(dict(a, attempts=len(f_), id=next((f["id"] for f in f_ if f.get("id") is not None), None),
                            why=ab_[-1] if ab_ else (f_[-1].get("why") if f_ else None)))
        return out

    def prepare(self, tracks, xy_of=None):
        """ISSUE-003c: tracks -> (kept with fails, fail_ledger {id: methods}, gave_up ids). xy = mean of pts[:, :2] unless xy_of."""
        xy_of = xy_of or (lambda t: [float(v) for v in np.mean(np.asarray(t["pts"], float)[:, :2], 0)])
        kept, led, gave = [], {}, []
        for t in tracks:
            xy = xy_of(t)
            if self.gave_up(xy):
                gave.append(t["id"]); continue
            n_att = self.attempts(xy)
            kept.append(dict(t, fails=n_att, defer=bool(t.get("defer") or self.is_deferred(xy) or n_att >= 3)))
            m = self.ledger(xy)
            if m:
                led[t["id"]] = m
        return kept, led, gave


def max_attempts():
    return int(DEFAULT_CONFIG.get("MAX_ATTEMPTS", 3))


def retry_sort(tracks, select, run, fq=None, clock=time.perf_counter):
    """ISSUE-003c (pure): pick every part, a failed one again with the fail_ledger methods excluded, at most MAX_ATTEMPTS attempts,
    then gave_up and go on; ends when every part is placed or gave_up (or nothing can be planned).
    select(kept_tracks, fail_ledger=) -> select_grasp result; run(res) -> True (placed) / False (failed). Every attempt is timed (003d).
    Reference model of the rule only (tests call it; sort_run / queue_sort do not): the product path is PartFails.prepare in
    LivePicker._cloud_tracks -> _cloud_start(select_grasp(fail_ledger=)) -> run_live record(method=) and count_exclude = gave_up."""
    fq = PartFails() if fq is None else fq
    left = list(tracks); attempts = []; n_placed = 0; stalled_deferred = set()
    xy_of = lambda t: [float(v) for v in np.mean(np.asarray(t["pts"], float)[:, :2], 0)]
    while True:
        kept, led, _ = fq.prepare(left, xy_of)
        if not kept:
            break
        res = select(kept, fail_ledger=led)
        pid = res.get("choice")
        if pid is None:
            def_ids = list(dict.fromkeys(res.get("s2_deferred") or ()))
            deferred = [u for u in left if u["id"] in def_ids]
            if not deferred:
                break                                                        # no s2_deferred: old behaviour
            for u in deferred:                                               # R1b: defer to queue tail, never abandon/gave_up
                fq.defer_back(xy_of(u), "s2", id=u["id"], cls=u.get("cls"))
            left = [u for u in left if u["id"] not in def_ids] + deferred
            new_defs = set(def_ids) - stalled_deferred
            if not new_defs:
                break
            stalled_deferred |= new_defs
            continue
        stalled_deferred.clear()
        t = next(u for u in left if u["id"] == pid); pl = res.get("plan") or {}
        method = pl.get("method")
        t0 = clock(); ok = bool(run(res)); dt_raw = float(clock() - t0); dt = round(dt_raw, 3)
        attempts.append(dict(id=pid, method=method, ledger_before=sorted(led.get(pid, ())), ledger_fallback=bool(pl.get("ledger_fallback")),
                             tier=pl.get("tier"), wall_s=dt, seconds=dt_raw, ok=ok))
        if ok:
            n_placed += 1; left = [u for u in left if u["id"] != pid]
        else:
            fq.record(xy_of(t), cls=t.get("cls"), method=method, wall_s=dt, why="failed")
    gave_ids = fq.prepare(left, xy_of)[2]
    order = list(dict.fromkeys(a["id"] for a in attempts))                  # ISSUE-003d: same part_ledger rows as sort_run (pick = attempts index)
    ledger = [_ledger_row(pid, next((t.get("cls") for t in tracks if t["id"] == pid), None),
                          [dict(pick=j, seconds=a["seconds"], ok=a["ok"], clock="clock") for j, a in enumerate(attempts) if a["id"] == pid],
                          pid in gave_ids) for pid in order]
    return dict(n_placed=n_placed, gave_up=len(gave_ids), gave_up_ids=gave_ids, attempts=attempts, part_ledger=ledger)


def retry_change(fails, xy, yaw_deg, pos_m=0.005, yaw_tol_deg=5.0):
    """What a new attempt changes against the earlier failed attempts of the same part: 'yaw' / 'position' / 'first try';
    None = the same yaw (closing axis, mod 180) AND the same position as an earlier failure -> must not be retried."""
    if not fails:
        return "first try"
    same = lambda f: (abs(((yaw_deg - f["yaw"]) + 90.0) % 180.0 - 90.0) < yaw_tol_deg and math.dist(xy, f["grasp_xy"]) < pos_m)
    if any(same(f) for f in fails if f.get("yaw") is not None):
        return None
    return "yaw" if all(abs(((yaw_deg - f["yaw"]) + 90.0) % 180.0 - 90.0) >= yaw_tol_deg for f in fails if f.get("yaw") is not None) else "position"


def after_cycle(empty_look, error):
    """Sort's decision after one run_live of a class: 'class_end' only when view A found nothing graspable (empty look);
    'recover' after an error (back to view A, then go on); else 'continue'. A failed or abandoned part never ends the class."""
    if error:
        return "recover"
    return "class_end" if empty_look else "continue"


# ------------------------------------------------------------------ ISSUE-001c: DEFAULT_CONFIG -> P (+ the settings record)
CLASS_ENDS_AFTER = "11/10 speed A: view A (shared tracker) counts 0 of the class, or counts it but nothing graspable; one final look over every class before the end"


def apply_config(P, max_cycles, cfg=None):
    """Write the sort() settings into P (the dict select_grasp() / run_live read) and return result.json's settings (G1 shape).
    cfg = DEFAULT_CONFIG unless given. Rule kept from the layered dicts: a switch that is off puts no key in P (as before)."""
    c = DEFAULT_CONFIG if cfg is None else cfg
    st = dict(P_set={k: c[k] for k in _P_SET_KEYS}, P_extra={k: c[k] for k in _P_EXTRA_KEYS},
              variant_by_class=None,                                  # ISSUE-001b: no class override (key kept for readers)
              class_order=list(CLASSES), class_ends_after=CLASS_ENDS_AFTER, max_cycles=max_cycles)
    P.update(st["P_set"]); P.update(st["P_extra"])
    P["chain"] = bool(c["chain_same_class"])                          # 11/10 D
    if P["chain"]:
        P["choose_rank"] = "clear"                                    # the view-A queue: the part with the most room first
    if c["queue"] == "distance":                                      # 11/10 Q1: one queue over every class (chain on: straight to the next part)
        P["queue"] = "distance"; P["chain"] = True; st["queue"] = "distance"
    else:
        P.pop("queue", None)
    for k_ in ("free_corner_limit", "a_free_corner", "leave_slow_a", "report_defer"):
        P.pop(k_, None)                                               # 11/10 Q3: off = no keys
    if c["free_corner_limit"]:
        P["free_corner_limit"] = True; P["a_free_corner"] = float(c["a_free_corner"])
    if c["short_leg_a"]:                                              # a new dict: the configured approach stays as it is
        P["approach"] = dict(P["approach"], a=float(c["approach_a"])); P["leave_slow_a"] = float(c["leave_slow_a"])
    if c["report_defer"]:
        P["report_defer"] = True
    for k_ in _PICK_RULE_KEYS:                                        # R5 A1 / C2 / fix item 2: off = no key in P
        P.pop(k_, None)
        if c[k_]:
            P[k_] = True; st.setdefault("pick_rules", {})[k_] = True
    for k_ in ("keep080", "carry_sag_m"):                             # 11/12 seed 290 O2 + O1: off = no key in P
        P.pop(k_, None)
        if c[k_]:
            P[k_] = c[k_]; st.setdefault("corner290", {})[k_] = c[k_]
    P.pop("tube_width_pct", None)                                     # 11/12 W1: off (None) = no key in P
    if c["tube_width_pct"] is not None:
        P["tube_width_pct"] = float(c["tube_width_pct"]); st["tube_width_pct"] = float(c["tube_width_pct"])
    P.pop("reach_table", None)                                        # 11/11 R5 step 2: off = no key in P
    if c["reach_table"]:
        P["reach_table"] = True; st["reach_table"] = True
    for k_ in _INTEGRATED_KEYS:                                       # 11/17 integration step 7: off = no key in P
        P.pop(k_, None)
        if c[k_]:
            P[k_] = c[k_]
        st[k_] = c[k_]                                                # recorded on and off (the reverse check reads these)
    for k_ in ("recover_unpause", "exception_logs"):                  # 11/11 R1/R3: default on = no key in P (live_pick's default); off is written
        P.pop(k_, None)
        if not c[k_]:
            P[k_] = False; st.setdefault("r13_off", []).append(k_)
    for k_ in ("round_yaw_along_carry", "round_no_wrist_turn"):       # 11/11 Q4: off = no key in P
        P.pop(k_, None)
        if c[k_]:
            P[k_] = True; st.setdefault("q4", {})[k_] = True
    if any(c[k_] for k_ in ("free_corner_limit", "short_leg_a", "report_defer")):
        st["stage3"] = dict({k: c[k] for k in _STAGE3_KEYS}, approach_used=P.get("approach"))
    return st

MFR_KEY = "/persistent/simulation/minFrameRate"


def next_class(order, counts, ended, valid=True):
    """Speed A (pure): classes view A counts 0 now end at once (no empty look); returns (the first class in the fixed order still counted, newly ended).
    11/10 fix: valid=False (the look got fewer usable frames than asked) ends NOTHING -- 'saw nothing' is not 'counted 0' (sort 145729)."""
    if not valid:
        return None, []
    newly = [c for c in order if c not in ended and not counts.get(c)]
    left = [c for c in order if c not in ended and c not in newly]
    return (left[0] if left else None), newly


def final_revisit(order, counts):
    """Speed A (pure): the one look over every class before the end; a class still counted (e.g. hidden before) is picked again."""
    return [c for c in order if counts.get(c)]


def set_steps_while_stopped(n):
    """Speed C, the 11/08 run_spf.py settings (time codes/s = 60/n, minFrameRate = 60/n; physics stays 60 Hz), applied ONLY while the timeline is
    stopped: changed during play (sort 11/10 14:57) PhysX deleted its physics data and every tensor view (the IK follower's) was invalidated.
    Called by apply_layout between its stop and play (the views are rebuilt on play); kept until the next layout. n=1 = back to 60/60.
    Returns the values before / after and the root layer dirty flag (never saved)."""
    import carb, omni.timeline, omni.usd
    tl = omni.timeline.get_timeline_interface(); cs = carb.settings.get_settings(); rl = omni.usd.get_context().get_stage().GetRootLayer()
    if not tl.is_stopped():
        raise RuntimeError("set_steps_while_stopped: the timeline is not stopped (changing it during play invalidates the physics views)")
    info = dict(n=int(n), tcps_before=tl.get_time_codes_per_seconds(), mfr_before=cs.get(MFR_KEY), root_dirty_before=rl.dirty)
    tl.set_time_codes_per_second(60.0 / n); cs.set(MFR_KEY, int(60 / n))
    info.update(tcps=tl.get_time_codes_per_seconds(), mfr=cs.get(MFR_KEY), root_dirty_after=rl.dirty)
    return info


def timeline_steps():
    """The current setting, read only (for the sort result)."""
    import carb, omni.timeline
    tl = omni.timeline.get_timeline_interface(); tc = tl.get_time_codes_per_seconds(); mfr = carb.settings.get_settings().get(MFR_KEY) or 60
    return dict(tcps=tc, mfr=mfr, steps_per_frame=max(1, int(round(60.0 * min(1.0 / tc, 1.0 / mfr)))))


def _acceptance():
    p = os.path.join(SROOT, "tools", "check_acceptance.py"); g = {"__name__": "check_acceptance", "__file__": p}
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g); return g


def split_fails(fq, classes=CLASSES):
    """11/10 Q1 (pure): the one PartFails of the queue -> one per class (records by their 'cls'), so the sort's per-class
    part_fails / abandoned keep their form."""
    out = {}
    for c in classes:
        f = PartFails(); f.records = [r for r in fq.records if r.get("cls") == c]; out[c] = f
    return out


def view_a_reason(c, last):
    """11/10 Q1 (pure, record only): why the arm went back to view A after this part. Lin's three: 'pick failed', 'slip in the tug test',
    'next part within the finger range'; else None (flew straight on), or 'round end' for the last part of a run_live (all done / nothing
    graspable: run_live goes home = view A, then the final check)."""
    why = (c.get("chain") or {}).get("back_to_view_a")
    if why is None and not c.get("ok") and c.get("chain") is None:
        why = "pick failed"
    return why if why is not None else ("round end" if last else None)


def pick_note(doc, res, where):
    """11/11 R5 A1 (record only): run_live's grasp selections (pick_select), one row per class + rounded grasp xy (a part seen again later is
    the same row), with the chosen yaw / tilt or why none."""
    rows = (res or {}).get("pick_select")
    if not rows:
        return
    ps = doc.setdefault("pick_select", dict(rows=[], n_needs_tilt=0, n_no_direction=0))
    for r in rows:
        ch = r.get("chosen") or {}
        ps["rows"].append(dict(where=where, track=r.get("track"), cls=r.get("cls"), chosen_yaw=ch.get("yaw"), tilt=ch.get("tilt", 0) if ch else None,
                               wall_mm=ch.get("wall_mm"), floor_mm=ch.get("floor_mm"), pad_minus_centroid_mm=r.get("pad_minus_centroid_mm"),
                               z_transfer=ch.get("z_transfer"), transit_080=ch.get("transit_080"),
                               n_ok=r.get("n_ok"), why_counts=r.get("why_counts")))
    ps["n_needs_tilt"] = len({(x["cls"], x["track"]) for x in ps["rows"] if x.get("tilt") or (x.get("tilt") == 0 and x.get("transit_080") is False)})   # = the A2 motion (tilt or a lower carry)
    ps["n_no_direction"] = len({(x["cls"], x["track"]) for x in ps["rows"] if x.get("tilt") is None})


def reach_note(doc, res, where):
    """11/11 R5 step 2 (record only): the parts run_live's reach table kept out ("unreachable"), one row per class + table cell (a part seen
    again in a later round / look is the same row; its track id changes)."""
    rows = ((res or {}).get("reach") or {}).get("unreachable")
    if not rows:
        return
    rr = doc.setdefault("reach", dict(unreachable=[], n_unreachable=0))
    for r in rows:
        k = [r.get("cls"), r.get("cell") or r.get("xy")]
        old = next((x for x in rr["unreachable"] if [x.get("cls"), x.get("cell") or x.get("xy")] == k), None)
        if old is None:
            rr["unreachable"].append(dict(r, seen_at=[where]))
        elif where not in old["seen_at"]:
            old["seen_at"].append(where)
    rr["n_unreachable"] = len(rr["unreachable"])


VIEW_A_RETAKES = 3                   # P0-coldstart (Lin 2026-12-14 decision 7): a view-A look without usable frames is retaken in place, at most this many times
VIEW_A_RETAKE_S = 3.0                # scan seconds per retake (module constants, not DEFAULT_CONFIG keys)


VIEW_A_RECOVERY_STEPS = (("D",), ("A", "D"), ("B", "A", "D"))    # P0-2: camera recovery before retake 1 / 2 / 3 (letters: see d455_capture.recover_camera). Live probe 2026-12-16 on a hot Kit
                                                                 # (new render product, 120 app frames without a 3-dim image): A, B and E (render_step) did not wake it, D did in 3 frames; D leads.


def never_saw_3d_image(live):
    """P0-2: True when Live has never had a usable rgb frame (last_rgb_mean None, NaN or < 1)."""
    m = getattr(live, "last_rgb_mean", None)
    try:
        return not (m is not None and float(m) >= 1.0)
    except (TypeError, ValueError):
        return True


async def recover_camera_before_retake(doc, live, at, n):
    """P0-2: retake number n (1-based) of view A and Live never got a 3-dim image -> run VIEW_A_RECOVERY_STEPS[n-1] on its render product (every step
    checked by a direct get_data(); the result is recorded). Returns the record (also appended to doc["camera_recoveries"]), or None when nothing was
    done (Live has seen a frame, or has no camera handles). Annotators that turn out to be the ones giving data replace live.rgb_ann / depth_ann and the registry's."""
    ns = getattr(live, "ns", None); rp = getattr(live, "rp", None)
    if not never_saw_3d_image(live) or not isinstance(ns, dict) or rp is None or "recover_camera" not in ns:
        return None
    steps = VIEW_A_RECOVERY_STEPS[min(n, len(VIEW_A_RECOVERY_STEPS)) - 1]
    try:
        r = await ns["recover_camera"](rp, live.rgb_ann, live.depth_ann, steps)
        if r["rgb"] is not live.rgb_ann:
            live.rgb_ann, live.depth_ann = r["rgb"], r["depth"]
            reg = ns["_registry"](); reg["rgb"], reg["depth"] = r["rgb"], r["depth"]
        rec = dict(at=at, plan="+".join(steps), ok=bool(r["ok"]), steps=r["steps"])
    except Exception as exc:
        rec = dict(at=at, plan="+".join(steps), ok=False, steps=[], error=repr(exc)[:200])
    doc.setdefault("camera_recoveries", []).append(rec)
    return rec


async def retake_view_a(doc, live, Picker, excl, look):
    """P0-coldstart: `look` has no usable frames (look["valid"] False) -> retake in place (same view A, new Picker: scan + confirm_view), at most
    VIEW_A_RETAKES times; every retake is appended to doc["looks"]. Returns the last look; when retakes were made it carries retakes=n, and a look that
    already used all of them is not retaken again (the three call sites may see the same look)."""
    n = int(look.get("retakes") or 0)
    if look.get("valid") or n >= VIEW_A_RETAKES:
        return look
    base = doc["looks"][-1]["at"] if doc.get("looks") else "start"
    while not look.get("valid") and n < VIEW_A_RETAKES:
        n += 1; t_l = time.time(); pk = Picker()
        rec = await recover_camera_before_retake(doc, live, f"{base} retake {n}", n)            # P0-2: no 3-dim image ever -> change the camera state first
        await pk.scan(live, None, 0.6, VIEW_A_RETAKE_S); look = await pk.confirm_view(live, exclude=excl)
        extra = dict(camera_recovery=rec) if rec is not None else {}
        doc["looks"].append(dict(at=f"{base} retake {n}", scan_wall_s=round(time.time() - t_l, 2), **extra, **look))
    fcs = doc.get("final_checks") or []
    if look.get("valid") and str(base).startswith("final") and fcs and not fcs[-1].get("look_valid", True):
        counts_ = look.get("counts") or {}                                       # S2h: the final check was recorded from the blind look; keep the record the same as the rescuing look (all three fields)
        fcs[-1].update(look_valid=True, counts=counts_, revisit=final_revisit(list(CLASSES), counts_))
    return dict(look, retakes=n)


def _finite_or_none(v):
    """S2h: json.dump writes NaN as a non-standard token; a mean that could not be computed is recorded as None."""
    try:
        return v if v is None or math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def view_a_blind_end(doc, live, look):
    """P0-coldstart: the end reason for a look without usable frames after all retakes; doc["view_a_blind"] = that look + the diagnosis."""
    last = doc["looks"][-1]
    blind = dict(last); blind["live_errors"] = [str(e) for e in list(getattr(live, "errors", None) or [])[-20:]]
    blind["proc_log_len"] = len(getattr(live, "proc_log", None) or []); blind["last_rgb_mean"] = _finite_or_none(getattr(live, "last_rgb_mean", None))
    blind["retakes"] = int(look.get("retakes") or 0)
    blind["camera_recoveries"] = list(doc.get("camera_recoveries") or [])           # P0-2: each recovery step and its get_data() check (render_step strings are inside)
    ns = getattr(live, "ns", None); info = ns.get("array_info") if isinstance(ns, dict) else None
    for key, attr in (("last_rgb_shape", "rgb_ann"), ("last_depth_shape", "depth_ann")):
        blind[key] = info(getattr(live, attr)) if info is not None and getattr(live, attr, None) is not None else None
    try:
        blind["rp_enabled_requested"] = ns["_registry"]().get("enabled_req") if isinstance(ns, dict) else None     # the last state asked of the render product (it has no getter)
    except Exception:
        blind["rp_enabled_requested"] = None
    doc["view_a_blind"] = blind
    return f"view A saw no usable frames (看不到畫面): {look.get('frames')} of {look.get('k')} frames at look '{last['at']}'"


async def queue_sort(doc, live, oc, va, Picker, names, look, max_cycles, w, fq):
    """11/10 Q1, DEFAULT_CONFIG["queue"] = "distance" (Lin 11/10): at view A every part (any class) in one queue, nearest to the arm base first; one
    part after another, each to the bin of its YOLO class, straight from the bin to the next part; back to view A in the middle only after a
    failed pick, a slip in the tug test or when the next part lies within this grasp's finger range (run_live chain_after_place). When the
    round is done (run_live home = view A) the look there is the final check; parts still counted -> a new round (new queue).
    Ends: counted 0 (valid look), a round that picked nothing, max_cycles, or a look without usable frames. Returns (end_reason, n_cyc).
    One PartFails (fq) for every class: MAX_ATTEMPTS (3) failures -> gave_up, not counted (as the class flow; ISSUE-003c)."""
    s = _state(); n_cyc = 0; rnd = 0; empty_s2_retries = 0
    excl_q = lambda tk: fq.gave_up(tk["center"][:2])                    # ISSUE-003c: was >= 2 failures; now MAX_ATTEMPTS (gave_up)
    live.count_exclude = excl_q
    doc["queue_rounds"] = []
    while True:
        if not look.get("valid"):
            look = await retake_view_a(doc, live, Picker, excl_q, look)           # P0-coldstart: retake in place before giving up
        if not look.get("valid"):
            return view_a_blind_end(doc, live, look), n_cyc
        counts = look["counts"]; total = sum(int(v or 0) for v in counts.values())
        if total == 0:
            for c in CLASSES:
                doc["class_ends"][c] = dict(why="queue: view A count 0", n=0, look=len(doc["looks"]) - 1, look_valid=True)
            return None, n_cyc
        if n_cyc >= max_cycles:
            return f"max_cycles {max_cycles}", n_cyc
        rnd += 1
        pk = Picker(); pk.names = names; pk.dest = None; pk.dest_cls = None; pk.bin_log = []
        pk.use_bin(CLASSES[0])                                                 # a start bin for run_live; every part switches to its own
        doc["progress"] = f"queue round {rnd}"; w()
        t0 = time.time()
        max_picks_ = max(total, max_cycles - n_cyc)
        try:
            res = await pk.run_live(None, max_picks=max_picks_, rec=True, failed_keys=fq, live=live)
        except Exception:
            res = dict(error=traceback.format_exc())
        reach_note(doc, res, f"queue round {rnd}")                             # 11/11 R5 step 2 (record; nothing when the switch is off)
        pick_note(doc, res, f"queue round {rnd}")                              # 11/11 R5 A1 (record; nothing when the switches are off)
        if pk.dest_cls is not None:
            s["maps"][pk.dest_cls] = getattr(builtins, "_lab_basket", None)      # the last bin's map stored back
        cyc = res.get("cycles") or []
        doc["queue_rounds"].append(dict(round=rnd, counts=dict(counts), max_picks=max_picks_, run_dir=res.get("run_dir"), arm_base_xy=res.get("arm_base_xy"),
                                        bins=pk.bin_log, n_picks=len(cyc), wall_s=round(time.time() - t0, 2)))
        if not cyc and not res.get("error"):                                   # counted at view A but nothing graspable
            ev = res.get("events", [])
            ng = next((e for e in ev if e["name"] == "nothing_graspable"), {}); sd = next((e for e in ev if e["name"] == "scan_done"), {})
            doc["empty_looks"].append(dict(cls="queue", wall_s=round(time.time() - t0, 2), events=[e["name"] for e in ev][-3:], run_dir=res.get("run_dir"),
                                           n_target=sd.get("n_target"), n_tracks=sd.get("n_tracks"), skipped=ng.get("skipped")))
            if hasattr(fq, "deferred") and fq.deferred and empty_s2_retries < 1:
                empty_s2_retries += 1
                fq.clear_deferred()
                look = await pk.confirm_view(live, exclude=excl_q)
                doc["looks"].append(dict(at=f"after empty deferred round {rnd}", **look))
                doc["part_fails"] = {c: f.records for c, f in split_fails(fq).items()}; w()
                continue
            for c in CLASSES:
                doc["class_ends"][c] = dict(why="view A: counted but nothing graspable", n=counts.get(c, 0), skipped=ng.get("skipped")) if counts.get(c) else \
                    dict(why="queue: view A count 0", n=0, look=len(doc["looks"]) - 1, look_valid=True)
            return "queue: counted at view A but nothing graspable", n_cyc
        if cyc:
            empty_s2_retries = 0
        pieces = split_run_live(res)
        for ip_, sub in enumerate(pieces):
            n_cyc += 1
            c0 = (sub.get("cycles") or [{}])[0]; cls = c0.get("cls")
            row = summarize(sub, cls); row["run_live_wall_s"] = round(time.time() - t0, 2); row["total_sim_s"] = res.get("total_sim_s") if ip_ == 0 else 0.0
            row["joint_peak_ratio"] = round(float(getattr(pk, "jpeak", float("nan"))), 3); row["joint_peak_at"] = getattr(pk, "jpeak_at", None)
            row["joint_peak_err"] = getattr(pk, "jpeak_err", None); row["target_name"] = (getattr(pk, "target_names", {}) or {}).get(c0.get("tid"), getattr(pk, "target_name", None))
            row["joint_peak_posdiff"] = round(float(getattr(pk, "jpeak_posdiff", float("nan"))), 3); row["joint_peak_posdiff_at"] = getattr(pk, "jpeak_posdiff_at", None)   # ISSUE-002b record only
            tn = row["target_name"]
            row["physical_target_in_dest"] = bool(tn and (row.get("in_dest_after") or {}).get(tn))      # report only (principle 19)
            row["system_ok"] = bool(sub.get("cycles") and c0.get("ok"))
            row["retry_change"] = c0.get("retry_change")
            row["confirm_used"] = res.get("confirm") if ip_ == 0 else None; row["open_skipped_deg"] = res.get("open_skipped_deg") if ip_ == 0 else None
            row["piece"] = dict(index=ip_, of=len(pieces))
            if getattr(pk, "report_timing", None) is not None and ip_ == 0:
                row["report_timing"] = pk.report_timing                     # 11/10 Q3 report_defer: run_live bookkeeping times (s since run_live entry)
            qi = c0.get("queue") or {}
            row["queue"] = dict(round=rnd, pos=qi.get("pos"), of=qi.get("of"), dist_m=qi.get("dist_m"), cls=cls, conf=c0.get("conf"), dest=qi.get("dest"),
                                deferred=qi.get("deferred"), bin_switched=qi.get("bin_switched"), chained_in=qi.get("chained_in"), base_xy=qi.get("base_xy"), next_touch=c0.get("next_touch"),
                                view_a=view_a_reason(c0, ip_ == len(pieces) - 1), turn_wall_s=row.get("turn_wall_s"), legs=row.get("legs"))
            try:                                                                # report only: every part's PhysX pose after this run_live
                row["poses_after"] = {n: [round(v, 5) for v in part_pose(n)] for n in names}
            except Exception as e:
                row["poses_after"] = repr(e)
            doc["picks"].append(row)
        if res.get("error"):                                                    # as the class flow: back to view A, then go on
            back, d_m = await back_to_view_a(oc, va, pk)
            if doc["picks"]:
                doc["picks"][-1]["recovery"] = dict(back_at_view_a=back, tcp_dist_mm=None if d_m is None else round(1000 * d_m, 1))
            if not back:
                return f"queue: error and could not return to view A ({_err_line(res.get('error'))})", n_cyc
        t_l = time.time(); look = await pk.confirm_view(live, exclude=excl_q)       # the round is done, back at view A: the final check
        left = sum(int(v or 0) for v in look["counts"].values())
        at = f"final {rnd}" if (left == 0 or not look.get("valid")) else f"after cycle {n_cyc} (queue round {rnd})"
        doc["looks"].append(dict(at=at, **look))
        if at.startswith("final"):
            doc["final_checks"].append(dict(counts=look["counts"], revisit=[c for c in CLASSES if look["counts"].get(c)], wall_s=round(time.time() - t_l, 2),
                                            look_valid=bool(look.get("valid"))))
        if doc["picks"]:
            doc["picks"][-1]["look_after"] = dict(wall_s=look["wall_s"], frames=look["frames"], decision=look["decision"], counts=look["counts"])
        doc["part_fails"] = {c: f.records for c, f in split_fails(fq).items()}; w()


END_LABELS = {"放對箱（物理真值）": "right bin", "每件一輪牆上時鐘": "per-item time", "關節峰值": "joint peak"}   # 11/12 supervisor: the console is English


def end_lines(doc, n_parts, path):
    """11/12 (Lin: "print the right-bin count first"; console text only -- doc, passed and check_acceptance unchanged). The lines sort() prints at
    the end: (1) the physical result + the time per part (whole sort's wall clock / parts), (2) the target check (doc["passed"]) naming what did
    not pass (doc["acceptance"]["rows"] names; thresholds / the right-bin count / an acceptance error), then the old system / per-item / rules /
    reach / result lines as before. Pure."""
    ph = doc.get("physical") or {}; wc = doc.get("wall_clock") or {}
    t_ = (wc["t_end"] - wc["t_start"]) / n_parts if n_parts and wc.get("t_end") is not None and wc.get("t_start") is not None else None
    out = [f"sort: {ph.get('right_bin')}/{n_parts} parts in the right bin (left in basket {len(ph.get('left_in_source') or [])}, "
           f"wrong bin {len(ph.get('wrong_bin') or [])}, elsewhere {len(ph.get('elsewhere') or [])}); "
           + (f"{t_:.1f} s per part (whole sort / parts)" if t_ is not None else "time per part n/a")]
    acc = doc.get("acceptance") or {}; why = []
    if acc.get("error"):
        why.append("acceptance error")
    why += [END_LABELS.get(r["name"], r["name"]) for r in acc.get("rows") or [] if not r.get("ok")]   # English label; unknown names as they are
    if acc.get("threshold_problems"):
        why.append("thresholds: " + "; ".join(map(str, acc["threshold_problems"])))
    if (ph.get("right_bin") != n_parts or not n_parts) and "right bin" not in why:
        why.append("right bin")
    p_ = doc.get("passed")
    if p_ is None:
        out.append("target check: see tools/scoreboard.py")
    else:
        out.append("target check: " + ("PASSED" if p_ else "NOT PASSED" + (f" ({', '.join(why)})" if why else "")))
    walls = [p.get("turn_wall_s") for p in doc["picks"]]
    out.append(f"  system  : {doc['system']['end_reason']}; {doc['system']['system_ok_cycles']}/{doc['system']['cycles']} cycles ok")
    out.append(f"  per item wall s (view A decision -> back at view A): {walls}; joint peak {[p.get('joint_peak_ratio') for p in doc['picks']]}")
    cyc_ = [c for p in doc["picks"] for c in p.get("cycles") or []]
    if any("jam" in c or "place_z_map" in c for c in cyc_):                  # 11/15 task-10 (only when a lab/place_by_map switch is on): printed apart, never a stop
        jam_ = [c for c in cyc_ if c.get("jam")]; zr_ = [c["place_z_map"]["raise_mm"] for c in cyc_ if c.get("place_z_map")]
        out.append(f"  place   : jammed (a placed part moved > 10 mm / 10 deg during a place) {len(jam_)}/{sum(1 for c in cyc_ if 'jam' in c)} places, parts moved "
                   f"{sum(len(c['jam']) for c in jam_)}; place raised by the bin map {sum(1 for z in zr_ if z > 0)}/{len(zr_)} (max {max(zr_) if zr_ else 0} mm); "
                   f"verified {sum(1 for c in cyc_ if c.get('place_verified') is True)}/{sum(1 for c in cyc_ if c.get('holding_at_place'))}")
    if any("place_lowest" in c for c in cyc_):                               # 11/16 W11 (only when place_lowest is on): printed apart, never a stop
        lw_ = [c["place_lowest"] for c in cyc_ if c.get("place_lowest")]; fin_ = [x.get("final") or {} for x in lw_]
        out.append(f"  lowest  : {len(lw_)} places; decided on a fresh map {sum(1 for x in lw_ if x.get('decisions'))}/{len(lw_)}; outline inside the wall "
                   f"{sum(1 for f in fin_ if (f.get('margin_mm') or -1) >= 0)}/{len(fin_)}; stalled -> opened there {sum(1 for c in cyc_ if c.get('place_stall'))}; "
                   f"over the bin -> open wall s {[x.get('over_bin_to_release_wall_s') for x in lw_]}; "
                   f"wrist j6 margin to +-210 at the release (min) {min([x['j6_margin_deg'] for x in lw_ if isinstance(x.get('j6_margin_deg'), (int, float))] or [None]) if any(isinstance(x.get('j6_margin_deg'), (int, float)) for x in lw_) else None}")
    if doc.get("pick_select"):                                                # 11/11 R5 A1
        out.append(f"  rules   : needs a tilted grasp {doc['pick_select']['n_needs_tilt']}, no rule-compliant direction {doc['pick_select']['n_no_direction']} (track ids)")
    if doc.get("reach"):                                                      # 11/11 R5 step 2
        out.append(f"  reach   : {doc['reach']['n_unreachable']} part(s) the reach table kept out: {[(r['cls'], r.get('cell'), r['mode']) for r in doc['reach']['unreachable']]}")
    for g_ in doc.get("gave_up") or []:                                       # ISSUE-003h Q4-3: one human line per gave_up part
        out.append(f"  gave_up: {g_.get('id')} cls={g_.get('cls')} why={g_.get('why')}")
    if doc.get("gave_up_history"):                                           # spec03-003b (g): the old position records, kept (not a gave_up)
        out.append(f"  gave_up_history: {len(doc['gave_up_history'])} old position record(s) kept; physical gave_up {len(doc.get('gave_up') or [])}")
    gs_ = doc.get("gave_up_scope")                                           # spec03-runA S1: parts the layout left outside, always named (also [])
    if isinstance(gs_, dict):
        so_ = list(gs_.get("started_outside") or [])
        out.append(f"  started_outside: {len(so_)} part(s) settled outside the basket before the sort (not scored): {so_}")
    elif doc.get("gave_up_error"):
        out.append("  started_outside: n/a (gave_up_scope missing: gave_up_error)")
    wcn = doc.get("wall_contact")                                             # wall-contact ruler (record only): only with a real count, never a fake 0
    if isinstance(wcn, dict) and wcn.get("ok") is True:
        k_ = ("total_wall_contacts", "arm_wall_contacts", "held_part_wall_contacts", "picks_with_wall_contact", "arm_floor_contacts")
        if all(isinstance(wcn.get(x), int) for x in k_):
            out.append("wall contacts: total={} arm={} held={} picks={} arm_floor={}".format(*[wcn[x] for x in k_]))
    out.append(f"  result: {path}")
    return out


async def sort_run(ns, base, max_cycles=None):
    """ns = the lab namespace (lab/api2._load_lab + this file); base = grasp/api namespace (_load). Runs inside _schedule()."""
    if getattr(builtins, "_arm310d_ik_drag_mode", False):                  # 0b-B15b: manual-drag switch is on -> never start (also guards a direct MCP call)
        print("[refused] 手動拖曳模式開著，請先 drag_off()")
        return dict(state="refused", refused=True, passed=False, why="手動拖曳模式開著，請先 drag_off()")
    s = _state(); lay = s.get("layout")
    if lay and lay.get("sorted_at"):                                       # FIX-2 (Lin 11/26 A): one sort per layout, never overwrite its record
        print(f"ERROR sort(): this layout was already sorted at {lay['sorted_at']}; its record stays in {lay.get('run_dir')}. "
              "Call layout() first to sort again.")
        return dict(refused=True, passed=False, run_dir=lay.get("run_dir"), sorted_at=lay["sorted_at"])
    if lay:
        lay["sorted_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    names = [p["name"] for p in lay["parts"]] if lay else part_names()
    n_parts = len(names); max_cycles = max_cycles or 3 * n_parts           # guard against an endless loop only (recorded, not a failure)
    run = (lay or {}).get("run_dir") or os.path.join(SOUT, datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "_nolayout")
    os.makedirs(run, exist_ok=True); path = os.path.join(run, "result.json")
    _reset_boxes()                                                        # 0b-B15-final: static basket / bin boxes read once here
    settings = apply_config(ns["P"], max_cycles)                          # ISSUE-001c: DEFAULT_CONFIG -> P in one place (pure dict work)
    doc = dict(task="sort", version=SORT_VERSION, started=datetime.datetime.now().isoformat(timespec="seconds"), done=False,
               seed=(lay or {}).get("seed"), count=n_parts, parts=names, settings=settings,
               picks=[], empty_looks=[], system={}, physical={})

    def w():
        doc["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
        json.dump(doc, open(path + ".tmp", "w"), indent=1, default=str); os.replace(path + ".tmp", path)
    w(); t_sort = time.time(); end_reason = None; live = None
    jlog = []                                                                   # ISSUE-002d0: per-frame joint rows of every picker (record only)
    view_a_log = []; doc["view_a_open_check"] = view_a_log                      # S2a-2: every view-A open check (record only)
    wall = None; wall_err = None                                                # spec-02: PhysX wall contacts of the whole sort (record only)
    try:
        wall = _load_wall_counter()["WallContactCounter"](); wall.start()
    except Exception:
        wall_err = traceback.format_exc()
        try:
            if wall is not None:
                wall.stop()
        except Exception:
            wall_err += traceback.format_exc()
        wall = None
    truth_probe.on_run_start(doc, scope="sort")                                 # B04b: bin contacts record (scoreboard only; nothing comes back)
    try:
        oc = base["_load"]("features/camera/one_click.py"); va = oc["_view_poses"]()[0]
        await to_pose(oc, va["position_m"], va["quaternion_wxyz"])          # home = view A (D7: decide there, come back there)
        doc["speed"] = dict(timeline_steps(), set_by="layout (while stopped)", layout_steps=((lay or {}).get("applied") or {}).get("steps"))   # 11/10 speed C: read only here
        import omni.timeline
        doc["tl_start"] = omni.timeline.get_timeline_interface().get_current_time()
        Picker = make_class(ns["LivePicker"], jlog, wall); Picker.view_a_log = view_a_log; n_cyc = 0; fails = {c: PartFails() for c in CLASSES}; doc["part_fails"] = {}
        doc.update(looks=[], class_ends={}, final_checks=[])
        live = ns["Live"](oc); live.fp_diag = bool(ns["P"].get("outline_diag")); await live.start()     # 11/10 speed B: one Live for the whole sort
        excl = lambda tk: fails[tk["class_name"]].gave_up(tk["center"][:2]) if tk["class_name"] in fails else False   # ISSUE-003c: was >= 2
        live.count_exclude = excl                                              # abandoned parts are not counted (else a class would never end)
        pk0 = Picker(); t_l = time.time(); await pk0.scan(live, None, 0.6, 3.0); look = await pk0.confirm_view(live, exclude=excl)
        doc["looks"].append(dict(at="start", scan_wall_s=round(time.time() - t_l, 2), **look))
        look = await retake_view_a(doc, live, Picker, excl, look); counts = look["counts"]; ended = set(); finals = 0       # P0-coldstart: first look blind -> retake in place (max 3)
        while True:
            if DEFAULT_CONFIG["queue"] == "distance":                               # 11/10 Q1: the queue over every class instead of the class loop below
                fq = PartFails(); end_reason, n_cyc = await queue_sort(doc, live, oc, va, Picker, names, look, max_cycles, w, fq)
                fails = split_fails(fq); doc["part_fails"] = {c: f.records for c, f in fails.items()}; w(); break
            if not look.get("valid"):                                          # 11/10 fix: a look without usable frames ends nothing; P0-coldstart: retake in place first, then stop and say so
                look = await retake_view_a(doc, live, Picker, excl, look); counts = look["counts"]
            if not look.get("valid"):
                end_reason = view_a_blind_end(doc, live, look); break
            cls, newly = next_class(list(CLASSES), counts, ended, valid=look.get("valid", False))
            for c in newly:                                                    # 11/10 speed A: counted 0 at view A -> ended, no empty look
                ended.add(c); doc["class_ends"][c] = dict(why="view A count 0", n=0, look=len(doc["looks"]) - 1, look_valid=True)
            if cls is None:
                if finals >= DEFAULT_CONFIG["final_checks_max"]:
                    break
                finals += 1; t_l = time.time(); pkf = Picker()
                await pkf.scan(live, None, 0.6, 3.0); look = await pkf.confirm_view(live, exclude=excl)
                doc["looks"].append(dict(at=f"final {finals}", scan_wall_s=round(time.time() - t_l, 2), **look)); counts = look["counts"]
                rv = final_revisit(list(CLASSES), counts); doc["final_checks"].append(dict(counts=counts, revisit=rv, wall_s=round(time.time() - t_l, 2), look_valid=bool(look.get("valid"))))
                w()
                if not look.get("valid"):
                    continue                                                    # the top of the loop stops with 'no usable frames'
                if not rv:
                    break
                for c in rv:
                    ended.discard(c); doc["class_ends"].pop(c, None)
                continue
            if n_cyc >= max_cycles:
                end_reason = f"max_cycles {max_cycles}"; break
            fk = fails[cls]
            pk = Picker(); pk.dest = BINS[cls]; pk.names = names
            builtins._lab_basket = s["maps"].get(cls); builtins._lab_basket_empty = cls not in s["maps"]   # one remembered map per bin
            doc["progress"] = f"{cls} cycle {n_cyc + 1}"; w()
            t0 = time.time()
            try:
                res = await pk.run_live(cls, max_picks=max(1, int(counts.get(cls) or 1)) if DEFAULT_CONFIG["chain_same_class"] else 1, rec=True, failed_keys=fk, live=live)
            except Exception:
                res = dict(error=traceback.format_exc())
            reach_note(doc, res, cls)                                            # 11/11 R5 step 2 (record; nothing when the switch is off)
            pick_note(doc, res, cls)                                             # 11/11 R5 A1 (record; nothing when the switches are off)
            s["maps"][cls] = getattr(builtins, "_lab_basket", None)
            cyc = res.get("cycles") or []
            act = after_cycle(empty_look=not cyc, error=res.get("error"))
            if act == "class_end":                                             # counted at view A but nothing graspable
                ev = [e["name"] for e in res.get("events", [])]
                sd = next((e for e in res.get("events", []) if e["name"] == "scan_done"), {})
                ng = next((e for e in res.get("events", []) if e["name"] == "nothing_graspable"), {})
                doc["empty_looks"].append(dict(cls=cls, wall_s=round(time.time() - t0, 2), events=ev[-3:], run_dir=res.get("run_dir"),
                                               n_target=sd.get("n_target"), n_tracks=sd.get("n_tracks"), skipped=ng.get("skipped")))
                ended.add(cls); doc["class_ends"][cls] = dict(why="view A: counted but nothing graspable", n=counts.get(cls), skipped=ng.get("skipped"))
            else:
                pieces = split_run_live(res)                                    # 11/10 D: one record per pick (one piece when max_picks = 1)
                for ip_, sub in enumerate(pieces):
                    n_cyc += 1
                    row = summarize(sub, cls); row["run_live_wall_s"] = round(time.time() - t0, 2); row["total_sim_s"] = res.get("total_sim_s") if ip_ == 0 else 0.0
                    row["joint_peak_ratio"] = round(float(getattr(pk, "jpeak", float("nan"))), 3); row["joint_peak_at"] = getattr(pk, "jpeak_at", None)
                    tid_ = ((sub.get("cycles") or [{}])[0]).get("tid")
                    row["joint_peak_err"] = getattr(pk, "jpeak_err", None); row["target_name"] = (getattr(pk, "target_names", {}) or {}).get(tid_, getattr(pk, "target_name", None))
                    row["joint_peak_posdiff"] = round(float(getattr(pk, "jpeak_posdiff", float("nan"))), 3); row["joint_peak_posdiff_at"] = getattr(pk, "jpeak_posdiff_at", None)   # ISSUE-002b record only
                    tn = row["target_name"]
                    row["physical_target_in_dest"] = bool(tn and (row.get("in_dest_after") or {}).get(tn))      # report only (principle 19)
                    row["system_ok"] = bool(sub.get("cycles") and sub["cycles"][0].get("ok"))
                    row["retry_change"] = getattr(pk, "retry_info", None) if len(pieces) == 1 else ((sub.get("cycles") or [{}])[0]).get("retry_change")
                    row["confirm_used"] = res.get("confirm") if ip_ == 0 else None; row["open_skipped_deg"] = res.get("open_skipped_deg") if ip_ == 0 else None
                    row["piece"] = dict(index=ip_, of=len(pieces))
                    if getattr(pk, "report_timing", None) is not None and ip_ == 0:
                        row["report_timing"] = pk.report_timing             # 11/10 Q3 report_defer: run_live bookkeeping times (s since run_live entry)
                    try:                                                        # report only: every part's PhysX pose after this run_live (top-view review)
                        row["poses_after"] = {n: [round(v, 5) for v in part_pose(n)] for n in names}
                    except Exception as e:
                        row["poses_after"] = repr(e)
                    doc["picks"].append(row)
                if act == "recover":                                            # 11/10: an error (e.g. a leg too slow): back to view A, then go on
                    back, d_m = await back_to_view_a(oc, va, pk)
                    doc["picks"][-1]["recovery"] = dict(back_at_view_a=back, tcp_dist_mm=None if d_m is None else round(1000 * d_m, 1))
                    if not back:
                        end_reason = f"{cls}: error and could not return to view A ({_err_line(res.get('error'))})"
            if end_reason:
                doc["part_fails"] = {c: f.records for c, f in fails.items()}; w(); break
            t_l = time.time(); look = await pk.confirm_view(live, exclude=excl)          # back at view A: confirm the tracks, count every class
            doc["looks"].append(dict(at=f"after cycle {n_cyc} ({cls})", **look)); counts = look["counts"]
            if doc["picks"] and act != "class_end":
                doc["picks"][-1]["look_after"] = dict(wall_s=look["wall_s"], frames=look["frames"], decision=look["decision"], counts=counts)
            doc["part_fails"] = {c: f.records for c, f in fails.items()}; w()
        doc["abandoned"] = {c: f.abandoned() for c, f in fails.items()}
        doc["gave_up"] = [g for f in fails.values() for g in f.gave_up_list()]   # ISSUE-003c: new field (abandoned / part_fails keep their form)
        end_reason = end_reason or "loop finished: every class ended"
    except Exception:
        doc["error"] = traceback.format_exc(); end_reason = "exception"
    finally:
        try:
            if live is not None:
                await live.stop()
        except Exception:
            doc.setdefault("cleanup_errors", []).append(traceback.format_exc())
        truth_probe.on_run_end(doc, run, scope="sort")                       # B04b: write bin_contacts.json next to each live truth_watch.json
        doc["wall_contact"] = write_wall_contacts(run, wall, wall_err)          # spec-02: stop + summary here; every episode in wall_contacts.json
        try:                                                                    # 11/10 speed C: sim time of the sort = run_live clocks + view-A looks (+ timeline difference)
            import omni.timeline
            doc["sim_time"] = dict(run_live_sum_s=round(sum(p.get("total_sim_s") or 0 for p in doc["picks"]) + sum(l.get("sim_s") or 0 for l in doc.get("looks", [])), 2),
                                   timeline_s=None if doc.get("tl_start") is None else round(omni.timeline.get_timeline_interface().get_current_time() - doc["tl_start"], 2))
        except Exception:
            doc["sim_time"] = dict(error=traceback.format_exc())
        try:
            boxes = _boxes(); fin = {}
            doc["bin_boxes"] = {k: [[round(float(v), 4) for v in c] for c in bx] if isinstance(bx, (list, tuple)) else str(bx) for k, bx in boxes.items()}   # 11/10 P5: record only
            for n in names:
                p = part_pose(n); fin[n] = dict(xyz=[round(v, 4) for v in p[:3]], at=where_is(p, boxes))
            want = {c: BINS[c].rsplit("/", 1)[-1] for c in CLASSES}
            cls_of = lambda n: next(c for c in CLASSES if n.startswith(c + "_"))
            right = [n for n in names if fin[n]["at"] == want[cls_of(n)]]
            doc["physical"] = dict(n=n_parts, right_bin=len(right), wrong_bin=[n for n in names if fin[n]["at"] in want.values() and n not in right],
                                   left_in_source=[n for n in names if fin[n]["at"] == "source"], elsewhere=[n for n in names if fin[n]["at"] == "elsewhere"],
                                   final=fin, note="PhysX truth, report only (never used by the arm)")
        except Exception:
            doc["physical"] = dict(error=traceback.format_exc())
        try:                                                                    # ISSUE-003d: per-part seconds / retries (abandoned / part_fails keep their form)
            doc["part_ledger"] = build_part_ledger(doc)
        except Exception:
            doc["part_ledger_error"] = traceback.format_exc()
        try:                                                                    # spec03-003b (g): gave_up = the physical fact; old records -> gave_up_history
            fq_ = locals().get("fails")
            if "gave_up" not in doc and fq_:
                doc["gave_up"] = [g for f in fq_.values() for g in f.gave_up_list()]
            apply_physical_gave_up(doc, names, started_outside(lay))
        except Exception:
            doc["gave_up_error"] = traceback.format_exc()
        try:                                                                    # 11/10 stage 0: system counts (spec03-003b (g): abandoned / gave_up = physical)
            hc = honest_counts(dict(doc, physical=None))
            hc["gave_up"] = len(doc.get("gave_up") or []) if "gave_up_error" not in doc else None
            hc["gave_up_history"] = len(doc.get("gave_up_history") or [])
        except Exception:
            hc = dict(error=traceback.format_exc(), autonomous_complete=False, end_reason="honest_counts failed")
        doc["system"] = dict(stop=end_reason, end_reason=hc.get("end_reason"), autonomous_complete=bool(hc.get("autonomous_complete")),
                             counts=hc, cycles=len(doc["picks"]), system_ok_cycles=sum(1 for p in doc["picks"] if p.get("system_ok")),
                             sort_wall_s=round(time.time() - t_sort, 1))
        doc["wall_clock"] = dict(t_start=t_sort, t_end=time.time(), clock="time.time()")          # 11/10 P5: start / end on the same clock (record only)
        doc["passed"] = None                                                       # R6/Q5 (Lin 2026-12-16): old acceptance-based passed removed; tools/scoreboard.py is the sole judge
        doc["joint_log"] = write_joint_log(run, jlog)                          # ISSUE-002d0: written once at the run end (record only)
        doc["done"] = True; w()
        for line_ in end_lines(doc, n_parts, path):                            # 11/12 Lin "print the right-bin count first" (console text only)
            print(line_)
    return dict(passed=doc["passed"], right_bin=doc.get("physical", {}).get("right_bin"), n=n_parts, result=path)
