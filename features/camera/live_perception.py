"""features/camera/live_perception.py -- video mode: the wrist D455 stays on, every rendered frame goes through YOLO + depth, and
object class / confidence / world position are kept up to date in a tracker while the arm moves.

Pieces
  LiveCam    render product always on; annotators rgb + depth.  0b-B15-final: the camera pose of a frame = FK of the reported joint angles
             (arm_pose.camera(q)); q is the angle read CAM_FK_LAG_FRAMES app frames before the frame is taken (image / joint-angle alignment)
  worker     (thread) PNG -> /dev/shm, YOLO (lab/yolo_live.py, port 18778), depth -> world, per-object estimate
  Tracker    world-frame tracks (class vote, running median of the centre), poll with live.tracks()
Use:  live = Live(oc); await live.start(); ... live.tracks("sphere") ...; await live.stop()
"""
import asyncio, builtins, concurrent.futures, json, math, os, socket, subprocess, sys, time
import numpy as np

def _project_root():
    """Project root: parent of lab/ when loaded with __file__ set, else parent of the folder holding the open scene."""
    f = globals().get("__file__")
    if f:
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(f))))
    import omni.usd
    return os.path.dirname(os.path.dirname(os.path.abspath(omni.usd.get_context().get_stage().GetRootLayer().realPath)))


ROOT = _project_root()
LIVE_PORT = 18778
SHM = "/dev/shm/nhc_live"
CAM_FK_LAG_FRAMES = 2      # 0b-B15-final: the frame is paired with the joint angles read this many app frames earlier.  Measured (tools/cam_lag_probe.py, camera peak 0.60 m/s): FK camera vs rendered camera error k=0 13.2 mm mean / 18.9 max, k=1 6.7 / 10.0, k=2 0.0005 / 0.0009 mm (angle 4e-5 deg), k=3 6.8 / 10.0


def _req(obj, timeout=10):
    s = socket.create_connection(("127.0.0.1", LIVE_PORT), timeout=3); s.settimeout(timeout)
    try:
        d = json.dumps(obj).encode(); s.sendall(len(d).to_bytes(4, "big") + d)
        head = b""
        while len(head) < 4:
            head += s.recv(4 - len(head))
        n = int.from_bytes(head, "big"); buf = bytearray()
        while len(buf) < n:
            buf.extend(s.recv(n - len(buf)))
        return json.loads(buf)
    finally:
        s.close()


def _steps_per_frame():
    """Same as lab/fast_pick.physics_steps_per_frame (sim frames of 1/60 s per app frame)."""
    import carb, omni.timeline
    tc = omni.timeline.get_timeline_interface().get_time_codes_per_seconds()
    mfr = carb.settings.get_settings().get("/persistent/simulation/minFrameRate") or 60
    return max(1, int(round(60.0 * min(1.0 / tc, 1.0 / mfr))))


def box_class(d):
    """cube vs cuboid from the depth dimensions (independent of YOLO). Catalog: a cube has height = both top edges (40/50/60 mm); every cuboid is 60 mm long and lies on its
    30 / 40 / 20 mm side, so its height is never its long top edge. Uses the long top edge and the height only: a neighbour touching the block can clip the SHORT
    top edge (a 60 mm cube measured 60 x 46.6), but not the height. Measured with depth: top edges and heights within 1 mm of the stage truth (class_eval_c1.json)."""
    top, h = d.get("top_face_size_mm"), d.get("height_mm")
    if not top or not h:
        return None
    long_, short_ = float(top[0]), float(top[1])
    if long_ <= 0 or h <= 0:
        return None
    return "cube" if abs(h - long_) <= 0.12 * long_ and short_ >= 0.55 * long_ else "cuboid"


def _min_rect(xy):
    import cv2
    m = xy.mean(0); (cx, cy), (w, h), ang = cv2.minAreaRect(((xy - m) * 1000.0).astype(np.float32))
    L, S, yl = (w, h, ang) if w >= h else (h, w, ang + 90.0)
    return m + np.array([cx, cy]) / 1000.0, L / 1000.0, S / 1000.0, ((yl + 90.0) % 180.0) - 90.0


def footprint_diag(pts, floor_z, above_m=0.010, pct=(2.0, 98.0), edge_m=0.003):
    """11/10 stage 4a, RECORD ONLY (never read by a decision): the footprint of geometry.estimate (minAreaRect of every valid mask point) next to
    two variants -- only points higher than floor_z + above_m; only points inside the pct percentiles along the all-points rectangle's two axes --
    and, for each side of the all-points rectangle, the points within edge_m of it: how many, their z (min / median / max above the floor) and
    how many of them are lower than floor_z + above_m."""
    pts = np.asarray(pts, float)
    if len(pts) < 30:
        return dict(n=int(len(pts)), note="too few points")
    out = dict(n=int(len(pts)), floor_z=round(float(floor_z), 4))
    c, L, S, yl = _min_rect(pts[:, :2])
    rnd = lambda c_, L_, S_, y_, n_: dict(size_mm=[round(1000 * L_, 1), round(1000 * S_, 1)], yaw_deg=round(float(y_), 2), centre_xy=[round(float(c_[0]), 5), round(float(c_[1]), 5)], n=int(n_))
    out["all"] = rnd(c, L, S, yl, len(pts))
    hi = pts[pts[:, 2] > floor_z + above_m]
    out["above_floor"] = rnd(*_min_rect(hi[:, :2]), len(hi)) if len(hi) >= 30 else dict(n=int(len(hi)), note="too few points")
    a = math.radians(yl); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
    pu, pv = (pts[:, :2] - c) @ u, (pts[:, :2] - c) @ v
    keep = (pu >= np.percentile(pu, pct[0])) & (pu <= np.percentile(pu, pct[1])) & (pv >= np.percentile(pv, pct[0])) & (pv <= np.percentile(pv, pct[1]))
    out["pct"] = rnd(*_min_rect(pts[keep, :2]), int(keep.sum()))
    edges = {}
    for name, d_, half in (("long+", pv, S / 2), ("long-", -pv, S / 2), ("short+", pu, L / 2), ("short-", -pu, L / 2)):
        sel = d_ >= half - edge_m; z = pts[sel, 2] - floor_z
        edges[name] = dict(n=int(sel.sum()), z_mm=[round(1000 * float(z.min()), 1), round(1000 * float(np.median(z)), 1), round(1000 * float(z.max()), 1)] if sel.any() else None,
                           n_low=int((z < above_m).sum()))
    out["edges"] = edges
    return out


def fg_circle_stats(pts, center_xy, radius_m, z_lo, z_hi):
    """S2c-2 (pure): the retained foreground world points (N, 3; already without the hand itself, see Live._self_excl) inside the horizontal circle
    (center_xy, radius_m): n_in = every point in the circle, n_band = those with z_lo <= z <= z_hi, z_med / z_max = height of the band points (None if none).
    S2c-2c (record only, no decision reads them): z_in_min / z_in_med / z_in_max = height of EVERY point in the circle (None if none).
    Class-free and blob-free (never blob_near, which a neighbour next to the target would satisfy)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if len(pts) == 0:
        return dict(n_in=0, n_band=0, z_med=None, z_max=None, z_in_min=None, z_in_med=None, z_in_max=None)
    inside = (pts[:, 0] - float(center_xy[0])) ** 2 + (pts[:, 1] - float(center_xy[1])) ** 2 <= float(radius_m) ** 2
    zin = pts[inside, 2]; zb = zin[(zin >= float(z_lo)) & (zin <= float(z_hi))]
    return dict(n_in=int(inside.sum()), n_band=int(len(zb)),
                z_med=None if len(zb) == 0 else round(float(np.median(zb)), 4), z_max=None if len(zb) == 0 else round(float(zb.max()), 4),
                z_in_min=None if len(zin) == 0 else round(float(zin.min()), 4), z_in_med=None if len(zin) == 0 else round(float(np.median(zin)), 4),
                z_in_max=None if len(zin) == 0 else round(float(zin.max()), 4))


def detection_gate(cam_z, table_z, speed, paused, view_h=(0.40, 0.62), max_speed=0.05):
    """11/10 G1 U1a (pure): THE rule for using a YOLO frame (the tracker, and through it choose / retarget / the chain neighbour check):
    the camera 0.40-0.62 m above the table (views like the training data), (nearly) still, and the tracker not paused. spec03-runA: computed
    once per frame in Live._process; a frame that fails is not sent to YOLO (depth blobs still computed) and is recorded as the plain image + HUD line."""
    h = float(cam_z) - float(table_z)
    return bool((not paused) and view_h[0] <= h <= view_h[1] and float(speed) <= max_speed)


def mask_touches_border(m, margin=1):
    """S2a-1b: True if a bool mask has a pixel within `margin` px of the image border (rows/cols 0..margin, last..last-margin-1). Empty mask -> False.
    Judged on the ORIGINAL YOLO mask, before the self-exclusion (~finger) cut, so cutting the finger region neither hides a real border clip nor fakes one."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return False
    H, W = m.shape
    return bool(xs.min() <= margin or ys.min() <= margin or xs.max() >= W - 1 - margin or ys.max() >= H - 1 - margin)


def track_status(center_xy, obs_xy, tol_m=0.005, gate_m=0.03):
    """11/10 speed B (pure): an existing track vs the observations of the same class taken since the arm arrived at view A.
    'same' = the nearest new observation is within tol_m of the track centre; 'moved' = nearest within gate_m but farther than tol_m
    (the part was bumped: the tracker would ignore it as a jump, so the track must be rebuilt); 'missing' = nothing within gate_m."""
    if not len(obs_xy):
        return "missing"
    d = min(math.dist(center_xy, o) for o in obs_xy)
    return "same" if d <= tol_m else ("moved" if d <= gate_m else "missing")


def confirm_decision(statuses, n_good_frames, k):
    """11/10 speed B (pure): go without a new scan only when k still frames were processed since the arrival and every track is 'same';
    'wait' = not enough frames yet; 'rescan' = some track moved / missing (drop those, the normal scan rebuilds them)."""
    if n_good_frames < k:
        return "wait"
    return "go" if all(v == "same" for v in statuses.values()) else "rescan"


def footprint_floor_filter(pts, floor_z, below_m=0.003, min_pts=30):
    """11/10 G4 U1b + R4 (pure): the view-A footprint (minAreaRect) from the mask points NOT lower than floor_z - below_m,
    then a 3 mm grid 5x5 (15x15 mm) density filter dropping sparse outlier pixels (< 20% of median cell count).
    Returns the footprint fields to replace (None if too few points remain)."""
    import cv2
    pts = np.asarray(pts, float); keep = pts[:, 2] >= floor_z - below_m
    if int(keep.sum()) < min_pts:
        return None
    p = pts[keep]
    res = 0.003
    mn = p[:, :2].min(0)
    ij = ((p[:, :2] - mn) / res).astype(int)
    nx, ny = int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1
    q = p[:, :2]
    if nx * ny <= 4_000_000:
        H = np.zeros((nx, ny), np.float32)
        np.add.at(H, (ij[:, 0], ij[:, 1]), 1.0)
        box = cv2.boxFilter(H, -1, (5, 5), normalize=False)
        thr = 0.20 * float(np.percentile(box[H > 0], 50))
        kk = box[ij[:, 0], ij[:, 1]] >= thr
        if int(kk.sum()) >= min_pts:
            q = p[kk, :2]
    c, L, S, yl = _min_rect(q)
    return dict(footprint_size_mm=[round(1000 * L, 1), round(1000 * S, 1)], footprint_yaw_deg=round(float(yl), 2),
                footprint_center_xy_m=[round(float(c[0]), 5), round(float(c[1]), 5)], footprint_dropped_pts=int(len(pts) - len(q)))


def release_gap_m(planned_mm, closed_mm, margin_m, full_m):
    """11/10. THE release opening (pad gap, m): max(planned grasp width, width measured after the close) + margin, at most fully open.
    The place-spot check (finger boxes) and the release command both take this one value (closed_mm None = before the close)."""
    w = max(float(planned_mm), float(closed_mm) if closed_mm is not None else 0.0) / 1000.0 + float(margin_m)
    return min(float(full_m), w)


class BasketMap:
    """Top-view height map of the basket floor, filled from the wrist depth while the hand carries a block over the basket (Live._process calls update()).
    The basket floor is a lattice and the table shows through it, so the height of a bin is the highest point seen in it above the lattice (floor_z).
    A spot is free when the block's footprint AND the two open fingers (they go down beside the block) touch no occupied bin, no basket wall and no earlier
    placement of this run (stamps). Bins never seen count as free (the spot is verified again in flight, when the camera sees it)."""
    RES = 0.01

    def __init__(self, bmin, bmax, floor_z, rim_z, centre_margin=0.06, wall_m=0.03, occ_h=0.012, known_empty=False, res=None):
        import threading
        if res:
            self.RES = float(res)                                # 11/09 option: a finer grid (the default 10 mm made the 3 mm gap tier a 10 mm one)
        self.x0, self.y0 = float(bmin[0]), float(bmin[1]); R = self.RES
        self.nx = int(math.ceil((bmax[0] - bmin[0]) / R)); self.ny = int(math.ceil((bmax[1] - bmin[1]) / R))
        self.top = np.full((self.nx, self.ny), 0.0 if known_empty else np.nan, np.float32); self.seen_n = 0       # known_empty: layout() just emptied the basket, nothing to look at
        self.floor_z, self.rim_z, self.cm, self.wall_m, self.occ_h = floor_z, rim_z, centre_margin, wall_m, occ_h
        self.stamps = []; self.lock = threading.Lock(); self.fresh = 0
        self.seen_carry = np.zeros((self.nx, self.ny), bool)        # M3b: cells the depth wrote in THIS carry (reset_carry clears it together with fresh)
        self.carry_polys = None                                     # M3b: set by the loop before each update(): the held part + gripper footprints (world xy polygons) = never written

    CARRY_PAD_M = 0.03                                              # M3b: the held-part / gripper mask is grown by this much (depth edges of a near object smear 'flying' points over the floor next to it)

    def reset_carry(self):
        """M3b: a new carry begins (or the deferred check starts): fresh = 0 and the carry coverage is forgotten with it."""
        with self.lock:
            self.fresh = 0; self.seen_carry[:] = False

    def _poly_cells(self, polys, pad=0.0):
        """M3b: cells covered by the world-xy polygons, grown by `pad` metres."""
        import cv2
        m = np.zeros((self.nx, self.ny), np.uint8)
        for poly in polys:
            cv2.fillConvexPoly(m, np.array([self._px(c) for c in poly], np.int32), 1)
        k = int(round(pad / self.RES))
        if k > 0:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        return m > 0

    def carry_coverage(self, box):
        """M3b: share of the cells whose centre is inside box = (xlo, xhi, ylo, yhi) (world, m) that the depth wrote in this carry."""
        R = self.RES
        i0 = max(0, int(math.ceil((box[0] - self.x0) / R - 0.5))); i1 = min(self.nx - 1, int(math.floor((box[1] - self.x0) / R - 0.5)))
        j0 = max(0, int(math.ceil((box[2] - self.y0) / R - 0.5))); j1 = min(self.ny - 1, int(math.floor((box[3] - self.y0) / R - 0.5)))
        if i1 < i0 or j1 < j0:
            return 0.0
        return float(self.seen_carry[i0:i1 + 1, j0:j1 + 1].mean())

    def update(self, P, ok):
        R = self.RES
        sel = ok & (P[..., 0] >= self.x0) & (P[..., 0] < self.x0 + self.nx * R) & (P[..., 1] >= self.y0) & (P[..., 1] < self.y0 + self.ny * R) & (P[..., 2] < self.rim_z - 0.004)
        if int(sel.sum()) < 3000:
            return                                                          # the camera does not look into the basket in this frame
        pts = P[sel]; ix = ((pts[:, 0] - self.x0) / R).astype(int); iy = ((pts[:, 1] - self.y0) / R).astype(int)
        cur = np.full((self.nx, self.ny), -9.0, np.float32); np.maximum.at(cur, (ix, iy), pts[:, 2].astype(np.float32))
        seen = cur > -8
        cp_ = self.carry_polys
        if cp_:                                                     # M3b: what the hand carries (part outline + fingers, grown) is not the bin: no write, not 'seen'
            seen &= ~self._poly_cells(cp_, self.CARRY_PAD_M)
            if not seen.any():
                return
        with self.lock:
            self.top[seen] = cur[seen] - self.floor_z; self.fresh += 1; self.seen_carry |= seen
            if self.stamps:                                        # a remembered placement the depth now sees EMPTY (block taken out / basket emptied) is forgotten
                import cv2
                keep = []
                for x, y, r in self.stamps:
                    m_ = np.zeros((self.nx, self.ny), np.uint8); cv2.circle(m_, (int((y - self.y0) / R), int((x - self.x0) / R)), max(1, int(round(r / R))), 1, -1); m_ = m_ > 0
                    if m_.any() and seen[m_].mean() >= 0.8 and float(np.nan_to_num(self.top[m_], nan=0.0).max()) < self.occ_h:
                        continue
                    keep.append((x, y, r))
                self.stamps = keep

    def _grids(self):
        import cv2
        R = self.RES
        with self.lock:
            top = self.top.copy()
        occ = np.nan_to_num(top, nan=0.0) > self.occ_h
        for x, y, r in self.stamps:
            m_ = occ.astype(np.uint8); cv2.circle(m_, (int((y - self.y0) / R), int((x - self.x0) / R)), int(round(r / R)), 1, -1); occ = m_ > 0
        if getattr(self, "outlines", None):                       # 11/09: placements remembered as their outline (rectangle), see add_outline()
            m_ = occ.astype(np.uint8)
            for poly in self.outlines:
                cv2.fillConvexPoly(m_, np.array([self._px(c) for c in poly], np.int32), 1)
            occ = m_ > 0
        wall = np.zeros_like(occ); w = int(round(self.wall_m / R))
        wall[:w, :] = wall[-w:, :] = True; wall[:, :w] = wall[:, -w:] = True
        return occ, wall, ~np.isnan(top)

    def _px(self, p):
        R = self.RES
        return (int(round((p[1] - self.y0) / R)), int(round((p[0] - self.x0) / R)))      # cv2 wants (col, row) = (y bin, x bin)

    @staticmethod
    def outline_poly(xy, yaw_deg, ol, grow=0.0):
        """11/09. Corners of the held object's top-view footprint when the TCP is at xy with closing axis yaw_deg.
        ol = dict(size=(long, short) m, yaw0=long-side direction at the grasp (deg), grasp_yaw=closing axis at the grasp (deg),
                  off=footprint centre - TCP at the grasp (world xy, m)). The object turns with the hand by (yaw_deg - grasp_yaw)."""
        d = math.radians(yaw_deg - ol["grasp_yaw"]); cd, sd = math.cos(d), math.sin(d)
        c = np.asarray(xy, float) + np.array([cd * ol["off"][0] - sd * ol["off"][1], sd * ol["off"][0] + cd * ol["off"][1]])
        a = math.radians(ol["yaw0"]) + d; u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
        L, S = ol["size"][0] / 2 + grow, ol["size"][1] / 2 + grow
        return [c + sx * L * u + sy * S * v for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    def add_outline(self, xy, yaw_deg, ol, grow=0.0):
        """Remember a placement as its outline (R4: no extra +5 mm inflation)."""
        if not hasattr(self, "outlines"):
            self.outlines = []
        self.outlines.append(self.outline_poly(xy, yaw_deg, ol, grow))

    def _mask(self, xy, r, yaw_deg, gap_m, planner, outline=None):
        """Bins covered by the block (disc r, or its outline when given) and the two open fingers at xy with closing axis yaw_deg."""
        import cv2
        R = self.RES; m = np.zeros((self.nx, self.ny), np.uint8)
        px = self._px
        if outline is None:
            cv2.circle(m, px(xy), max(1, int(round(r / R))), 1, -1)
        else:
            cv2.fillConvexPoly(m, np.array([px(c) for c in self.outline_poly(xy, yaw_deg, outline)], np.int32), 1)
        for b in planner.finger_boxes(np.asarray(xy, float), yaw_deg, 0.004, gap_m):
            cv2.fillConvexPoly(m, np.array([px(c) for c in b], np.int32), 1)
        return m > 0

    def evaluate(self, xy, r, yaw_deg, gap_m, planner, gap=0.008, outline=None):
        """(free, verified): free = nothing occupied within `gap` of the block+fingers; verified = most of that area was actually seen."""
        import cv2
        occ, wall, seen = self._grids(); k = max(1, int(round(gap / self.RES)))
        bad = cv2.dilate((occ | wall).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
        m = self._mask(xy, r, yaw_deg, gap_m, planner, outline)
        return (not bool((bad & m).any())), bool(seen[m].mean() >= 0.7)

    def pick_spot(self, r, yaw_deg, gap_m, planner, base_xy, near=None, outline=None, rank="base", yaw_offsets=(0.0,), yaw_ok=None, gap_tiers=(0.015, 0.008, 0.003)):
        """Free spot for a block of radius r held with closing axis yaw_deg: nearest to `near` (in flight: smallest change) else to the arm base. Gaps 15 / 8 / 3 mm.
        11/09 options (defaults = the behaviour before): outline = the object's footprint instead of the disc r; rank="clearance" = of the free spots the one
        farthest from anything occupied (spreads the parts over the bin; ties, e.g. an empty bin -> the usual order); yaw_offsets = closing-axis turns to try,
        in order, when no spot is free at yaw_deg (the object turns with the hand); rank="rows" = the first free spot in row order from the corner nearest
        the arm base (with P["place_align_deg"] every part is turned to the same direction first). The result also says which yaw was used."""
        import cv2
        occ, wall, seen = self._grids(); R = self.RES
        step = 0.02 if outline is None else 0.01            # 11/09: with an outline every 10 mm (at 20 mm a 2nd bracket_mid + open fingers missed the room by 16-40 mm offline)
        xs = np.arange(self.x0 + self.cm, self.x0 + self.nx * R - self.cm, step); ys = np.arange(self.y0 + self.cm, self.y0 + self.ny * R - self.cm, step)
        ref = near if near is not None else base_xy
        # clearance = distance to the nearest OCCUPIED cell (walls are only a limit, not something to stay away from: an empty bin then fills from the
        # usual corner, and every further part goes as far as possible from the ones already there -- a centred first part blocked a 2nd bracket_mid offline)
        clear = (cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * R if occ.any() else np.full(occ.shape, 9.0, np.float32)) if rank == "clearance" else None
        for off in yaw_offsets:
            yaw = yaw_deg + off
            if yaw_ok is not None and not yaw_ok(yaw):            # 11/09: a yaw the wrist cannot take -> its equivalent +-180 (symmetric gripper), else skip
                yaw = next((y_ for y_ in (yaw + 180.0, yaw - 180.0) if yaw_ok(y_)), None)
                if yaw is None:
                    continue
            if np.isnan(self.top).any():                              # parts never seen: prefer spots the video has seen (an unseen spot may hold something)
                cost = lambda c, yaw=yaw: math.dist(c, ref) + (0.0 if seen[self._mask(c, r, yaw, gap_m, planner, outline)].mean() >= 0.7 else 1.0)
            else:
                cost = lambda c: math.dist(c, ref)
            if rank == "rows":                                    # 11/09 Lin: fill in rows from the corner nearest the arm base: along y first, then the next row in x
                xs0 = xs[0] if abs(xs[0] - base_xy[0]) <= abs(xs[-1] - base_xy[0]) else xs[-1]
                ys0 = ys[0] if abs(ys[0] - base_xy[1]) <= abs(ys[-1] - base_xy[1]) else ys[-1]
                cost = lambda c: (round(abs(c[0] - xs0) / step), abs(c[1] - ys0))
            cands = sorted(((x, y) for x in xs for y in ys), key=cost)
            masks = {}                                            # each candidate's mask is drawn once and reused by the three gap tiers
            for gap in gap_tiers:
                k = max(1, int(round(gap / R)))
                bad = cv2.dilate((occ | wall).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
                best = None
                for c in cands:
                    ci, cj = int((c[0] - self.x0) / R), int((c[1] - self.y0) / R)
                    if 0 <= ci < self.nx and 0 <= cj < self.ny and bad[ci, cj]:
                        continue                                  # the centre itself is taken: no need to draw the mask
                    m = masks.get(c)
                    if m is None:
                        m = masks[c] = self._mask(c, r, yaw, gap_m, planner, outline)
                    if not (bad & m).any():
                        if clear is None:
                            best = (c, None); break
                        cl = float(clear[m].min())
                        if best is None or cl > best[1] + 1e-9:
                            best = (c, cl)
                if best is not None:
                    c = best[0]
                    return dict(xy=[round(float(c[0]), 4), round(float(c[1]), 4)], gap_mm=round(1000 * gap, 1), n_stamps=len(self.stamps) + len(getattr(self, "outlines", [])),
                                yaw_deg=round(float(yaw), 2), yaw_offset_deg=float(off), clearance_mm=None if best[1] is None else round(1000 * best[1], 1))
        return None

    def snapshot(self, path):
        """11/10 G0 (record only): the map as the place decision saw it -> npz (top heights, depth-occupied, outline and stamp cells, wall band,
        seen cells, outline corners, stamps, box geometry). Returns the free ratio at that moment."""
        occ, wall, seen = self._grids()
        with self.lock:
            top = self.top.copy()
        np.savez_compressed(path, top=top.astype(np.float32), occ=occ, wall=wall, seen=seen, depth_occ=np.nan_to_num(top, nan=0.0) > self.occ_h,
                            outlines=np.asarray(getattr(self, "outlines", []) or np.zeros((0, 4, 2)), np.float32),
                            stamps=np.asarray(self.stamps or np.zeros((0, 3)), np.float32),
                            geom=np.array([self.x0, self.y0, self.RES, self.nx, self.ny, self.floor_z, self.rim_z, self.wall_m, self.occ_h], np.float64))
        return self.free_ratio()

    def free_ratio(self):
        """11/10. Share of the bin floor inside the wall band that is not occupied (depth, stamps, outlines)."""
        occ, wall, _ = self._grids(); inner = ~wall
        return round(float((~occ & inner).sum()) / max(1, int(inner.sum())), 3)


TOPZ_HIST_N = 5                    # S3-C (Lin 2026-12-16 point 15 (a)): a track keeps its newest 5 frames' top_z; the planning height is their median. 5 = a median that two bad frames cannot move
                                   # (a 5-frame window is 1.2 s of the 0.3 s still scan; a track needs n >= 3 anyway before it is planned). Measured on the 5 S2-final live runs (265 tracks, 5889 frames):
                                   # frame-to-frame |dz| p50 0.0 / p90 0.1 / p95 0.5 / p99 4.4 mm; 5-10 mm holds only 8 of 5624 pairs, everything bigger is a real change or a bad frame (>= 19 mm)
TOPZ_CONSISTENT_M = 0.010          # S3-C: "the same height" = within 10 mm (above the 4.4 mm p99 jitter, under the 19-40 mm drop of a neighbour that collapses)


def _topz_window_add(win, z, t, obs, n=TOPZ_HIST_N, tol=TOPZ_CONSISTENT_M):
    """S3-C: add one frame (top_z z, send time t, its obs) to a track's window (list of dict(z, t, obs), oldest first) and return the new window.
    Real change: when the previous frame AND this one both differ from the median of the frames before them by more than tol, and agree with each other (<= tol),
    the part really changed height (a neighbour was lifted and it fell lower) -> the old frames are dropped and the window restarts with those two.
    A single odd frame is only appended: the median outvotes it."""
    if len(win) >= 2:
        base = float(np.median([e["z"] for e in win[:-1]])); prev = win[-1]["z"]
        if abs(prev - base) > tol and abs(z - base) > tol and abs(z - prev) <= tol:
            win = win[-1:]
    return (win + [dict(z=float(z), t=float(t), obs=obs)])[-n:]


def _topz_select(win, tol=TOPZ_CONSISTENT_M):
    """S3-C: dict(top_z = median, obs = the newest frame whose top_z is within tol of the median, obs_t = its send time, n = frames used, oldest_t = the oldest frame's send time); None for an empty window"""
    if not win:
        return None
    med = sorted(e["z"] for e in win)[(len(win) - 1) // 2]                  # the lower middle one: always one real frame value (an even window of two far-apart frames never averages to a height nobody saw)
    near = [e for e in win if abs(e["z"] - med) <= tol]
    sel = near[-1] if near else min(win, key=lambda e: abs(e["z"] - med))
    return dict(top_z=med, obs=sel["obs"], obs_t=sel["t"], n=len(win), oldest_t=win[0]["t"])


class Tracker:
    def __init__(self, gate_m=0.03, keep=12):
        self.tr = []; self.gate = gate_m; self.keep = keep; self.next_id = 1

    def update(self, obs, t, cam_pos):
        """ISSUE-010: a pair (track, obs) counts only when the classes match and the XY distance is inside the gate; per frame the pairs are
        assigned greedily one-to-one by distance (each track <= 1 obs, each obs <= 1 track). Obs left without a track open a new one.
        M1a: tracks already marked picked are not candidates, so a part that falls back to the place where a picked track died opens a new track (snapshot() shows it)."""
        cs = [np.asarray(o["center_xyz_m"], float) for o in obs]
        pairs = sorted((float(np.linalg.norm(tk["center"][:2] - c[:2])), j, i) for i, (o, c) in enumerate(zip(obs, cs))
                       for j, tk in enumerate(self.tr) if tk["class_name"] == o["class_name"] and not tk["picked"])   # M1a: a picked (carried-away) track never swallows a new observation
        match, used = {}, set()
        for d, j, i in pairs:
            if d < self.gate and i not in match and j not in used:
                match[i] = (self.tr[j], d); used.add(j)
        for i, o in enumerate(obs):
            c = cs[i]
            best, bd = match.get(i, (None, self.gate))
            if best is not None and best["n"] >= 3 and bd > 0.012:       # established track: ignore a jump (partial view / blur)
                continue
            if best is None:
                best = dict(id=self.next_id, hist=[], votes={}, first_t=t, picked=False); self.next_id += 1; self.tr.append(best)
            best["hist"].append(c); best["hist"] = best["hist"][-self.keep:]
            best["center"] = np.median(np.array(best["hist"]), 0)
            best["votes"][o["class_name"]] = best["votes"].get(o["class_name"], 0.0) + o["conf"]
            best["class_name"] = max(best["votes"], key=best["votes"].get)
            best["conf"] = o["conf"]; best["n"] = len(best["hist"]); best["last_t"] = t; best["obs"] = o
            if o.get("top_z_m") is not None:                                # S3-C: top_z median of the newest frames; best["topz"] = what planning reads (_cloud_tracks)
                best["zwin"] = _topz_window_add(best.get("zwin", []), o["top_z_m"], t, o); best["topz"] = _topz_select(best["zwin"])
            best["cam_dist_m"] = float(np.linalg.norm(c - np.asarray(cam_pos)))

    def snapshot(self, cls=None, min_n=1):
        return [tk for tk in self.tr if not tk["picked"] and tk["n"] >= min_n and (cls is None or tk["class_name"] == cls)]


SYNC_SCAN_WAIT_MAX_S = 30.0               # P-det: hang guard for the still-scan wait on a busy worker (never reached in normal use)
SYNC_SCAN_FRAME_COST_S = 0.3              # P-det (Lin 2026-12-14 (a)): while the camera stands still, every processed frame costs this much SIM time (6 app frames at 3 steps/frame): the next frame is sent
                                          # only after it has passed, whatever the real compute time (a faster worker does not get more frames, a slower one does not lose sim time)
FIRST_FRAME_WAIT_APP_FRAMES = 60          # P0-coldstart: Live.start waits at most this many app frames for the first non-black rgb image


class Live:
    def __init__(self, oc):
        self.oc = oc; self.geo = None; self.tracker = Tracker(); self.running = False
        self.n_frames = 0; self.n_proc = 0; self.lat_ms = []; self.fps_log = []
        self.pool = concurrent.futures.ThreadPoolExecutor(1); self.job = None
        self.sync_scan = False              # P-det: True while the camera stands still scanning (live_pick scan / confirm_view): one frame per SYNC_SCAN_FRAME_COST_S of sim time, a busy worker is waited for
        self._send_f = None                 # P-det: sim_f at which the last frame was sent to the worker (the 0.3 s sim-time pacing of the still scan)
        self.cfg = oc["CFG"]; self.log = []; self.sim_f = 0; self.errors = []
        self.spf = _steps_per_frame()       # sim frames (1/60 s) per app frame; 1 with the default timeline
        self.fg_latest = None               # S2c-2: the newest processed frame's foreground world points (after the S2a self-exclusion) + its send time; read by fg_query
        self.blobs_latest = None; self.cam_hist = []; self.view_h = (0.40, 0.62); self.max_speed = 0.05; self.min_conf = 0.5; self.rescue_fg = 0.6; self.basket_map = None; self.basket_on = False; self.basket_gate = None; self.obs_log = []; self.proc_log = []; self.last_rgb_mean = None; self.paused = False; self.min_cam_h = 0.40; self.rec_dir = None; self.rec_n = 0; self.hud = ""

    @property
    def sync_scan(self):
        return getattr(self, "_sync_scan", False)

    @sync_scan.setter
    def sync_scan(self, on):
        """P-det: the still-scan switch; every on/off is recorded in sync_log as [t_on, t_off] (sim seconds; record only, nothing reads it for a decision)"""
        on = bool(on); log = self.__dict__.setdefault("sync_log", [])
        if on and not getattr(self, "_sync_scan", False):
            log.append([round(getattr(self, "sim_f", 0) / 60.0, 3), None])
        elif not on and getattr(self, "_sync_scan", False) and log and log[-1][1] is None:
            log[-1][1] = round(getattr(self, "sim_f", 0) / 60.0, 3)
        self._sync_scan = on

    async def start(self):
        import omni.kit.app, omni.replicator.core as rep, omni.usd
        os.makedirs(SHM, exist_ok=True)
        try:
            r = _req({"cmd": "ping"}, 3)
            if r.get("src_mtime") != os.path.getmtime(os.path.join(ROOT, "features", "yolo", "yolo_live.py")):
                _req({"cmd": "quit"}, 3); raise RuntimeError("restart")
        except Exception:
            py = os.path.join(ROOT, self.cfg["yolo_python"]) if not os.path.isabs(self.cfg["yolo_python"]) else self.cfg["yolo_python"]
            os.makedirs(os.path.join(ROOT, "outputs", "lab"), exist_ok=True)
            subprocess.Popen([py, os.path.join(ROOT, "features", "yolo", "yolo_live.py")], cwd=ROOT, stdout=open(os.path.join(ROOT, "outputs", "lab", "yolo_live.log"), "a"),
                             stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(60):
                await asyncio.sleep(1)
                try:
                    _req({"cmd": "ping"}, 3); break
                except Exception:
                    pass
        gp = os.path.join(ROOT, "features", "camera", "geometry.py"); g = {"__file__": gp}
        exec(compile(open(gp, encoding="utf-8").read(), gp, "exec"), g); self.geo = type("G", (), g)
        self.ns = self.oc["_load_arm_stack"](); await self.ns["_setup"]()
        reg = self.ns["_registry"](); self.rp = reg["render_product"]; self.rgb_ann = reg["rgb"]; self.depth_ann = reg["depth"]
        self.ap = getattr(builtins, "_arm310d_arm_pose", None)           # the ONE arm_pose copy (fast_pick.load_arm_pose); its fixed offsets are read from the stage once
        if self.ap is None:
            raise RuntimeError("arm_pose is not registered (fast_pick.load_arm_pose has not run)")
        if not getattr(self.ap, "_stage_loaded", False):
            self.ap.load_static_from_stage(omni.usd.get_context().get_stage())
        self.q_hist = []
        self._load_finger_model()
        self.K = self.ns["camera_intrinsics"](omni.usd.get_context().get_stage(), self.ns["CAMERA_PATHS"]["left"])
        self.ns["_enable"](self.rp, True)
        for _ in range(8): await omni.kit.app.get_app().next_update_async()
        for _ in range(FIRST_FRAME_WAIT_APP_FRAMES):                 # P0-coldstart: right after boot the render product can still return black frames; wait for the first non-black one (never stuck: starts anyway)
            try:
                r0 = np.asarray(self.rgb_ann.get_data())
                if r0.ndim == 3:
                    self.last_rgb_mean = float(r0[:, :, :3].mean())
                    if self.last_rgb_mean >= 1.0:
                        break
            except Exception as e:
                self.errors.append("start first frame: " + repr(e))
            await omni.kit.app.get_app().next_update_async()
        self.running = True; self.prev_pos = None; self.t0 = time.time()
        self.task = asyncio.ensure_future(self._loop())

    # ------------------------------------------------------------ S2a: depth self-exclusion (the gripper's own body is never a part)
    def _load_finger_model(self):
        """Fixed finger geometry constants (config finger_model_json; none = depth cut only)."""
        p = self.cfg.get("finger_model_json")
        self.finger_model = None
        if p:
            try:
                self.finger_model = json.load(open(p if os.path.isabs(p) else os.path.join(ROOT, p), encoding="utf-8"))
            except Exception as e:
                self.errors.append("finger_model: " + repr(e))

    def _self_excl(self, depth, finger_deg):
        """Bool (H, W): pixels dropped before foreground / geometry / YOLO-mask checks = valid axial depth <= config self_depth_max_m (0.135 m)
        or inside the 1-DOF finger mask for finger_deg (the gripper report gPO in degrees; None = not reported yet -> union over a sweep)."""
        geo = self.geo; fm = None; model = getattr(self, "finger_model", None)
        if model is not None and getattr(self, "K", None) is not None:
            cache = self.__dict__.setdefault("_fm_cache", {})
            key = None if finger_deg is None else round(min(47.0, max(0.0, float(finger_deg))) * 4.0) / 4.0     # 0.25 deg steps
            if (key, depth.shape) not in cache:
                degs = geo.SWEEP_DEG if key is None else (key,)
                m = np.zeros(depth.shape, bool)
                for g_ in degs:
                    m |= geo.finger_hull_mask(model, self.K, g_, depth.shape, self.cfg.get("pixel_center_offset", 0.5), self.cfg.get("self_mask_margin_px", geo.SELF_MASK_MARGIN_PX))
                if len(cache) > 400:
                    cache.clear()
                cache[(key, depth.shape)] = m
            fm = cache[(key, depth.shape)]
        return geo.self_exclusion(depth, fm, self.cfg.get("self_depth_max_m", geo.SELF_DEPTH_M))

    def _count_self_excl(self, depth, excl, finger_deg):
        """Result-file counters (record only, no decision reads them): frames where the exclusion dropped at least one valid depth point."""
        n = int((excl & np.isfinite(depth) & (depth > 0)).sum())
        st = self.__dict__.setdefault("self_mask", dict(frames=0, dropped_frames=0, dropped_frames_finger_ge10deg=0, dropped_px_sum=0, finger_deg_unknown_frames=0, dropped_yolo_masks=0))
        st["frames"] += 1; st["dropped_px_sum"] += n
        if n > 0:
            st["dropped_frames"] += 1
            if finger_deg is not None and finger_deg >= 10.0:
                st["dropped_frames_finger_ge10deg"] += 1
        if finger_deg is None:
            st["finger_deg_unknown_frames"] += 1

    async def stop(self):
        self.running = False
        try:
            await self.task
        except Exception:
            pass
        self.ns["_enable"](self.rp, False)

    # ------------------------------------------------------------ main-thread loop: grab frames, hand to worker
    async def _loop(self):
        import omni.kit.app
        app = omni.kit.app.get_app()
        while self.running:
            await app.next_update_async(); self.sim_f += self.spf
            try:
                self._poll_job()
                self.q_hist.append(self.ap.read_q()); del self.q_hist[:-(CAM_FK_LAG_FRAMES + 1)]       # q of this app frame; q_hist[0] = CAM_FK_LAG_FRAMES frames ago
                cam = self.ap.camera(self.q_hist[0]); pos = np.asarray(cam["position_m"], float)
                fdeg_fn = getattr(self, "finger_deg_fn", None)           # S2a: the gripper REPORT layer (FastPicker.finger_deg_last, gPO in degrees), read here on the main thread
                try:
                    cam["finger_deg"] = None if fdeg_fn is None else fdeg_fn()
                except Exception as e_:
                    cam["finger_deg"] = None; self.errors.append("finger_deg_fn: " + repr(e_))
                if self.prev_pos is None or not np.allclose(pos, self.prev_pos, atol=1e-7):
                    self.n_frames += 1                          # camera moved = a new rendered frame (a still camera gives the same pose)
                self.prev_pos = pos
                self.cam_hist.append((self.sim_f, pos.copy())); self.cam_hist = self.cam_hist[-40:]     # S2f: every app frame is recorded (sim frame, camera position) BEFORE the 0.3 s throttle / worker-busy / black-frame continues, so a frame sent after a pause already has a speed baseline >= 6 sim frames back
                if self.sync_scan and self._send_f is not None and self.sim_f - self._send_f < SYNC_SCAN_FRAME_COST_S * 60.0 - 1e-9:
                    continue                                    # P-det: still scan, the 0.3 s sim-time cost of the last frame has not passed yet: no frame now (the sim runs on)
                if self.job is not None:
                    if not self.sync_scan:
                        continue                                # worker busy: drop this frame (always process the newest)
                    concurrent.futures.wait([self.job[0]], timeout=SYNC_SCAN_WAIT_MAX_S)   # P-det: this is a due frame of the still scan and the worker is not done: wait for it (hang guard
                    self._poll_job()                            # SYNC_SCAN_WAIT_MAX_S), then send THIS frame; the wait is not sim time, the fixed 0.3 s per frame is what the world is charged
                    if self.job is not None:
                        continue                                # hang guard hit: drop as before
                r = np.asarray(self.rgb_ann.get_data()); dp = np.asarray(self.depth_ann.get_data(), dtype=np.float32)
                if r.ndim != 3 or dp.ndim != 2 or r.size == 0 or dp.size == 0:
                    continue                                    # S2h: no frame / zero-size array: nothing to process (its mean would be NaN)
                self.last_rgb_mean = float(r[:, :, :3].mean())          # P0-coldstart: kept for the view-A-blind diagnosis
                if not (self.last_rgb_mean >= 1.0):
                    continue                                    # S2h: NaN-safe (a NaN mean is not a usable frame)
                if self.basket_on and self.basket_map is not None and (self.sim_f // self.spf) % 2 == 0 and (self.basket_gate is None or self.basket_gate()):
                    try:                                         # basket height map from every 2nd depth frame while the hand is high near the basket (no YOLO needed, the arm keeps moving)
                        ex_ = self._self_excl(dp, cam.get("finger_deg"))        # S2a: the hand itself never enters the basket height map
                        cm_fn_ = getattr(self, "carry_mask_fn", None)           # M3b: live_pick sets it while a part is carried to a bin: FK of the (lagged) joints -> held part + finger polygons
                        try:
                            self.basket_map.carry_polys = None if cm_fn_ is None else cm_fn_(self.q_hist[0])
                        except Exception as e2_:
                            self.basket_map.carry_polys = None; self.errors.append("carry_mask_fn: " + repr(e2_))
                        self.basket_map.update(self.geo.world_points(dp, cam, self.K, self.cfg.get("pixel_center_offset", 0.5)), np.isfinite(dp) & (dp > 0) & (dp < 5) & ~ex_)
                    except Exception as e_:
                        self.errors.append("basket_map: " + repr(e_))
                older = [(f, p) for f, p in self.cam_hist if self.sim_f - f >= 6]
                cam["speed"] = float(np.linalg.norm(pos - older[-1][1]) / ((self.sim_f - older[-1][0]) / 60.0)) if older else 9.9
                self.job = (self.pool.submit(self._process, r[:, :, :3].astype(np.uint8).copy(), dp.copy(), cam), self.sim_f / 60.0, time.time(), cam); self._send_f = self.sim_f
            except Exception as e:
                self.errors.append(repr(e))

    def _poll_job(self):
        if self.job is None or not self.job[0].done():
            return
        fut, t_sim, t_wall, cam = self.job; self.job = None
        try:
            obs, info = fut.result()
        except Exception as e:
            self.errors.append("worker: " + repr(e)); return
        self.n_proc += 1; self.lat_ms.append((time.time() - t_wall) * 1000)
        used = bool(info.get("used", False))                     # spec03-runA B1: the worker's gate value for THIS frame, never recomputed here
        self.proc_log.append((round(t_sim, 3), round(self.lat_ms[-1], 1), used, len(obs)))   # 11/10: per processed frame (time, worker ms, used frame, n obs)
        for o in obs:
            self.obs_log.append((round(t_sim, 3), o["class_name"], round(o["conf"], 3), o["center_xyz_m"], round(cam["position_m"][2], 3), o.get("mask_pixels"), bool(self.paused), round(cam.get("speed", -1), 3),
                                 o.get("yolo_class"), o.get("top_face_size_mm"), o.get("height_mm"), o.get("fg_frac")))
        if used:                                                 # 11/10 G1: one shared gate (views like the training data, a still camera: a moving one blurs the path-traced image)
            self.tracker.update([o for o in obs if o["conf"] >= self.min_conf or o.get("fg_frac", 0.0) >= self.rescue_fg], t_sim, cam["position_m"])
        self.last_info = info; self.last_cam = cam
        self.blobs_latest = (t_sim, info.get("blobs", []), cam)
        fg_pts = getattr(self, "_fg_pts_pending", None); self._fg_pts_pending = None             # S2c-2: the worker (one at a time) left this frame's points here; kept as the newest only (t_sim = the SEND time of this frame, sim seconds on live.sim_f)
        if fg_pts is not None:
            self.fg_latest = dict(t=t_sim, pts=fg_pts, cam_z=float(cam["position_m"][2]), speed=float(cam.get("speed", 9.9)), finger_deg=cam.get("finger_deg"))

    # ------------------------------------------------------------ worker thread
    def _process(self, rgb, depth, cam):
        import cv2
        t = time.time(); geo = self.geo; cfg = self.cfg
        used = detection_gate(cam["position_m"][2], cfg["table_z_m"], cam.get("speed", 9.9), self.paused, self.view_h, self.max_speed)   # spec03-runA B1: THE gate, once per frame
        rep = {}; t_yolo = 0.0
        if used:                                                # spec03-runA B2: YOLO only on a used frame (moving / off view height / paused -> no request, no SHM files)
            png = os.path.join(SHM, "f.png"); cv2.imwrite(png, rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            mpath = os.path.join(SHM, "m.npy")
            rep = _req({"cmd": "detect", "rgb_path": png, "masks_path": mpath, "conf": cfg["candidate_conf"]})
            if not rep.get("ok"):
                raise RuntimeError(rep.get("error"))
            t_yolo = time.time() - t
            masks_all = np.load(mpath).astype(bool)
        fdeg = cam.get("finger_deg")                            # S2a: gPO in degrees from the gripper report layer, put in by the main thread (_loop); None = unknown
        excl = self._self_excl(depth, fdeg)                     # S2a: depth <= self_depth_max_m (0.135 m) or inside the 1-DOF finger mask = the hand itself
        self._count_self_excl(depth, excl, fdeg)
        depth = np.where(excl, np.float32(np.nan), depth).astype(np.float32)   # invalid BEFORE foreground, geometry (estimate) and the YOLO-mask checks below
        P = geo.world_points(depth, cam, self.K, cfg.get("pixel_center_offset", 0.5))
        mg = cfg.get("detection_region_margin_m", 0.0)
        wx = [cfg["workspace_x_m"][0] - mg, cfg["workspace_x_m"][1] + mg]; wy = [cfg["workspace_y_m"][0] - mg, cfg["workspace_y_m"][1] + mg]
        fg = geo.foreground(depth, P, cfg["table_z_m"], wx, wy)
        finger = self._finger_mask(depth.shape)                 # the old fixed 0-degree 2D finger mask (config finger_mask_png) stays; S2a adds excl on top
        finger = excl if finger is None else (finger | excl)
        if finger is not None:                                  # the fingers are rigid with the camera: never an object (B3: also on an unused frame's blobs)
            fg = fg & ~finger
        if used:
            raw = [dict(cls=d["class_name"], conf=d["conf"], px=d["mask_pixels"], bbox=d["bbox_xyxy"]) for d in rep["detections"]]
            cand = rep["detections"]
            border_boxes = {tuple(d["bbox_xyxy"]) for i, d in enumerate(cand) if i < len(masks_all) and mask_touches_border(masks_all[i])}   # S2a-1b: border clip judged on the ORIGINAL YOLO mask, before the ~finger cut below
            if finger is not None:                              # a mask mostly on the fingers is dropped, the rest is cut off
                keep_i = []
                for i, d in enumerate(cand):
                    if i < len(masks_all) and masks_all[i].sum() and (masks_all[i] & finger).sum() > cfg.get("finger_mask_drop_frac", 0.2) * masks_all[i].sum():
                        raw[i]["reason"] = "dropped: on the finger region"
                        if (masks_all[i] & excl).sum() > cfg.get("finger_mask_drop_frac", 0.2) * masks_all[i].sum():     # S2a-1b: dropped because it sits on the S2a self-exclusion region (record only)
                            self.self_mask["dropped_yolo_masks"] = self.self_mask.get("dropped_yolo_masks", 0) + 1
                    else:
                        keep_i.append(i)
                cand = [cand[i] for i in keep_i]
                masks_all = masks_all[keep_i] & ~finger if len(masks_all) else masks_all
            dets, masks = geo.select_detections(cand, masks_all, fg, cfg["conf"])
            kept_boxes = {tuple(d["bbox_xyxy"]) for d in dets}
            for r_ in raw:
                if "reason" not in r_:
                    r_["reason"] = "kept" if tuple(r_["bbox"]) in kept_boxes else "dropped: conf<%.2f and not rescued by depth" % cfg["conf"]
            union = masks.any(0) if len(masks) else None
            out = []; H, W = depth.shape
            for i, d in enumerate(dets):
                m = masks[i]
                ys, xs = np.nonzero(m)
                if tuple(d["bbox_xyxy"]) in border_boxes:           # S2a-1b: the original mask touched the border (same 2 px rule as before, now measured before the ~finger cut)
                    self._mark_raw(raw, d, "dropped: mask touches the image border")
                    continue                                        # clipped by the image border -> centre would be biased
                if len(xs) == 0:                                    # nothing left after the self-exclusion cut (not a border clip)
                    self._mark_raw(raw, d, "dropped: mask empty after the self-exclusion cut")
                    continue
                others = (union & ~m) if union is not None else None
                d["yolo_class"] = d["class_name"]
                d.update(geo.estimate(m, depth, P, cam, d["class_name"], cfg["table_z_m"], exclude=others))
                if d.get("center_xyz_m") is None:
                    self._mark_raw(raw, d, "dropped: too few valid depth points")
                    continue
                d["fg_frac"] = round(float((m & fg).sum()) / max(1, int(m.sum())), 3)        # share of the mask that stands on the table in depth (a real object, whatever YOLO's confidence)
                if getattr(self, "floor_filter", None) is not None and d.get("footprint_size_mm") and \
                        (not getattr(self, "floor_filter_classes", None) or d.get("class_name") in self.floor_filter_classes):   # 11/10 G4 U1b (brackets only in sort)
                    ff_ = footprint_floor_filter(P[m & np.isfinite(depth) & (depth > 0) & (depth < 5)], cfg["table_z_m"], self.floor_filter)
                    if ff_ is not None:
                        d["footprint_raw"] = dict(size_mm=d["footprint_size_mm"], yaw_deg=d.get("footprint_yaw_deg"), centre_xy=d.get("footprint_center_xy_m"))
                        d.update(ff_)
                if getattr(self, "fp_diag", False) and cam.get("speed", 9.9) <= self.max_speed:      # 11/10 stage 4a, record only, still camera (view A) frames only:
                                                                       # footprint variants + the raw mask / points for the npz (~10 ms per detection, worker thread)
                    t_d = time.time(); ok_ = np.isfinite(depth) & (depth > 0) & (depth < 5); ys_, xs_ = np.nonzero(m)
                    y0_, x0_ = int(ys_.min()), int(xs_.min())
                    d["fp_diag"] = footprint_diag(P[m & ok_], cfg["table_z_m"])
                    d["_diag_arrays"] = dict(mask_crop=m[y0_:int(ys_.max()) + 1, x0_:int(xs_.max()) + 1].copy(), mask_origin_yx=np.array([y0_, x0_]),
                                             pts=P[m & ok_].astype(np.float32), floor_z=np.float32(cfg["table_z_m"]), cam_pos=np.asarray(cam["position_m"], np.float32))
                    d["fp_diag"]["ms"] = round(1000 * (time.time() - t_d), 1)
                if d["yolo_class"] in ("cube", "cuboid"):
                    sc = box_class(d)
                    if sc:
                        d["class_name"] = sc
                c = d["center_xyz_m"]
                if wx[0] <= c[0] <= wx[1] and wy[0] <= c[1] <= wy[1]:
                    out.append(d)
                else:
                    self._mark_raw(raw, d, "dropped: centre outside the table workspace")
            self.last_raw = raw
        else:                                                   # spec03-runA B2: nothing detected on an unused frame
            dets, masks, out = [], [], []; self.last_raw = []
        blobs = []                                            # class-free depth blobs standing on the table (usable close to the table where YOLO is not)
        try:
            m8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            nb, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
            for k_ in range(1, nb):
                if stats[k_, cv2.CC_STAT_AREA] < 80:
                    continue
                pts = P[lab == k_]
                blobs.append(dict(xy=[round(float(pts[:, 0].mean()), 4), round(float(pts[:, 1].mean()), 4)], top_z=round(float(np.percentile(pts[:, 2], 98)), 4),
                                  px=int(stats[k_, cv2.CC_STAT_AREA]), extent_mm=[round(1000 * float(np.ptp(pts[:, 0])), 1), round(1000 * float(np.ptp(pts[:, 1])), 1)]))
        except Exception as e_:
            self.errors.append("blobs: " + repr(e_))
        if self.rec_dir:
            try:
                self._record(rgb, masks, dets, out, cam, used=used)
            except Exception as e:
                self.errors.append("rec: " + repr(e))
        self._fg_pts_pending = P[fg].astype(np.float32)             # S2c-2: foreground world points (8-150 mm over the table, workspace, hand / finger region already removed); _poll_job moves them into fg_latest (info keys stay as they were)
        return out, dict(yolo_s=round(t_yolo, 3), total_s=round(time.time() - t, 3), n_det=len(out), predict_ms=rep.get("predict_ms") if used else None,
                         blobs=blobs, used=used)

    def _finger_mask(self, shape):
        """Fixed image region of the gripper fingers (config finger_mask_png, white = finger), or None when not configured."""
        p = self.cfg.get("finger_mask_png")
        if not p:
            return None
        if getattr(self, "_finger", None) is None or self._finger.shape != tuple(shape):
            import cv2
            m = cv2.imread(p if os.path.isabs(p) else os.path.join(ROOT, p), cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape != tuple(shape):
                self.errors.append(f"finger mask {p} missing or not {tuple(shape)}: not applied")
                self._finger = np.zeros(shape, bool)
            else:
                self._finger = m > 127
        return self._finger

    @staticmethod
    def _mark_raw(raw, d, why):
        for r_ in raw:
            if tuple(r_["bbox"]) == tuple(d["bbox_xyxy"]):
                r_["reason"] = why

    def _record(self, rgb, masks, dets, out, cam, used):
        """Annotated wrist frame: outline + #id on each object, and ONE list in the top-left corner
        (id, class, confidence, world x y z, distance from the camera) that changes as the arm moves.
        spec03-runA B4: used = _process's detection_gate value (never recomputed here). An unused frame (moving / off view height / paused)
        is the plain image + one self.hud line in the top-left corner (no outline, no #id, no list; empty hud = the plain image)."""
        import cv2
        img = np.ascontiguousarray(rgb[:, :, ::-1])
        if not used:
            if self.hud:
                ov = img.copy(); cv2.rectangle(ov, (0, 0), (420, 22), (0, 0, 0), -1); img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
                cv2.putText(img, self.hud, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            self.rec_n += 1
            cv2.imwrite(os.path.join(self.rec_dir, f"f{self.rec_n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            return
        keep = {id(d) for d in out}
        tracks = list(self.tracker.tr); rows = []
        for i, d in enumerate(dets):
            if i >= len(masks) or id(d) not in keep:
                continue
            col = [(66, 135, 245), (60, 60, 235), (80, 220, 90), (40, 200, 245), (200, 70, 230)][d.get("class_id", 0) % 5]
            cs, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, col, 2)
            c = d["center_xyz_m"]
            near = [t for t in tracks if np.linalg.norm(t["center"][:2] - np.asarray(c[:2])) < 0.03]
            tid = near[0]["id"] if near else 0
            x0, y0 = int(d["bbox_xyxy"][0]), int(max(12, d["bbox_xyxy"][1]))
            cv2.putText(img, f"#{tid}", (x0, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"#{tid}", (x0, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            rows.append((tid, d["class_name"], d["conf"], c, d["distance_from_camera_m"], col))
        rows.sort(key=lambda r: r[0])
        lines = [(self.hud or "video", (0, 255, 255))] + \
                [(f"#{t:<2d} {n:<9s} {cf:4.2f}  x{c[0]:7.3f} y{c[1]:7.3f} z{c[2]:6.3f}  d{dd:5.3f}m", col) for t, n, cf, c, dd, col in rows]
        h = 6 + 16 * len(lines)
        ov = img.copy(); cv2.rectangle(ov, (0, 0), (420, h), (0, 0, 0), -1); img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
        for k, (txt, col) in enumerate(lines):
            cv2.putText(img, txt, (5, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        self.rec_n += 1
        cv2.imwrite(os.path.join(self.rec_dir, f"f{self.rec_n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    def fg_query(self, center_xy, radius_m, z_lo, z_hi, t_min=None, max_speed=None):
        """S2c-2: the newest retained frame (fg_latest) as fg_circle_stats(center_xy, radius_m, z_lo, z_hi) + dict(t, cam_z, speed, finger_deg).
        None = no frame, or its send time is not later than t_min (sim seconds), or its camera speed is above max_speed (m/s)."""
        fl = getattr(self, "fg_latest", None)
        if not fl:
            return None
        if t_min is not None and not fl["t"] > t_min:
            return None
        if max_speed is not None and not fl["speed"] <= max_speed:
            return None
        return dict(fg_circle_stats(fl["pts"], center_xy, radius_m, z_lo, z_hi), t=fl["t"], cam_z=fl["cam_z"], speed=fl["speed"], finger_deg=fl["finger_deg"])

    def blob_near(self, xy, radius=0.04, max_age_s=0.25):
        """Newest class-free blob within `radius` of xy: (blob, age_s), or (None, age_s) / (None, None)."""
        if not self.blobs_latest:
            return None, None
        t, bl, cam = self.blobs_latest; age = self.sim_f / 60.0 - t
        if age > max_age_s:
            return None, age
        best = None
        for b in bl:
            d = float(np.hypot(b["xy"][0] - xy[0], b["xy"][1] - xy[1]))
            if d <= radius and (best is None or d < best[0]):
                best = (d, b)
        return (best[1] if best else None), age

    def tracks(self, cls=None, min_n=1):
        return self.tracker.snapshot(cls, min_n)


async def selftest(tag="t1", seconds=6.0):
    """Arm moves along a sweep while video mode runs; report rates, latency, and track stability vs stage truth."""
    import omni.kit.app
    app = omni.kit.app.get_app(); out = {}
    try:
        oc = builtins._lab_oc; pose = oc["_pose"]
        live = Live(oc); await live.start()
        # go to view A (existing config) and let the arm settle while the stream runs
        va = oc["_view_poses"]()[0]
        p0, q0 = pose("/World/IKTarget")
        n = 90
        for i in range(1, n + 1):
            u = i / n; s = u * u * (3 - 2 * u)
            pose("/World/IKTarget", (np.asarray(p0) + s * (np.asarray(va["position_m"]) - np.asarray(p0))).tolist(), oc["_slerp"](q0, va["quaternion_wxyz"], s))
            await app.next_update_async()
        t0 = time.time(); f0 = live.sim_f; nf0, np0 = live.n_frames, live.n_proc
        for i in range(int(seconds * 60)):
            await app.next_update_async()
        dt = time.time() - t0
        tk = live.tracks()
        out = dict(wall_s=round(dt, 2), app_fps=round((live.sim_f - f0) / dt, 1), cam_frames_per_s=round((live.n_frames - nf0) / dt, 1),
                   processed_per_s=round((live.n_proc - np0) / dt, 1), latency_ms_mean=round(float(np.mean(live.lat_ms)), 0) if live.lat_ms else None,
                   latency_ms_p95=round(float(np.percentile(live.lat_ms, 95)), 0) if live.lat_ms else None, last_info=getattr(live, "last_info", None),
                   errors=live.errors[:5],
                   tracks=[dict(id=t["id"], cls=t["class_name"], conf=round(t["conf"], 2), n=t["n"], center=[round(float(v), 4) for v in t["center"]],
                                spread_mm=round(1000 * float(np.max(np.std(np.array(t["hist"]), 0))), 2)) for t in tk])
        await live.stop()
    except Exception:
        import traceback; out["error"] = traceback.format_exc()
    os.makedirs(os.path.join(ROOT, "outputs", "lab", "live"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "outputs", "lab", "live", f"selftest_{tag}.json"), "w"), indent=1, default=str)


def start_selftest(tag="t1", seconds=6.0):
    builtins._lab_self_task = asyncio.ensure_future(selftest(tag, seconds))
