"""features/sort/wall_contact_counter.py -- count real PhysX contacts of the arm and of the HELD part with the 4 vertical walls of the
source basket (record only: nothing here is used by any grasp / motion / place decision).

Data source: PhysX contact report (omni.physx subscribe_contact_report_events), never a geometric pre-check. While running, a
PhysxContactReportAPI (threshold 0) is applied in the SESSION layer to the 5 basket colliders (4 walls + floor) and to the 8 gripper
finger / knuckle links (finger contacts = the physical evidence of what is held); stop() unsubscribes and puts those session-layer
specs back exactly as they were (nothing is ever written to the root layer, the session layer is never cleared).

Definitions (the B1 / B2 ruler):
  walls       BASKET/{wall_xn, wall_xp, wall_yn, wall_yp}. BASKET/floor is NOT a wall: arm-floor contacts go to arm_floor_* only.
              Target bins (/World/Bins/*) and anything else are ignored.
  arm         any rigid body under ARM_ROOT (NHC12 links, wrist camera, gripper body, knuckles, fingers / pads).
  held part   a PARTS_ROOT/<name> body, only inside a holding window: from the mark "kN:closed" with holding=True until the gripper
              starts opening (open_to / release), "kN:released", "kN:abort", "kN:drop_in_carry" or "home". Inside the window a part is
              held only with physical evidence NOW: it touched a LEFT and a RIGHT finger link within HELD_FINGER_GRACE_FRAMES, or it moved
              with the TCP since the close (|d part - d tcp| <= COMOVE_TOL_M) and rose >= LIFT_MIN_M above its pose at the close.
              The static truth0 / gt_name / target guess is never used for this. Parts touching a wall without that are "free"
              (diagnostics only, never in a total).
  contact     a FOUND / PERSIST header with a point at separation <= TOUCH_SEP_M or a non-zero impulse (LOST and speculative
              points still millimetres away with no impulse are not contacts).
  episode     one (collider body, wall) pair in contact on consecutive physics steps; a pause of more than EPISODE_GAP_FRAMES steps
              starts a new episode. frames = physics steps in contact.

Public use (inside Kit; sort_run in features/sort/sort_parts.py does exactly this for every sort()):
    ns = {"__file__": p}; exec(compile(open(p).read(), p, "exec"), ns)          # p = this file (always the latest from disk)
    wall = ns["WallContactCounter"]()                                            # options: basket=, arm_root=, parts_root=, finger_links=
    wall.start()                         # applies the session APIs, subscribes contact report + physics step events
    wall.bind(picker)                    # the active picker: _leg_name(), target_name, truth() (name -> xyz), tcp() ((xyz, quat))
    wall.on_mark(picker, name, **kw)     # every picker mark ("kN:leg_start", "kN:closed" holding=..., "kN:released", ...)
    wall.on_gripper_open(picker)         # the gripper starts opening (open_to / release): the holding window ends
    wall.stop()                          # unsubscribe + restore the session layer (safe to call twice; also on the exception path)
    rep = wall.report()                  # full report (schema below); wall.summary() = the same without the event lists
The pure core (on_step(dt), on_contacts(rows), on_mark, report) runs without Kit (tests/test_wall_contact_counter.py).

Report schema (SCHEMA "wall_contact/1"; all counts are int):
    ok, error, schema, episode_gap_frames, touch_sep_m, held_finger_grace_frames, comove_tol_m, lift_min_m, frames_total, sim_s, picks,
    arm_wall_contacts, arm_wall_contact_frames, held_part_wall_contacts, held_part_wall_contact_frames,
    total_wall_contacts (= arm + held), total_wall_contact_frames (= arm + held), picks_with_wall_contact (picks k >= 1 with a wall event),
    arm_floor_contacts, arm_floor_contact_frames                                 (observed apart, never in a total)
    events[]       k (pick number in this sort, 1.. ; 0 = before the first pick), k_local ("kN" of the picker), target (the picker's
                   target name, a label only), collider_type ("arm" | "held_part"), collider_prim (link or part body path), collider_shape,
                   wall, start_frame, end_frame, frames, start_sim_s, leg (leg at the episode start without the "kN:" prefix), leg_raw,
                   max_separation (deepest contact = max(-separation), m), max_impulse (largest |impulse| of a point, N s), held_by
    floor_events[] the same for arm-floor episodes
    diagnostics    raw_callbacks, raw_headers, free_part_wall_contacts / _frames, held_by (fingers / moves_with_tcp step counts),
                   finger_part_rows, holds[] (each holding window: k, target label, start_frame, pinched = parts touched by both fingers),
                   apis_applied, errors
"""
import builtins
import math
import re

SCHEMA = "wall_contact/1"
EPISODE_GAP_FRAMES = 6            # physics steps (1/60 s) without contact that still belong to the same episode; more = a new episode
TOUCH_SEP_M = 0.001               # a point within 1 mm (or with any impulse) is a real contact
HELD_FINGER_GRACE_FRAMES = 6      # finger contact this recent still counts as "touching the fingers now"
COMOVE_TOL_M = 0.010              # moves-with-TCP evidence: part displacement minus TCP displacement since the close
LIFT_MIN_M = 0.010                # ... and the part rose at least this much above its pose at the close (left its rest)

BASKET = "/World/container_h20/container_h20_inst/BasketColliders"
WALLS = ("wall_xn", "wall_xp", "wall_yn", "wall_yp")
FLOOR = "floor"
ARM_ROOT = "/World/ArmWithHandOnly"
PARTS_ROOT = "/World/Parts"
GRIPPER = ARM_ROOT + "/Robotiq_2F_85/Robotiq_2F_85"
FINGER_LINKS = {side: [f"{GRIPPER}/{side}_{n}" for n in ("inner_finger", "outer_finger", "inner_knuckle", "outer_knuckle")]
                for side in ("left", "right")}
SUMMARY_INT_FIELDS = ("arm_wall_contacts", "arm_wall_contact_frames", "held_part_wall_contacts", "held_part_wall_contact_frames",
                      "total_wall_contacts", "total_wall_contact_frames", "picks_with_wall_contact", "arm_floor_contacts", "arm_floor_contact_frames")
_KMARK = re.compile(r"^k(\d+):(.*)$")
_END_HOLD = ("released", "abort", "drop_in_carry")
THRESHOLD = "physxContactReport:threshold"
_ACTIVE = "_wall_contact_counter_active"            # builtins slot: the running counter (a leftover is stopped by the next start)


def _under(path, root):
    return path == root or path.startswith(root + "/")


class WallContactCounter:
    def __init__(self, basket=BASKET, arm_root=ARM_ROOT, parts_root=PARTS_ROOT, finger_links=None, gap_frames=EPISODE_GAP_FRAMES):
        self.basket, self.arm_root, self.parts_root = basket, arm_root, parts_root
        self.finger_links = FINGER_LINKS if finger_links is None else finger_links
        self._side = {p: s for s, ps in self.finger_links.items() for p in ps}
        self.gap = int(gap_frames)
        self.frame = 0; self.sim_s = 0.0
        self.started = False; self.stopped = False; self.error = None
        self.picker = None; self.k = 0; self._kkey = None; self.k_local = None
        self.hold = None                                    # dict(k, f0, tcp0, p0) while the gripper holds something
        self._open = {}                                     # (cat, body, wall) -> open episode
        self.episodes = []                                  # closed + open episodes (dicts), in start order
        self._finger = {}                                   # part body -> {"left": last frame, "right": last frame}
        self._pose_cache = (None, None)
        self.diag = dict(raw_callbacks=0, raw_headers=0, free_part_wall_contacts=0, free_part_wall_contact_frames=0,
                         held_by=dict(fingers=0, moves_with_tcp=0), finger_part_rows=0, holds=[], apis_applied=[], errors=[])
        self._free_last = {}
        self._subs = []; self._patched = []; self._paths = {}

    # ------------------------------------------------------------ picker context
    def bind(self, picker):
        if picker is not self.picker:
            self.picker = picker

    def _leg(self):
        try:
            return self.picker._leg_name() if self.picker is not None else None
        except Exception:
            return None

    def _target(self):
        return getattr(self.picker, "target_name", None) if self.picker is not None else None

    def on_mark(self, picker, name, **kw):
        self.bind(picker)
        m = _KMARK.match(str(name))
        if not m:
            if name == "home":
                self.hold = None
            return
        key = (id(picker), int(m.group(1)))
        if key != self._kkey:                                # a new pick (this picker's kN seen for the first time)
            self._kkey = key; self.k += 1; self.k_local = f"k{m.group(1)}"; self.hold = None
        sub = m.group(2)
        if sub == "closed":
            self.hold = None
            if kw.get("holding"):
                self.hold = dict(k=self.k, f0=self.frame, tcp0=self._tcp(), p0=self._poses(fresh=True))
                if len(self.diag["holds"]) < 500:                             # audit: which part the fingers really held in each window
                    self.diag["holds"].append(dict(k=self.k, k_local=self.k_local, target=self._target(), start_frame=self.frame, pinched=[]))
        elif sub in _END_HOLD:
            self.hold = None

    def on_gripper_open(self, picker):
        self.bind(picker); self.hold = None

    def _tcp(self):
        try:
            return [float(v) for v in self.picker.tcp()[0]]
        except Exception as e:
            self._err("tcp", e); return None

    def _poses(self, fresh=False):
        """Part positions now (name -> xyz) from the picker's PhysX read; cached per physics step."""
        if not fresh and self._pose_cache[0] == self.frame:
            return self._pose_cache[1]
        try:
            p = {k: [float(x) for x in v] for k, v in (self.picker.truth() or {}).items()}
        except Exception as e:
            self._err("poses", e); p = None
        self._pose_cache = (self.frame, p)
        return p

    def _err(self, where, e):
        if len(self.diag["errors"]) < 20:
            self.diag["errors"].append(f"{where}: {e!r}"[:200])

    # ------------------------------------------------------------ pure core
    def on_step(self, dt):
        self.frame += 1; self.sim_s += float(dt)

    def _held_by(self, body):
        """Physical evidence that `body` is held right now (None = not held)."""
        if self.hold is None:
            return None
        ft = self._finger.get(body) or {}
        if all(self.frame - ft.get(s, -10 ** 9) <= HELD_FINGER_GRACE_FRAMES for s in ("left", "right")):
            return "fingers"
        name = body[len(self.parts_root) + 1:]
        p0 = (self.hold.get("p0") or {}).get(name); t0 = self.hold.get("tcp0")
        if p0 is None or t0 is None:
            return None
        pn = (self._poses() or {}).get(name); tn = self._tcp()
        if pn is None or tn is None:
            return None
        d = math.dist([a - b for a, b in zip(pn, p0)], [a - b for a, b in zip(tn, t0)])
        if d <= COMOVE_TOL_M and pn[2] - p0[2] >= LIFT_MIN_M:
            return "moves_with_tcp"
        return None

    def _part_body(self, actor, collider):
        for p in (actor, collider):
            if _under(p, self.parts_root) and p != self.parts_root:
                return self.parts_root + "/" + p[len(self.parts_root) + 1:].split("/")[0]
        return None

    def on_contacts(self, rows):
        """rows: dict(type "FOUND" | "PERSIST" | "LOST", actor0, actor1, collider0, collider1, points=[(separation m, |impulse|), ...])
        of ONE physics step (the current self.frame)."""
        self.diag["raw_callbacks"] += 1; self.diag["raw_headers"] += len(rows)
        f = self.frame; walls = []
        for r in rows:
            if "LOST" in str(r.get("type", "")):
                continue
            pts = r.get("points") or []
            if not any(s <= TOUCH_SEP_M or abs(i) > 0.0 for s, i in pts):
                continue
            sides = [(r["actor0"], r["collider0"]), (r["actor1"], r["collider1"])]
            depth = max([max(0.0, -s) for s, _ in pts] or [0.0]); imp = max([abs(i) for _, i in pts] or [0.0])
            bi = next((i for i, (a, c) in enumerate(sides) if _under(c, self.basket) or _under(a, self.basket)), None)
            if bi is None:                                                    # finger <-> part: the holding evidence
                for i, (a, c) in enumerate(sides):
                    s = self._side.get(a)
                    if s is not None:
                        pb = self._part_body(*sides[1 - i])
                        if pb is not None:
                            ft = self._finger.setdefault(pb, {}); ft[s] = f; self.diag["finger_part_rows"] += 1
                            h = self.diag["holds"][-1] if (self.hold is not None and self.diag["holds"]) else None
                            if h is not None and pb not in h["pinched"] and all(f - ft.get(x, -10 ** 9) <= HELD_FINGER_GRACE_FRAMES for x in ("left", "right")):
                                h["pinched"].append(pb)
                continue
            wa, wc = sides[bi]; oa, oc = sides[1 - bi]
            wp = wc if _under(wc, self.basket) else wa
            wall = wp[len(self.basket) + 1:].split("/")[0]
            if wall not in WALLS and wall != FLOOR:
                continue
            walls.append((wall, oa, oc, depth, imp))
        for wall, oa, oc, depth, imp in walls:                                 # after the finger rows of this step are in
            if _under(oa, self.arm_root) or _under(oc, self.arm_root):
                body = oa if _under(oa, self.arm_root) else oc
                self._touch("arm" if wall != FLOOR else "arm_floor", body, oc, wall, depth, imp, None)
                continue
            pb = self._part_body(oa, oc)
            if pb is None or wall == FLOOR:
                continue
            how = self._held_by(pb)
            if how:
                self._touch("held_part", pb, oc, wall, depth, imp, how)
            else:
                lf = self._free_last.get((pb, wall))
                if lf != f:
                    if lf is None or f - lf - 1 > self.gap:
                        self.diag["free_part_wall_contacts"] += 1
                    self.diag["free_part_wall_contact_frames"] += 1
                    self._free_last[(pb, wall)] = f

    def _touch(self, cat, body, shape, wall, depth, imp, how):
        f = self.frame; key = (cat, body, wall); e = self._open.get(key)
        if e is not None and e["end_frame"] == f:                             # the same pair again in this step
            e["max_separation"] = max(e["max_separation"], depth); e["max_impulse"] = max(e["max_impulse"], imp); return
        if e is None or f - e["end_frame"] - 1 > self.gap:
            leg = self._leg(); m = _KMARK.match(str(leg)) if leg else None
            e = dict(k=self.k, k_local=self.k_local, target=self._target(), collider_type=cat, collider_prim=body, collider_shape=shape,
                     wall=wall, start_frame=f, end_frame=f, frames=0, start_sim_s=round(self.sim_s, 4),
                     leg=m.group(2) if m else leg, leg_raw=leg, max_separation=0.0, max_impulse=0.0, held_by=how)
            self._open[key] = e; self.episodes.append(e)
        e["end_frame"] = f; e["frames"] += 1
        e["max_separation"] = max(e["max_separation"], depth); e["max_impulse"] = max(e["max_impulse"], imp)
        if how:
            self.diag["held_by"][how] += 1

    def report(self):
        ev = [dict(e, max_separation=round(e["max_separation"], 6), max_impulse=round(e["max_impulse"], 6)) for e in self.episodes]
        arm = [e for e in ev if e["collider_type"] == "arm"]; held = [e for e in ev if e["collider_type"] == "held_part"]
        flo = [e for e in ev if e["collider_type"] == "arm_floor"]
        r = dict(schema=SCHEMA, ok=bool(self.started and self.error is None), error=self.error, started=self.started, stopped=self.stopped,
                 episode_gap_frames=self.gap, touch_sep_m=TOUCH_SEP_M, held_finger_grace_frames=HELD_FINGER_GRACE_FRAMES,
                 comove_tol_m=COMOVE_TOL_M, lift_min_m=LIFT_MIN_M, frames_total=int(self.frame), sim_s=round(self.sim_s, 3), picks=int(self.k),
                 arm_wall_contacts=len(arm), arm_wall_contact_frames=sum(e["frames"] for e in arm),
                 held_part_wall_contacts=len(held), held_part_wall_contact_frames=sum(e["frames"] for e in held))
        r["total_wall_contacts"] = r["arm_wall_contacts"] + r["held_part_wall_contacts"]
        r["total_wall_contact_frames"] = r["arm_wall_contact_frames"] + r["held_part_wall_contact_frames"]
        r["picks_with_wall_contact"] = len({e["k"] for e in arm + held if e["k"] >= 1})
        r["arm_floor_contacts"] = len(flo); r["arm_floor_contact_frames"] = sum(e["frames"] for e in flo)
        r["events"] = arm + held
        r["events"].sort(key=lambda e: (e["start_frame"], e["collider_prim"], e["wall"]))
        r["floor_events"] = flo
        r["diagnostics"] = dict(self.diag, held_by=dict(self.diag["held_by"]), holds=[dict(h, pinched=list(h["pinched"])) for h in self.diag["holds"]],
                                apis_applied=list(self.diag["apis_applied"]), errors=list(self.diag["errors"]))
        return r

    def summary(self):
        """result.json block: the counts without the event lists; without a started run only ok / error (no phantom zeros)."""
        r = self.report()
        if not r["ok"]:
            return dict(schema=SCHEMA, ok=False, error=r["error"] or "counter not started", diagnostics=r["diagnostics"])
        r["n_events"] = len(r.pop("events")); r["n_floor_events"] = len(r.pop("floor_events"))
        return r

    # ------------------------------------------------------------ Kit (PhysX + session layer)
    def start(self):
        """Apply the contact report API (session layer) and subscribe. Raises if PhysX is not reachable (nothing faked)."""
        old = getattr(builtins, _ACTIVE, None)
        if old is not None and old is not self:
            try:
                old.stop()
            except Exception as e:
                self._err("stop leftover", e)
        from omni.physx import get_physx_simulation_interface, get_physx_interface
        from pxr import PhysicsSchemaTools
        self._tools = PhysicsSchemaTools
        try:
            for n in WALLS + (FLOOR,):
                self._apply_api(f"{self.basket}/{n}", required=True)
            for p in self._side:
                self._apply_api(p, required=False)
            self._subs.append(get_physx_simulation_interface().subscribe_contact_report_events(self._on_physx_contacts))
            self._subs.append(get_physx_interface().subscribe_physics_step_events(self.on_step))
        except Exception:
            self.stop(); raise
        self.started = True; setattr(builtins, _ACTIVE, self)
        return self

    def _stage(self):
        import omni.usd as _ousd
        return _ousd.get_context().get_stage()

    def _apply_api(self, path, required):
        from pxr import PhysxSchema, Sdf, Usd
        st = self._stage(); sl = st.GetSessionLayer(); prim = st.GetPrimAtPath(path)
        if not prim.IsValid():
            if required:
                raise RuntimeError(f"wall_contact_counter: prim {path} not found (open scenes/lab_cell_g1.usda)")
            self._err("missing prim", path); return
        had_api = bool(prim.HasAPI(PhysxSchema.PhysxContactReportAPI))
        chain = []; q = Sdf.Path(path)
        while q != Sdf.Path.absoluteRootPath:
            chain.append(q); q = q.GetParentPath()
        spec = sl.GetPrimAtPath(path)
        had_thr = bool(spec and THRESHOLD in spec.properties)
        rec = dict(path=path, existed=[str(c) for c in chain if sl.GetPrimAtPath(c)], chain=[str(c) for c in chain], had_api=had_api,
                   api_before=spec.GetInfo("apiSchemas") if spec and spec.HasInfo("apiSchemas") else None,
                   had_thr=had_thr, thr_before=spec.properties[THRESHOLD].default if had_thr else None)
        self._patched.append(rec)                                             # recorded BEFORE the edit: stop() can always undo it
        with Usd.EditContext(st, sl):
            api = PhysxSchema.PhysxContactReportAPI(prim) if had_api else PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)                                # threshold 0 during counting, also on prims that already had the API
        self.diag["apis_applied"].append(dict(path=path, applied=not had_api, threshold_zeroed=True))

    def _restore(self):
        from pxr import Sdf
        sl = self._stage().GetSessionLayer()
        for rec in reversed(self._patched):
            try:
                spec = sl.GetPrimAtPath(rec["path"])
                if spec:
                    if not rec.get("had_api"):                                 # an API that was already there is never touched
                        if rec["api_before"] is None:
                            spec.ClearInfo("apiSchemas")
                        else:
                            spec.SetInfo("apiSchemas", rec["api_before"])
                    if THRESHOLD in spec.properties:
                        if rec["had_thr"]:
                            spec.properties[THRESHOLD].default = rec["thr_before"]
                        else:
                            spec.RemoveProperty(spec.properties[THRESHOLD])
                for c in rec["chain"]:                                         # deepest first: specs this counter created and left empty
                    if c not in rec["existed"]:
                        s = sl.GetPrimAtPath(c)
                        if s and s.IsInert():
                            ed = Sdf.BatchNamespaceEdit(); ed.Add(c, Sdf.Path.emptyPath); sl.Apply(ed)
            except Exception as e:
                self._err("restore " + rec["path"], e)
        self._patched = []

    def stop(self):
        for s in self._subs:
            try:
                s.unsubscribe()
            except Exception as e:
                self._err("unsubscribe", e)
        self._subs = []
        try:
            self._restore()
        except Exception as e:
            self._err("restore", e)
        if getattr(builtins, _ACTIVE, None) is self:
            delattr(builtins, _ACTIVE)
        self.stopped = True
        return self

    def _path(self, i):
        p = self._paths.get(i)
        if p is None:
            p = self._paths[i] = str(self._tools.intToSdfPath(i))
        return p

    def _on_physx_contacts(self, headers, data):
        try:
            rows = []
            for h in headers:
                pts = [(float(d.separation), math.sqrt(sum(float(v) * float(v) for v in d.impulse)))
                       for d in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]]
                rows.append(dict(type=str(h.type), actor0=self._path(h.actor0), actor1=self._path(h.actor1),
                                 collider0=self._path(h.collider0), collider1=self._path(h.collider1), points=pts))
            self.on_contacts(rows)
        except Exception as e:
            self._err("contact callback", e)
