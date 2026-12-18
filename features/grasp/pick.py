"""Shared base for the sort() pickers (Isaac Sim; loaded via exec by fast_pick.py -> FastPicker -> LivePicker -> SortPicker).

0b-B07: the old single-class Picker flow (cycle / diagnose / run / HTML report / pick() / pick_status(), which read the
stage truth to decide retries) is deleted. What is left is only what sort() reaches:
  ensure_sim(), GRIPPER_CLOSE_DEG, failed_skip() / MAX_ATTEMPTS (ISSUE-003c),
  Picker.__init__ / frames / tcp / step / basket_box / arm_base_xy, and the helpers _load / _module / _reg / _status they need.
"""
import builtins, datetime, json, os, time, types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # loaded by demo_start.py with __file__ set
OUT = os.path.join(ROOT, "outputs", "pick")
REG = "_pick_registry"
TCP = "/World/ArmWithHandOnly/Robotiq_2F_85/Robotiq_2F_85/base_link/tcp"
ARM_BASE = "/World/ArmWithHandOnly/NHC12_A00/base_link"
BASKET = "/World/container_h20"
GRIPPER_CLOSE_DEG = 47.0          # fully closed (nothing between the fingers)
MAX_ATTEMPTS = 3                  # ISSUE-003c (Lin 11/24): 1 attempt + 2 retries per place, then skipped (was: after 2 failures)


def failed_skip(failed, k, max_attempts=None):
    """ISSUE-003c: skip a place only after max_attempts (default MAX_ATTEMPTS = 3) failed attempts there (failed = {xy key: failures})"""
    return failed.get(k, 0) >= (max_attempts or globals().get("MAX_ATTEMPTS", 3))


def _load(path, **extra):
    g = dict(NO_AUTORUN=True, __file__=path, **extra)
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), g)
    return g


def _module(path, name):
    m = types.ModuleType(name); m.__file__ = path
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), m.__dict__)
    return m


def _reg():
    if not hasattr(builtins, REG):
        setattr(builtins, REG, {"task": None, "status": {"state": "idle"}})
    return getattr(builtins, REG)


def _status(**kw):
    st = _reg()["status"]; st.update(kw); st["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    os.makedirs(OUT, exist_ok=True)
    json.dump(st, open(os.path.join(OUT, "latest_status.json"), "w"), indent=1, default=str)


async def ensure_sim(frames=20):
    """Timeline playing with auto-update on (a stalled Replicator step leaves it off -> arm and physics freeze)."""
    import omni.timeline, omni.kit.app
    tl = omni.timeline.get_timeline_interface()
    tl.set_auto_update(True)
    if not tl.is_playing():
        tl.play()
    for _ in range(frames):
        await omni.kit.app.get_app().next_update_async()


class Picker:
    def __init__(self):
        self.oc = _load(os.path.join(ROOT, "features", "camera", "one_click.py"))
        self.oc["CFG"]["open_browser"] = False
        self.planner = _module(os.path.join(ROOT, "features", "grasp", "planner.py"), "grasp_planner")
        self.geo = _module(os.path.join(ROOT, "features", "camera", "geometry.py"), "grasp_geometry")
        self.pm = _module(os.path.join(ROOT, "features", "motion", "pose_math.py"), "grasp_pose_math")
        self.grip = _load(os.path.join(ROOT, "features", "motion", "gripper_controller.py"))
        self.ns = None
        self.hold_cmd = GRIPPER_CLOSE_DEG
        self.order_by = "arm_base"
        self.log = []
        self.images = []

    # ---------------------------------------------------------------- helpers
    async def frames(self, n):
        import omni.kit.app
        app = omni.kit.app.get_app()
        for _ in range(n):
            await app.next_update_async()

    def tcp(self):
        """0b-B11: TCP pose (xyz list, wxyz list) = FK of the reported arm joint angles; `arm_pose` is the single copy fast_pick.load_picker_class passes in."""
        return arm_pose.tcp(arm_pose.read_q())

    def step(self, name, **kw):
        rec = dict(step=name, t=round(time.time() - self.t0, 2), **kw)
        self.log.append(rec); _status(step=name)
        return rec

    def basket_box(self):
        """0b-B15-final: the base picker has no destination of its own; the sort's SortPicker (features/sort/sort_parts.py) overrides this with the cached static box."""
        raise NotImplementedError("Picker.basket_box: use the subclass that knows its destination (SortPicker.basket_box)")

    def arm_base_xy(self):
        """0b-B15-final: static arm base xy = arm_pose.base_xy() (the base read once at start by arm_pose.load_static_from_stage)."""
        return arm_pose.base_xy()
