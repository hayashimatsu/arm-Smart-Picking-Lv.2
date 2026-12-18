"""Shared helpers of the arm stack (loaded by Picker / api via exec): CFG, _load_arm_stack, _cached_prim, _pose, _slerp,
_view_poses, and the YOLO photo-server starter (_request / _ensure_server, used only by api._start).

0b-B07: the old one-click perception flow (_run / _observe / _move_to / _dump_gt / _merge / HTML report / one_click())
is deleted; it read the stage truth for its report and only the old Picker flow reached it. sort() uses the video-mode
perception in features/camera/live_perception.py.
"""
import asyncio, builtins, datetime, json, os, socket, subprocess, sys, time, traceback
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys._getframe().f_code.co_filename))))
if not os.path.isfile(os.path.join(ROOT, "features", "config.json")):
    # The Isaac Sim Script Editor execs a copy of this file from a temp path (e.g. /tmp/...),
    # so co_filename does not point at the real project directory. Fall back to the folder of the open scene.
    import omni.usd
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(omni.usd.get_context().get_stage().GetRootLayer().realPath)))
CFG = json.load(open(os.path.join(ROOT, "features", "config.json"), encoding="utf-8"))
OUT = os.path.join(ROOT, "outputs", "oneclick")
ARM_MODULES = ["pose_math"]   # same-named modules an older project may have left in sys.modules


def _load_arm_stack():
    """Load this folder's scripts/ IK and capture code into a separate namespace (always reads the latest version from disk)."""
    import omni.usd
    stage_path = omni.usd.get_context().get_stage().GetRootLayer().realPath
    if not stage_path or os.path.dirname(os.path.dirname(os.path.abspath(stage_path))) != ROOT:
        raise RuntimeError(f"The currently open stage is not the one in this folder's scenes/: {stage_path}")
    scripts = os.path.join(ROOT, "features", "motion")
    for m in ARM_MODULES:            # avoid reusing same-named modules already loaded by an older project
        sys.modules.pop(m, None)
    if scripts in sys.path:
        sys.path.remove(scripts)
    sys.path.insert(0, scripts)
    import omni.timeline
    tl = omni.timeline.get_timeline_interface()
    tl.set_auto_update(True)        # a stalled Replicator step can leave it off -> physics frozen (see scripts/d455_capture.py)
    if not tl.is_playing():
        tl.play()
    ns = {}
    for path in (os.path.join(scripts, "ik_controller.py"), os.path.join(ROOT, "features", "camera", "d455_capture.py")):
        ns["__file__"] = path
        exec(compile(open(path, encoding="utf-8").read(), path, "exec"), ns)
    return ns


def _cached_prim(cls, path):
    """Shared cache, see scripts/prim_cache.py (avoids leaking physics views)."""
    import builtins as _b, os as _os
    fn = getattr(_b, "_nhc_cached_prim_fn", None)
    if fn is None:
        p = _os.path.join(os.path.join(ROOT, "features", "motion"), "prim_cache.py"); g = {"__file__": p}
        exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g)
        fn = g["cached_prim"]; setattr(_b, "_nhc_cached_prim_fn", fn)
    return fn(cls, path)


_IK_TARGET_ATTR = "_arm310d_ik_target_last"      # builtins dict {"p": [x,y,z], "q": [w,x,y,z]} = the pose this program last wrote to /World/IKTarget (ik_controller reads the same variable)
IK_TARGET_PATH = "/World/IKTarget"


def _pose(path, xyz=None, quat=None):
    """Write (xyz and quat given) or read the pose of /World/IKTarget.  0b-B15-final: the write still goes to the Fabric prim (the picture), and is
    remembered in the Python variable _IK_TARGET_ATTR; the read returns that variable (never a read-back from the physics / Fabric state).  While nothing
    has been written yet the variable is seeded from the FK TCP pose of the reported joint angles (arm_pose), the same seed ik_controller uses."""
    if path != IK_TARGET_PATH:
        raise ValueError(f"_pose only handles {IK_TARGET_PATH}: {path}")
    if xyz is None:
        d = getattr(builtins, _IK_TARGET_ATTR, None)
        if not d or d.get("p") is None:
            ap = getattr(builtins, "_arm310d_arm_pose", None)
            if ap is None:
                raise RuntimeError("IK target has not been written yet and arm_pose is not registered")
            p0, q0 = ap.tcp(ap.read_q())
            d = dict(p=[float(v) for v in p0], q=[float(v) for v in q0]); setattr(builtins, _IK_TARGET_ATTR, d)
        return list(d["p"]), list(d["q"])
    from isaacsim.core.experimental.prims import XformPrim
    import isaacsim.core.experimental.utils.backend as backend_utils
    prim = _cached_prim(XformPrim, path)
    with backend_utils.use_backend("fabric", raise_on_fallback=True):
        prim.set_world_poses(np.array([xyz]), np.array([quat]))
    setattr(builtins, _IK_TARGET_ATTR, dict(p=[float(v) for v in xyz], q=[float(v) for v in quat]))


def _slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return (q / np.linalg.norm(q)).tolist()


async def _request(obj, timeout=60):
    reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", CFG["port"]), timeout=3)
    try:
        data = json.dumps(obj).encode()
        writer.write(len(data).to_bytes(4, "big") + data); await writer.drain()
        n = int.from_bytes(await asyncio.wait_for(reader.readexactly(4), timeout), "big")
        return json.loads(await asyncio.wait_for(reader.readexactly(n), timeout))
    finally:
        writer.close()


async def _ensure_server():
    import omni.kit.app
    src = os.path.join(ROOT, "features", "yolo", "yolo_server.py")
    try:
        r = await _request({"cmd": "ping"}, 5)
        if r.get("src_mtime") == os.path.getmtime(src):
            return "already_running"
        await _request({"cmd": "quit"}, 5)      # server code has changed -> restart to avoid running a stale version
        for _ in range(30):
            await omni.kit.app.get_app().next_update_async()
    except Exception:
        pass
    py = CFG["yolo_python"] if os.path.isabs(CFG["yolo_python"]) else os.path.join(ROOT, CFG["yolo_python"])
    os.makedirs(OUT, exist_ok=True)               # (the deleted _set_status used to create it)
    log = open(os.path.join(OUT, "yolo_server.log"), "a")
    subprocess.Popen([py, os.path.join(ROOT, "features", "yolo", "yolo_server.py")], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t = time.time()
    while time.time() - t < 120:
        for _ in range(10):
            await omni.kit.app.get_app().next_update_async()
        try:
            await _request({"cmd": "ping"}, 5); return "started"
        except Exception:
            pass
    raise RuntimeError("YOLO server did not start within 120 seconds, check outputs/oneclick/yolo_server.log")


def _view_poses():
    """View list from config: each has name + IK target pose (offset_z_m is relative to view A)."""
    a = CFG["view_pose_A"]
    poses = []
    for v in CFG.get("views", [{"name": "A"}]):
        p = list(v.get("position_m", a["position_m"]))
        p[2] += v.get("offset_z_m", 0.0)
        poses.append(dict(name=v["name"], position_m=p, quaternion_wxyz=v.get("quaternion_wxyz", a["quaternion_wxyz"])))
    return poses
