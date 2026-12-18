"""Wrist D455 capture (left eye only): RGB png + axial depth npy, camera pose and intrinsics.

Replaces the old capture_d455.py chain (7 modules), which also segmented / annotated the old red-cube demo.
Loaded by perception/one_click.py._load_arm_stack() into the same namespace as ik_controller.py.

    await capture(out_dir)            -> writes out_dir/rgb_left.png, out_dir/depth_axial_left.npy; returns info dict
    await snapshot(camera, png, size) -> one RGB picture from any camera prim (e.g. /World/FrontCamera)
Cameras render ONLY while a picture is taken (render products are created once, then switched on/off): an extra
camera left rendering every frame slowed the whole simulation down (2026-09-30: 3 leftover cameras -> 8.9 FPS).
    camera_intrinsics(stage, path)    -> fx, fy, cx, cy (pinhole, from focal length / aperture)
"""
import asyncio, builtins, math, os
import numpy as np

MOUNT_PATH = "/World/ArmWithHandOnly/Robotiq_2F_85/Robotiq_2F_85/base_link/d455_camera"
CAMERA_PATHS = {"left": MOUNT_PATH + "/RSD455/Camera_OmniVision_OV9782_Left"}
IK_TARGET_PATH = "/World/IKTarget"
WIDTH, HEIGHT = 640, 480                 # the YOLO model was trained on this size
REGISTRY = "_nhc_d455_capture_left"
_SCRIPTS_DIR = __import__("os").path.dirname(__import__("os").path.abspath(__file__))   # loaded with __file__ set
STEP_WATCHDOG_S = 5.0                    # step_async normally returns in < 1 s
STEP_GIVE_UP_S = 30.0


def _cached_prim(cls, path):
    """Shared cache, see scripts/prim_cache.py (avoids leaking physics views)."""
    import builtins as _b, os as _os
    fn = getattr(_b, "_nhc_cached_prim_fn", None)
    if fn is None:
        p = _os.path.join(_SCRIPTS_DIR, "..", "motion", "prim_cache.py"); g = {"__file__": p}
        exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g)
        fn = g["cached_prim"]; setattr(_b, "_nhc_cached_prim_fn", fn)
    return fn(cls, path)


def _registry():
    if not hasattr(builtins, REGISTRY):
        setattr(builtins, REGISTRY, dict(stage_id=None, rgb=None, depth=None))
    return getattr(builtins, REGISTRY)


async def _setup():
    """Render product + annotators for the left camera, created once per open stage."""
    import omni.usd, omni.replicator.core as rep
    ctx = omni.usd.get_context(); reg = _registry()
    if reg["stage_id"] == ctx.get_stage_id() and reg["rgb"] is not None:
        return
    path = CAMERA_PATHS["left"]
    if not ctx.get_stage().GetPrimAtPath(path).IsValid():
        raise RuntimeError(f"Camera prim not found: {path}")
    rp = rep.create.render_product(path, (WIDTH, HEIGHT))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); depth.attach(rp)
    reg.update(stage_id=ctx.get_stage_id(), rgb=rgb, depth=depth, render_product=rp, extra={})
    await render_step(8)
    _enable(rp, False)


def _enable(rp, on):
    try:
        rp.hydra_texture.set_updates_enabled(on)
        reg = _registry()
        if reg.get("render_product") is rp:             # P0-2b: only the camera Live uses (the registry's RP); another camera's _enable (snapshot) must not overwrite it
            reg["enabled_req"] = bool(on)               # the last state asked for (the hydra texture has no getter); only for the view-A-blind diagnosis
    except Exception:
        pass


def array_info(ann):
    """P0-2 diagnosis: (ndim, shape) of ann.get_data(); never raises (an error text goes into the shape slot)."""
    try:
        a = np.asarray(ann.get_data()); return int(a.ndim), list(a.shape)
    except Exception as exc:
        return -1, repr(exc)[:120]


def frame_usable(rgb, depth):
    """P0-2b: the same condition live_perception.Live._loop needs before it processes a frame: rgb 3-dim AND depth 2-dim."""
    return array_info(rgb)[0] == 3 and array_info(depth)[0] == 2


async def _frames_until_3d(rgb, max_frames, depth=None):
    """Up to max_frames app frames until rgb.get_data() is a 3-dim array (and, when depth is given, depth.get_data() a 2-dim one). Returns the 1-based frame index, or None."""
    import omni.kit.app
    for i in range(1, max_frames + 1):
        await omni.kit.app.get_app().next_update_async()
        if array_info(rgb)[0] == 3 and (depth is None or array_info(depth)[0] == 2):
            return i
    return None


async def recover_camera(rp, rgb, depth, steps, wait_frames=10, off_frames=5):
    """P0-2: change the camera state when the render product never gave a usable image (cold boot, first sort(): get_data() stays a 0-size 1-dim array).
    steps: letters in order. A = RP updates off -> a few app frames -> on; B = render_step(8) (Replicator step, sim time frozen);
    D = attach a second rgb + depth annotator pair to the same RP (live probe 2026-12-16: this woke a silent RP in 3 app frames on a hot Kit,
    A / B / E = enable -> render_step -> disable did not).  Each step is followed by a direct get_data() check; _enable swallows errors, so the outcome
    is recorded here.  "Works" means what Live needs (frame_usable): rgb 3-dim AND depth 2-dim (P0-2b: it used to look at rgb only).
    D keeps the old pair when it is usable, else swaps to the new pair when that one is.  D NEVER detaches anything (P0-2c: both pairs sit on the same RP
    and share one SyntheticData node per (template, RP); detaching the new pair deactivates the node and blinds the old pair too - live probe 2026-12-16).
    Returns dict(steps=[dict(step, ok, ...)], ok, rgb, depth): the annotators to use from now on."""
    import omni.kit.app
    out = []; cur_rgb, cur_depth = rgb, depth
    for step in steps:
        rec = dict(step=step, ok=False)
        try:
            if step == "A":
                _enable(rp, False)
                for _ in range(off_frames):
                    await omni.kit.app.get_app().next_update_async()
                _enable(rp, True)
                rec["first_3d_frame"] = await _frames_until_3d(cur_rgb, wait_frames, cur_depth)
            elif step == "B":
                _enable(rp, True)
                rec["render_step"] = str(await render_step(8)); rec["first_3d_frame"] = await _frames_until_3d(cur_rgb, 1, cur_depth)
            elif step == "D":
                import omni.replicator.core as rep
                rgb2 = rep.AnnotatorRegistry.get_annotator("rgb"); rgb2.attach(rp)
                depth2 = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); depth2.attach(rp)
                _enable(rp, True)
                f2 = await _frames_until_3d(rgb2, wait_frames, depth2); rec["first_3d_frame"] = f2
                rec["old_rgb_now"] = array_info(cur_rgb); rec["old_depth_now"] = array_info(cur_depth)      # P0-2b: both pairs' state after D (diagnosis)
                rec["new_rgb_now"] = array_info(rgb2); rec["new_depth_now"] = array_info(depth2)
                if frame_usable(cur_rgb, cur_depth):
                    rec["kept_old_annotators"] = True                                      # P0-2c: no detach (shared node)
                elif frame_usable(rgb2, depth2):
                    cur_rgb, cur_depth = rgb2, depth2; rec["swapped_annotators"] = True
                # else: neither pair gives a usable frame; still no detach (P0-2c: it would also kill the old pair's node)
            else:
                rec["error"] = "unknown step"
            rec["ok"] = frame_usable(cur_rgb, cur_depth)
        except Exception as exc:
            rec["error"] = repr(exc)[:200]
        rec["rgb_after"] = array_info(cur_rgb); rec["depth_after"] = array_info(cur_depth); out.append(rec)
        if rec["ok"]:
            break
    return dict(steps=out, ok=bool(out) and out[-1]["ok"], rgb=cur_rgb, depth=cur_depth)


async def _rendering(rp, frames=3):
    """Switch a render product on and let it produce fresh frames."""
    import omni.kit.app
    _enable(rp, True)
    for _ in range(frames):
        await omni.kit.app.get_app().next_update_async()


async def step_async_with_watchdog(rep, rt_subframes):
    """rep.orchestrator.step_async() with a recovery for a hang seen in Isaac Sim 6.0 (Replicator 1.13).

    step_async() switches the timeline's auto-update OFF and then waits for the render dispatcher; sometimes it waits
    forever -> physics and the arm freeze (2026-09-30: pick("sphere") stuck at view_A; any target; about half of the
    captures stall). Recovery (verified live): turn auto-update back on -> step_async() finishes by itself.
    Returns None when it finished normally, else what the watchdog did."""
    import omni.timeline
    task = asyncio.ensure_future(rep.orchestrator.step_async(rt_subframes=rt_subframes, pause_timeline=False))
    done, _ = await asyncio.wait({task}, timeout=STEP_WATCHDOG_S)
    if done:
        task.result(); return None
    tl = omni.timeline.get_timeline_interface()
    tl.set_auto_update(True)
    if not tl.is_playing():
        tl.play()
    done, _ = await asyncio.wait({task}, timeout=STEP_GIVE_UP_S)
    if done:
        task.result(); return "step_async stalled; auto-update restored -> finished"
    task.cancel(); tl.set_auto_update(True)
    raise RuntimeError("step_async stalled even after restoring auto-update; cancelled")


async def render_step(rt_subframes=4):
    """One synchronized render. Falls back to plain app updates if Replicator's step fails."""
    import omni.kit.app, omni.replicator.core as rep
    try:
        return await step_async_with_watchdog(rep, rt_subframes)
    except Exception as exc:
        for _ in range(max(1, rt_subframes)):
            await omni.kit.app.get_app().next_update_async()
        return f"fallback to app updates ({type(exc).__name__}: {exc})"


async def _wait_for_ik_settle(max_frames=180, stable_frames=5):
    import omni.kit.app
    app = omni.kit.app.get_app()
    ctrl = getattr(builtins, "_arm310d_ik_follow_controller_registry", {}).get("instance")
    if ctrl is None:
        for _ in range(10):
            await app.next_update_async()
        return dict(settled=True, reason="IK controller is not running")
    stable = 0
    for frame in range(1, max_frames + 1):
        await app.next_update_async()
        err = ctrl.status().get("last_error")
        ok = isinstance(err, dict) and err.get("pos_error_norm_m", 9) <= 0.003 and err.get("rot_error_norm_rad", 9) <= 0.05
        stable = stable + 1 if ok else 0
        if stable >= stable_frames:
            return dict(settled=True, frames=frame)
    return dict(settled=False, frames=max_frames)


async def capture(out_dir):
    """Hide the IK target marker, wait for the arm to settle, render, save rgb_left.png + depth_axial_left.npy."""
    import omni.kit.app, omni.usd
    from pxr import Usd, UsdGeom
    from PIL import Image
    await _setup()
    reg = _registry(); stage = omni.usd.get_context().get_stage(); app = omni.kit.app.get_app()
    os.makedirs(out_dir, exist_ok=True)
    target = stage.GetPrimAtPath(IK_TARGET_PATH); img = None; prev = None
    if target.IsValid() and target.IsA(UsdGeom.Imageable):
        img = UsdGeom.Imageable(target); prev = img.GetVisibilityAttr().Get()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            img.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    try:
        settle = await _wait_for_ik_settle()
        await _rendering(reg["render_product"], 5)
        watchdog = await render_step(4)
        rgb = depth = None
        for _ in range(20):                        # right after switching a camera on, frames can be empty/black
            r = np.asarray(reg["rgb"].get_data()); d = np.asarray(reg["depth"].get_data(), dtype=np.float32)
            if r.ndim == 3 and d.ndim == 2 and r[:, :, :3].mean() >= 1.0:
                rgb, depth = r[:, :, :3].astype(np.uint8), d
                break
            await render_step(2)
        if rgb is None:
            raise RuntimeError("D455 left camera returned no image after 20 render steps")
    finally:
        _enable(reg["render_product"], False)
        if img is not None:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                img.GetVisibilityAttr().Set(prev or UsdGeom.Tokens.inherited)
    Image.fromarray(rgb).save(os.path.join(out_dir, "rgb_left.png"))
    np.save(os.path.join(out_dir, "depth_axial_left.npy"), depth)
    return dict(out_dir=out_dir, settle=settle, watchdog=watchdog, rgb_mean=round(float(rgb.mean()), 1))


async def snapshot(camera_path, png_path, size=(960, 540)):
    """One RGB picture from any camera prim. Its render product is kept (not re-created per picture) and only
    renders during the picture."""
    import omni.replicator.core as rep
    from PIL import Image
    await _setup()
    extra = _registry().setdefault("extra", {})
    if camera_path not in extra:
        rp = rep.create.render_product(camera_path, size)
        ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
        extra[camera_path] = (rp, ann)
    rp, ann = extra[camera_path]
    try:
        await _rendering(rp, 10)
        img = None
        for _ in range(20):
            await render_step(4)
            a = np.asarray(ann.get_data())
            if a.ndim == 3 and a[..., :3].mean() >= 1.0:
                img = a[..., :3].astype(np.uint8); break
        if img is None:
            raise RuntimeError(f"{camera_path} returned no image after 20 render steps")
        Image.fromarray(img).save(png_path)
    finally:
        _enable(rp, False)


def camera_intrinsics(stage, camera_path):
    """Pinhole intrinsics from the USD camera's focal length and horizontal aperture (square pixels)."""
    from pxr import UsdGeom
    cam = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
    fov = 2 * math.atan(cam.GetHorizontalApertureAttr().Get() / (2 * cam.GetFocalLengthAttr().Get()))
    fx = (WIDTH / 2.0) / math.tan(fov / 2.0)
    return dict(fx=fx, fy=fx, cx=WIDTH / 2.0, cy=HEIGHT / 2.0)
