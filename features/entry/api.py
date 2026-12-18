"""features/entry/api.py -- the shared helpers behind demo_start.py (_schedule, _say, _reg, _load) plus layout, refresh, status.
(0b-B07: the old detect / pick / detect_pick entries, which decided retries from the stage truth, are deleted.)

Loaded by demo_start.py from disk on every Ctrl+Enter, so the newest version always runs even if the Script
Editor still shows an old copy of demo_start.py (the Script Editor does not reload files changed on disk).
See demo_start.py / README for usage.
"""
API_VERSION = "2026-10-01b"
import asyncio, builtins, datetime, math, os, traceback

def _stage_root():
    """Project root = parent of the folder holding the open scene (scenes/*.usd). No path is hard-coded."""
    import omni.usd
    layer = omni.usd.get_context().get_stage().GetRootLayer()
    return os.path.dirname(os.path.dirname(os.path.abspath(layer.realPath)))


ROOT = _stage_root()      # the scene of this folder must be open (see README)
_REG = "_nhc_d455_yolo2_demo"


def _reg():
    if not hasattr(builtins, _REG):
        setattr(builtins, _REG, dict(start_task=None, task=None, action=None, state="idle", result=None, error=None,
                                     detection=None, started=None))
    return getattr(builtins, _REG)


def _load(rel):
    p = os.path.join(ROOT, rel); g = dict(NO_AUTORUN=True, __file__=p)
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g)       # always the latest code on disk
    return g


# ------------------------------------------------------------------ start (runs once when this file is executed)
async def _start():
    oc = _load("features/camera/one_click.py")
    pk = _load("features/grasp/pick.py")
    await pk["ensure_sim"]()
    ns = oc["_load_arm_stack"]()                 # checks the open stage is this folder's scene; loads IK + D455 capture
    ns["ik_follow_start"]()
    import omni.kit.app
    for _ in range(600):
        await omni.kit.app.get_app().next_update_async()
        if ns["ik_follow_status"]().get("running"):
            break
    else:
        raise RuntimeError(f"IK did not start: {ns['ik_follow_status']()}")
    await oc["_ensure_server"]()                 # YOLO server (own Python env), so the first detect() is fast
    return "ready"


def _ik_target_visible(on):
    """Show / hide the /World/IKTarget marker while an action runs (session layer only, never saved).
    Hiding also deselects it: a selected prim keeps its move gizmo / outline in the viewport even when invisible,
    so the marker would still seem to follow the arm. The previous selection comes back with the marker."""
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
        ctx = omni.usd.get_context(); st = ctx.get_stage(); prim = st.GetPrimAtPath("/World/IKTarget")
        if not prim.IsValid():
            return
        with Usd.EditContext(st, st.GetSessionLayer()):
            UsdGeom.Imageable(prim).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if on else UsdGeom.Tokens.invisible)
        sel = ctx.get_selection(); r = _reg()
        if not on:
            paths = list(sel.get_selected_prim_paths())
            if any(p == "/World/IKTarget" or p.startswith("/World/IKTarget/") for p in paths):
                r["ik_selected"] = paths
                sel.set_selected_prim_paths([p for p in paths if not p.startswith("/World/IKTarget")], True)
        elif r.get("ik_selected"):
            sel.set_selected_prim_paths(r.pop("ik_selected"), True)
    except Exception:
        pass


def _schedule(action, coro_fn):
    r = _reg()
    if r["task"] is not None and not r["task"].done():
        return dict(state="busy", running=r["action"], hint="wait, or check status()")

    async def body():
        _ik_target_visible(False)
        try:
            if r["start_task"] is not None and not r["start_task"].done():
                await r["start_task"]
            if r["start_task"] is not None and r["start_task"].exception():
                raise RuntimeError(f"demo_start failed: {r['start_task'].exception()}")
            res = await coro_fn()
            r.update(state="done", result=res, error=None)
            print(f"[{action}] done:", res)
        except Exception as exc:
            r.update(state="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            print(f"[{action}] ERROR:", r["error"])
        except asyncio.CancelledError:
            r.update(state="cancelled", error="cancelled"); raise
        finally:
            _ik_target_visible(True)
    r.update(action=action, state="running", result=None, error=None, traceback=None,
             started=datetime.datetime.now().isoformat(timespec="seconds"))
    r["task"] = asyncio.ensure_future(body())
    return dict(state="scheduled", action=action, hint="poll status()")


def _say(ret):
    """The Script Editor does not show return values: print every answer (scheduled / busy / refused) as well."""
    if isinstance(ret, dict) and ret.get("state") == "refused":
        print(f"[refused] {ret['why']}")
    elif isinstance(ret, dict) and ret.get("state") == "busy":
        print(f"[busy] {ret['running']} is still running -> wait, or check status()")
    elif isinstance(ret, dict) and ret.get("state") == "scheduled":
        print(f"[{ret['action']}] started -> progress: status()")
    return ret


def _stale(reason):
    """The table changed: marks the kept detection (if any) as out of date. Keeps the newest reason."""
    d = _reg()["detection"]
    if d is not None:
        d.update(stale=True, stale_reason=reason)


# ------------------------------------------------------------------ public API
def layout(target=None, n=10, seed=None):
    """(testing) Stop -> n new random test blocks (<=60 mm, with physics) -> play. Basket emptied.
    target (optional): make sure EVERY size of that type is on the table (e.g. "sphere" -> spheres 40/50/60 mm, the
    rest random), so a following detect_pick(target) has something to pick. layout() alone: any n random blocks,
    which may contain few or none of the type you want to pick."""
    async def run():
        placed = await _load("features/blocks_case/series_test.py")["relayout"](target, seed, n)
        _stale("layout() replaced the blocks")
        from collections import Counter
        count = Counter(p["cls"] for p in placed)
        return dict(placed=len(placed), per_type=dict(count), blocks=[p["name"] for p in placed])
    return _say(_schedule(f"layout({target!r})", run))


def refresh():
    """Reopen this folder's scene (never saved) and start again like demo_start.py.
    Clears what builds up over a long session and slows the simulation down: camera render products left by
    earlier code, Replicator state, physics/IK callbacks. Test blocks are removed -> layout() again if needed."""
    async def run():
        import omni.usd, omni.timeline, omni.kit.app
        ctx = omni.usd.get_context(); path = ctx.get_stage().GetRootLayer().realPath
        ik = {"__file__": os.path.join(ROOT, "features", "motion", "ik_controller.py")}
        exec(compile(open(ik["__file__"], encoding="utf-8").read(), ik["__file__"], "exec"), ik)
        ik["ik_follow_stop"]()
        omni.timeline.get_timeline_interface().stop()
        for name in ("_nhc_d455_capture_left", "_nhc12_d455_capture_registry"):   # cached render products
            if hasattr(builtins, name):
                delattr(builtins, name)
        for _ in range(10):
            await omni.kit.app.get_app().next_update_async()
        ok, err = await ctx.open_stage_async(path)
        if not ok:
            raise RuntimeError(f"could not reopen {path}: {err}")
        for _ in range(60):
            await omni.kit.app.get_app().next_update_async()
        _stale("refresh() reopened the scene")
        await _start()
        return dict(reopened=path, note="test blocks removed; call layout() for a test scene")
    return _say(_schedule("refresh()", run))


def status():
    """What is running now (with the current step) and the last result."""
    import json
    r = _reg()
    out = {k: r.get(k) for k in ("action", "state", "started", "error", "result")}
    if r["start_task"] is not None:
        out["start"] = "running" if not r["start_task"].done() else (f"ERROR {r['start_task'].exception()}" if r["start_task"].exception() else "ready")
    if r["state"] == "running":
        for f in ("pick", "oneclick"):
            try:
                out[f"{f}_step"] = json.load(open(os.path.join(ROOT, "outputs", f, "latest_status.json"))).get("step")
            except Exception:
                pass
    out["手動拖曳"] = "開" if getattr(builtins, "_arm310d_ik_drag_mode", False) else "關"      # 0b-B15b: drag_on() / drag_off() switch
    d = r["detection"]
    out["last_detection"] = None if d is None else dict(run_id=d["run_id"], stale=d["stale"], objects=[(o["id"], o["class_name"]) for o in d["objects"]])
    import pprint; pprint.pprint(out, width=120, sort_dicts=False)      # the Script Editor shows prints only
    return out


# ------------------------------------------------------------------ executed on Ctrl+Enter
def _boot():
    r = _reg()
    if r["task"] is not None and not r["task"].done():
        print("demo_start: an action is still running:", r["action"], "-> not restarting"); return
    if r["start_task"] is None or r["start_task"].done():
        r["start_task"] = asyncio.ensure_future(_start())
        r["start_task"].add_done_callback(lambda t: print(
            "demo_start: READY. Nothing runs by itself -- call layout() or refresh()."
            if not t.cancelled() and t.exception() is None else f"demo_start: FAILED: {t.exception()}"))
    print(f"demo_start (api {API_VERSION}): starting arm IK, camera and YOLO server (about 10 s). "
          "It does not run anything by itself.")


if not globals().get("NO_AUTORUN"):
    _boot()
