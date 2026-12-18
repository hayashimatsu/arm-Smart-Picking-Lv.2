"""Blocks-case layout helper: relayout() = fresh layout (stop, place blocks incl. every catalog item of that class, play).
(0b-B07: series() — which ran the deleted Picker().run() — is removed; only relayout() is still used, by layout_blocks().)"""
import asyncio, builtins, datetime, json, os, traceback
import omni.usd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(omni.usd.get_context().get_stage().GetRootLayer().realPath)))
CLASSES = ["cuboid", "cylinder", "sphere"]
N_BLOCKS = 10


def _load(rel):
    p = os.path.join(ROOT, rel); g = dict(NO_AUTORUN=True, __file__=p)
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g); return g


async def relayout(cls, seed, n=N_BLOCKS):
    import omni.timeline, omni.kit.app
    tl = omni.timeline.get_timeline_interface(); app = omni.kit.app.get_app()
    tl.stop()                                   # physics reset: blocks/basket content go back to authored state
    for _ in range(10):
        await app.next_update_async()
    placed = _load("features/blocks_case/place_test_blocks.py")["place_test_blocks"](n=n, seed=seed, include_class=cls)
    tl.play()
    for _ in range(120):                        # let blocks settle
        await app.next_update_async()
    return placed
