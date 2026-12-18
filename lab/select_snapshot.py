"""lab/select_snapshot.py -- ISSUE-001d：select_grasp() 的選擇快照 k{n}_select.npz ＋ 離線 XY／XZ／YZ 三平面圖。只限模擬內。

- 寫檔在背景執行緒（SnapshotJob），不阻塞選擇本身；寫入超過 snapshot_time_cap_s 或寫入器丟例外 → 放棄（不留檔）、記 snapshot_dropped，不丟例外。
- 點雲降採樣到 <= snapshot_max_points，保留 XY／Z 極值點（包圍盒不縮）。
- 繪圖（plot_three_planes）只在離線呼叫時才 import matplotlib；Kit 內只寫 .npz。
cloud_grasp.select_grasp(..., snapshot=dict(dir=, n=None, writer=None, clock=None)) 會呼叫 start_snapshot()。
"""
import itertools, json, os, threading, time
import numpy as np

SNAPSHOT_CONFIG = dict(
    snapshot_time_cap_s=2.0,        # 估計值：G1 一筆降採樣快照 np.savez_compressed 在本機 << 0.1 s（量到見 result.md）；超過就放棄
    snapshot_max_points=4000,       # 每份點雲（target／neighbor）最多點數
)
SNAPSHOT_KEYS = ("target_cloud", "neighbor_cloud", "finger_boxes_accepted", "finger_boxes_rejected", "why", "n_tried", "not_evaluated")
NEIGHBOR_R_M = 0.25                 # 和 cloud_grasp.plan_round 的鄰件半徑一致
_COUNTER = itertools.count(1)


def downsample(pts, max_points):
    """降採樣到 <= max_points；先保留 x／y／z 各自最小最大的點（包圍盒不變），其餘等間隔抽。"""
    P = np.asarray(pts, float).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    m = int(max_points)
    if len(P) <= m:
        return P.copy()
    ext = np.unique(np.concatenate([P.argmin(0), P.argmax(0)]))[:m]
    rest = np.setdiff1d(np.arange(len(P)), ext)
    k = m - len(ext)
    pick = rest[np.linspace(0, len(rest) - 1, k).round().astype(int)] if k > 0 else rest[:0]
    return P[np.sort(np.concatenate([ext, pick]))]


def _fingers(entries, corners_fn):
    out = [corners_fn(np.asarray(e["tcp"], float), np.asarray(e["c"], float), np.asarray(e["a"], float), float(e["open_m"])) for e in entries]
    return np.concatenate(out, 0) if out else np.zeros((0, 8, 3))


def build_snapshot(res, tracks, corners_fn, max_points=None):
    """res＝plan_round 結果；corners_fn(tcp, c, a, open_m) -> (2, 8, 3) 兩指墊角點。回傳 SNAPSHOT_KEYS 的 dict。"""
    mp = int(max_points or SNAPSHOT_CONFIG["snapshot_max_points"])
    T = [t for t in tracks if t.get("pts") is not None and len(t["pts"])]
    tgt = next((t for t in T if t["id"] == res.get("choice")), None)
    if tgt is not None:
        c0 = np.mean(np.asarray(tgt["pts"], float), 0)[:2]
        nb = [t for t in T if t["id"] != tgt["id"] and np.linalg.norm(np.mean(np.asarray(t["pts"], float), 0)[:2] - c0) < NEIGHBOR_R_M]
    else:
        nb = T
    tried = res.get("tried") or []
    plan = res.get("plan") or {}
    acc = [plan] if plan.get("ok") else []
    rej = [f for r in tried for f in (r.get("rejected_fingers") or [])]
    why = dict(choice=res.get("choice"), budget_used=bool(res.get("budget_used")), reverse_fallback=bool(res.get("reverse_fallback")),
               tried=[dict(id=r.get("id"), cls=r.get("cls"), ok=bool(r.get("ok")), mode=r.get("mode"), why_counts=r.get("why_counts"),
                           not_this_round=r.get("not_this_round")) for r in tried],
               rejected=[f.get("why") for f in rej])
    return dict(
        target_cloud=downsample(tgt["pts"], mp) if tgt is not None else np.zeros((0, 3)),
        neighbor_cloud=downsample(np.vstack([np.asarray(t["pts"], float) for t in nb]), mp) if nb else np.zeros((0, 3)),
        finger_boxes_accepted=_fingers(acc, corners_fn),
        finger_boxes_rejected=_fingers(rej, corners_fn),
        why=np.array(json.dumps(why, ensure_ascii=False, default=str)),
        n_tried=np.int64(len(tried)),
        not_evaluated=np.asarray(list(res.get("not_evaluated") or []), dtype=np.int64),
    )


class SnapshotJob:
    """背景寫一份 k{n}_select.npz。wait(timeout)／done()／dropped／path／info（含 snapshot_dropped）。不丟例外。
    限制（審查 F3）：cap 只在寫入器返回後判斷；Python 執行緒無法強殺，真卡死的寫入器不會被中途放棄，
    info["snapshot_dropped"] 要等寫入器返回才變 True（期間 dropped 屬性已依時鐘回 True）。執行緒是 daemon，不擋程式結束。Kit 內未量。"""

    def __init__(self, path, make_arrays, writer=None, clock=None, cap_s=None):
        self.path = path
        self._writer = writer or np.savez_compressed
        self._clock = clock or time.monotonic
        self._cap = float(SNAPSHOT_CONFIG["snapshot_time_cap_s"] if cap_s is None else cap_s)
        self._make = make_arrays
        self._t0 = None
        self.info = dict(snapshot_dropped=False, error=None, write_s=None)
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start(); return self

    def _run(self):
        tmp = self.path[:-len(".npz")] + ".tmp.npz"
        try:
            arrays = self._make()
            self._t0 = self._clock()
            self._writer(tmp, **arrays)
            dt = self._clock() - self._t0
            self.info["write_s"] = dt
            if dt > self._cap:
                self.info.update(snapshot_dropped=True, error=f"write {dt:.3f}s > cap {self._cap}s")
            else:
                os.replace(tmp, self.path)
        except Exception as ex:                                   # noqa: BLE001 — 快照失敗不影響選擇
            self.info.update(snapshot_dropped=True, error=f"{type(ex).__name__}: {ex}"[:200])
        if self.info["snapshot_dropped"] and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    def done(self):
        return not self._t.is_alive()

    def wait(self, timeout=None):
        self._t.join(timeout); return self.done()

    @property
    def dropped(self):
        if self.info["snapshot_dropped"]:
            return True
        return (not self.done()) and self._t0 is not None and self._clock() - self._t0 > self._cap


def start_snapshot(res, tracks, corners_fn, dir, n=None, writer=None, clock=None, cap_s=None, max_points=None):
    """啟動背景快照，立刻回傳 SnapshotJob。n=None → 模組內遞增計數。"""
    n = next(_COUNTER) if n is None else int(n)
    path = os.path.join(dir, f"k{n}_select.npz")
    tracks = list(tracks)
    return SnapshotJob(path, lambda: build_snapshot(res, tracks, corners_fn, max_points), writer=writer, clock=clock, cap_s=cap_s).start()


PLANES = (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2))


def plot_three_planes(npz_path, out_dir):
    """讀 k{n}_select.npz，畫 XY／XZ／YZ 三張 PNG（mm）：灰＝鄰件點、藍＝目標點、綠框＝選中的指墊、紅框＝被 L2/L3 拒絕的指墊。回傳路徑。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    z = np.load(npz_path)
    why = json.loads(str(z["why"]))
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out = []

    def hull(P):
        P = P[np.lexsort((P[:, 1], P[:, 0]))]
        cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo, up = [], []
        for p in P:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
                lo.pop()
            lo.append(p)
        for p in P[::-1]:
            while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
                up.pop()
            up.append(p)
        return np.array(lo[:-1] + up[:-1])

    for name, i, j in PLANES:
        fig, ax = plt.subplots(figsize=(6, 6))
        for key, col, lab in (("neighbor_cloud", "0.6", "neighbor"), ("target_cloud", "tab:blue", "target")):
            P = z[key] * 1000
            if len(P):
                ax.scatter(P[:, i], P[:, j], s=1, c=col, label=f"{lab} ({len(P)} pts)")
        for key, col, lab in (("finger_boxes_rejected", "tab:red", "finger rejected"), ("finger_boxes_accepted", "tab:green", "finger accepted")):
            B = z[key] * 1000
            for k, b in enumerate(B):
                ax.add_patch(Polygon(hull(b[:, [i, j]]), closed=True, fill=False, ec=col, lw=1.5, label=f"{lab} ({len(B) // 2})" if k == 0 else None))
        ax.set_xlabel("xyz"[i] + " [mm]"); ax.set_ylabel("xyz"[j] + " [mm]"); ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{stem} {name.upper()} | choice={why.get('choice')} n_tried={int(z['n_tried'])} not_eval={len(z['not_evaluated'])}", fontsize=9)
        ax.legend(fontsize=7, loc="best"); ax.grid(alpha=0.3)
        p = os.path.join(out_dir, f"{stem}_{name}.png")
        fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig); out.append(p)
    return out
