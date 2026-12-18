#!/usr/bin/env python3
"""tools/truth_probe.py -- 記分用真值觀察器（0b-B04；Lin 決定第 22 條 (2)：放在 tools/、只寫紀錄、不回傳給手臂決策）。

GOAL §4.1 第 2 點：模擬真值僅供 tools/scoreboard.py 事後評分使用。
這個檔把原本散在 features/sort/sort_parts.py、features/motion/fast_pick.py 的「只給記分板用」零件真值讀取
（零件位姿與姿態、箱子盒、where_is、truth_watch 每 3 幀取樣）原樣搬成一個「只寫不讀」的觀察器：

  * 對外只有鉤子（on_run_start / on_sample / on_run_end / on_poses / on_final），全部回傳 None，
    讀到的真值只寫進「呼叫端傳入的紀錄 dict」（和 truth_watch.json 檔），不回傳給呼叫端。
  * 讀真值的函式（part_names、part_pose、box_of、where_is、boxes、truth、truth_q）都是 `_` 開頭的內部函式，
    只給本檔的鉤子和離線測試用；手臂程式沒有任何公開函式能拿到真值（原則 7）。
  * omni / pxr / isaacsim 只在 Kit 轉接（_KitBackend）的函式內 import；離線測試換上假的後端。

來源（逐函式搬，邏輯不改）：
    part_names / part_pose / _box / where_is / _boxes   features/sort/sort_parts.py:244-283
    truth / truth_q（零件在 /World/Parts 下）            features/sort/sort_parts.py:436-448
    truth（/World/TestBlocks 版，舊單件測試用）          features/motion/fast_pick.py:557-570
    watch 取樣（每 3 幀、模擬秒＝幀數 ÷ 60）             features/motion/fast_pick.py:581-582（寫檔 :952）
    四元數第三欄                                         features/grasp/live_pick.py QuatWatch（2312-2323）
輸出格式（tools/scoreboard.py:156 的 Truth 讀它）：truth_watch.json ＝ [[t, {名: xyz}, {名: quat wxyz}], ...]。

不在這張：接觸事件（撞牆）訂閱留給 B21。
B04b（本檔下半）：目標箱碰觸紀錄 bin_contacts.json（BinContactRecorder；共用 WATCH_EVERY_FRAMES／sim_time_s 時間軸）。
  sort_parts.py 只在整場開始、結束各呼叫一次（scope="sort"）；每一段 live 的 truth_watch.json 旁邊寫一份 bin_contacts.json。
接線（features/、lab/ 改呼叫它）：truth_watch 那部分是 B18～B21，B04b 只接 sort_parts.py 的開始／結束兩行。
"""
import builtins as _builtins
import json
import math as _math
import os
import time as _time

# ---------------------------------------------------------------- 常數（和 sort_parts.py:25-28 同值）
CLASSES = ("flange_round", "bracket_mid", "bracket_end")
BINS = {"flange_round": "/World/Bins/red", "bracket_mid": "/World/Bins/blue", "bracket_end": "/World/Bins/yellow"}
PARTS = "/World/Parts"
SOURCE_BASKET = "/World/container_h20"

# ---------------------------------------------------------------- 取樣時間軸（B04b 的碰觸紀錄共用這兩個）
SIM_FPS = 60.0                  # 模擬幀 / 模擬秒（fast_pick.py：round(self.f / 60.0, 3)）
WATCH_EVERY_FRAMES = 3          # fast_pick.py:581：每 3 幀取樣一次
WATCH_FILE = "truth_watch.json"


def sim_time_s(frame):
    """模擬幀數 → 模擬秒（和 fast_pick.py 的 round(self.f / 60.0, 3) 同）。"""
    return round(frame / SIM_FPS, 3)


def sample_due(frame):
    """這一幀要不要取樣（fast_pick.py:581：self.f % 3 == 0）。只回傳 True/False，不含任何真值。"""
    return frame % WATCH_EVERY_FRAMES == 0


# ---------------------------------------------------------------- Kit 轉接（omni / pxr 只在函式內 import）
class _KitBackend:
    """B04b 目標箱碰觸紀錄使用的最小 Kit 後端。"""

    def part_names(self):
        import omni.usd
        st = omni.usd.get_context().get_stage(); root = st.GetPrimAtPath(PARTS)
        return [p.GetName() for p in root.GetChildren() if p.IsActive()] if root.IsValid() else []

    def physx_pose(self, path):
        from omni.physx import get_physx_interface
        t = get_physx_interface().get_rigidbody_transformation(path)
        return t["position"], t["rotation"]

    def bbox(self, path):
        import omni.usd
        from pxr import UsdGeom, Usd
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            omni.usd.get_context().get_stage().GetPrimAtPath(path)).ComputeAlignedRange()
        return r.GetMin(), r.GetMax()


class TruthProbe:
    """供 _BinContactRecorder 讀取零件名、位姿與箱盒的內部輔助（2026-12-14 移除未接線的 live-watch/poses/final 死碼）。"""

    def __init__(self, backend=None, names=None):
        self._b = backend if backend is not None else _KitBackend()
        self._names = names

    def _part_names(self):
        return self._b.part_names()

    def _part_pose(self, name):
        pos, rot = self._b.physx_pose(f"{PARTS}/{name}")
        x, y, z = [float(v) for v in pos]; qx, qy, qz, qw = [float(v) for v in rot]
        return [x, y, z, qw, qx, qy, qz]

    def _box_of(self, path):
        lo, hi = self._b.bbox(path)
        return [float(v) for v in lo], [float(v) for v in hi]

    def _boxes(self):
        b = {BINS[c].rsplit("/", 1)[-1]: self._box_of(BINS[c]) for c in CLASSES}
        b["source"] = self._box_of(SOURCE_BASKET)
        return b


# ---------------------------------------------------------------- B04b：目標箱碰觸紀錄 bin_contacts.json（只給記分板用，原則 7）
# 格式（tools/scoreboard.py class Contacts／load_contacts；Lin 決定第 20、21 條）：
#   {"version": 1, "frames": [[t, {"<零件名>": ["floor", "wall", "part:<別件名>", "other:<prim 路徑>"]}], ...]}
#   t ＝ 同一段 live 的 truth_watch.json 那條模擬秒軸（每 3 幀一筆）；只列「零件原點在某個目標箱範圍內」且真的碰到東西的零件。
# 資料來源：PhysX 接觸回報（omni.physx subscribe_contact_report_events，和 features/sort/wall_contact_counter.py 同一種 API）。
#   「碰到」＝回報裡有一個接觸點 separation <= 0 或衝量 > 0（引擎自己說有壓著／有推；不另訂 mm 容差）。
#   一對接觸從 FOUND／PERSIST 回報「碰到」起算，到 LOST 或之後一次回報「沒碰到」為止；沈睡中的零件沒有新回報，維持原狀態。
# 對時：sort 每一段 live 的畫面計數（picker.f）各自從 0 起算，所以每一段用自己的 picker 的 f 當時間標籤：
#   picker.f 變動後的第一個物理步（步前回呼）上，接觸狀態就是 truth_watch 取樣那一刻的狀態。picker 取自牆壁計數器目前綁的那一個
#   （builtins 槽 _wall_contact_counter_active 的 .picker；只讀 .f／.watch 兩個計數欄位，不讀任何零件真值）。
#   整場結束時，把每一組 (picker 的取樣秒清單) 對到 outputs/lab/live/ 裡 truth_watch.json 秒清單一樣的那一段資料夾，寫在它旁邊。
_BIN_CONTACTS_FILE = "bin_contacts.json"
_BIN_CONTACTS_DIAG = "bin_contacts_diag.json"
_BIN_REPORT_ELEMS = ("floor", "wall_xn", "wall_xp", "wall_yn", "wall_yp")   # 目標箱每個色底下要套接觸回報的碰撞體
_BIN_Z_MARGIN = 0.05                                                         # 零件原點低於箱盒底面這麼多以內仍算在箱子正上方（z 不設上限）
_WALL_COUNTER_SLOT = "_wall_contact_counter_active"                          # features/sort/wall_contact_counter.py 的 _ACTIVE
_RECORDER_SLOT = "_bin_contact_recorder_active"
_THRESHOLD = "physxContactReport:threshold"
_LIVE_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__") or "."))), "outputs", "lab", "live")


def _under(path, root):
    return path == root or path.startswith(root + "/")


def _part_name(path):
    """/World/Parts/<名>[/...] → <名>；不是零件 → None。"""
    if _under(path, PARTS) and path != PARTS:
        return path[len(PARTS) + 1:].split("/")[0]
    return None


def _bin_elem(path):
    """/World/Bins/<色>/<碰撞體>[/...] → (色, 碰撞體)；不是目標箱 → None。"""
    pre = "/World/Bins/"
    if path.startswith(pre):
        rest = path[len(pre):].split("/")
        if len(rest) >= 2:
            return rest[0], rest[1]
    return None


class _Group:
    """一個 picker（= 一段 live）的取樣紀錄。"""

    def __init__(self, pk):
        self.pk = pk
        self.last_f = None
        self.rows = []                       # [[t, {零件: [token...]}], ...]
        self.used = False


class _BinContactRecorder:
    """只寫不讀的目標箱碰觸紀錄器。cb 是接觸後端（_KitContactBackend；離線測試傳假的）：
        start(paths, on_contacts, on_step)  套接觸回報、訂閱（失敗就丟例外）
        stop()                              取消訂閱、把 session layer 還原
        active_picker()                     目前這一段 live 的 picker（沒有就 None）
        diag()                              後端的診斷 dict"""

    def __init__(self, probe, cb, live_root=None):
        self._p, self._cb = probe, cb
        self.live_root = live_root or _LIVE_ROOT
        self.pairs = {}                      # 排序後的 ((actor, collider), (actor, collider)) → frozenset{(零件名, token)}
        self.groups = []
        self._cur = None
        self._bins = {}
        self._armed = set()
        self._t_wall = None
        self.started = False
        self.error = None
        self.d = dict(raw_callbacks=0, raw_headers=0, lost=0, polls_with_sample=0, errors=[])

    # ------------------------------------------------ 純邏輯（離線測試直接餵）
    def _err(self, where, e):
        if len(self.d["errors"]) < 20:
            self.d["errors"].append(f"{where}: {e!r}"[:200])

    def _side_token(self, actor, collider):
        for p in (collider, actor):
            n = _part_name(p)
            if n is not None:
                return ("part", n)
        for p in (collider, actor):
            b = _bin_elem(p)
            if b is not None:
                # 只收「本記錄器有對它套接觸回報」的目標箱碰撞體：零件自己也套了回報，沒套的箱底碰撞體其實也會被零件那邊帶出回報，
                # 不設這道閘，「箱底」會變成不管有沒有套都記得到（拔碼破壞測試就量不出差別）
                return ("bin", b[0], b[1], p) if p in self._armed else ("skip", p)
        return ("other", collider or actor)

    def on_contacts(self, rows):
        """rows：一個物理步的回報 dict(type, actor0, actor1, collider0, collider1, points=[(separation, |impulse|), ...])。"""
        self.d["raw_callbacks"] += 1; self.d["raw_headers"] += len(rows)
        for r in rows:
            sides = ((r["actor0"], r["collider0"]), (r["actor1"], r["collider1"]))
            key = tuple(sorted(sides))
            if "LOST" in str(r.get("type", "")):
                self.d["lost"] += 1; self.pairs.pop(key, None); continue
            pts = r.get("points") or []
            if not any(s <= 0.0 or i > 0.0 for s, i in pts):         # 只在引擎旁邊（還沒壓到、沒有衝量）：不算碰到
                self.pairs.pop(key, None); continue
            tok = [self._side_token(*s) for s in sides]
            edges = frozenset((tok[i][1], tok[1 - i]) for i in (0, 1) if tok[i][0] == "part" and tok[1 - i][0] != "skip")
            if edges:
                self.pairs[key] = edges
            else:
                self.pairs.pop(key, None)

    def _bin_of(self, xyz):
        for color, (lo, hi) in self._bins.items():
            if lo[0] <= xyz[0] <= hi[0] and lo[1] <= xyz[1] <= hi[1] and xyz[2] >= lo[2] - _BIN_Z_MARGIN:
                return color
        return None

    def _snapshot(self, pos):
        touch = {}
        for edges in self.pairs.values():
            for part, tok in edges:
                touch.setdefault(part, set()).add(tok)
        out = {}
        for n, xyz in pos.items():
            color = self._bin_of(xyz)
            toks = touch.get(n)
            if color is None or not toks:
                continue
            lst = set()
            for t in toks:
                if t[0] == "part":
                    lst.add("part:" + t[1])
                elif t[0] == "bin" and t[1] == color and t[2] == "floor":
                    lst.add("floor")
                elif t[0] == "bin" and t[1] == color and t[2].startswith("wall"):
                    lst.add("wall")
                elif t[0] == "bin":
                    lst.add("other:" + t[3])
                else:
                    lst.add("other:" + str(t[1]))
            out[n] = sorted(lst)
        return out

    def _positions(self):
        return {n: self._p._part_pose(n)[:3] for n in self._names}

    def _poll_group(self, g):
        pk = g.pk
        if not bool(getattr(pk, "watch", False)):
            return
        f = int(getattr(pk, "f", 0))
        if g.last_f is None or f < g.last_f:
            g.last_f = f; return
        if f == g.last_f:
            return
        g.last_f = f
        if not sample_due(f):                # truth_watch 只在 picker 真的落在 f % 3 == 0 的那一幀取樣（一個畫面走 spf 幀時不補中間值）
            return
        self.d["polls_with_sample"] += 1
        g.rows.append([sim_time_s(f), self._snapshot(self._positions())])

    def _group_of(self, pk):
        for g in self.groups:
            if g.pk is pk:
                return g
        g = _Group(pk); self.groups.append(g)
        return g

    def on_step(self, dt=None):
        """物理步前回呼：目前這一段 live 的 f 動了，就取一筆（這一刻的接觸狀態＝上一個畫面結束時的狀態）。"""
        try:
            pk = self._cb.active_picker()
            if pk is None:
                return
            g = self._group_of(pk)
            if self._cur is not None and self._cur is not g:
                self._poll_group(self._cur)
            self._cur = g
            self._poll_group(g)
        except Exception as e:
            self._err("on_step", e)

    # ------------------------------------------------ 開始／結束
    def watch_paths(self):
        paths = [f"{BINS[c]}/{e}" for c in CLASSES for e in _BIN_REPORT_ELEMS]
        return paths + [f"{PARTS}/{n}" for n in self._names]

    def start(self):
        self._t_wall = _time.time()
        self._names = list(self._p._part_names())
        self._bins = {BINS[c].rsplit("/", 1)[-1]: self._p._box_of(BINS[c]) for c in CLASSES}
        paths = self.watch_paths(); self._armed = set(paths)
        self._cb.start(paths, self.on_contacts, self.on_step)
        self.started = True

    def _dirs(self):
        out = []
        try:
            for name in sorted(os.listdir(self.live_root)):
                tw = os.path.join(self.live_root, name, WATCH_FILE)
                if os.path.isfile(tw) and os.path.getmtime(tw) >= (self._t_wall or 0) - 2.0:
                    out.append((name, tw))
        except OSError as e:
            self._err("listdir", e)
        return out

    def finish(self, diag_dir=None):
        """最後取一筆、停掉後端、把每一組配到 truth_watch 的資料夾寫出 bin_contacts.json。回傳小摘要 dict（給呼叫端的紀錄用；不含真值）。"""
        summ = dict(ok=False, error=self.error, files=[], unmatched_dirs=[], unmatched_groups=0)
        try:
            for g in list(self.groups):
                try:
                    self._poll_group(g)
                except Exception as e:
                    self._err("final poll", e)
        finally:
            try:
                self._cb.stop()
            except Exception as e:
                self._err("stop", e)
        try:
            for name, tw in self._dirs():
                with open(tw, encoding="utf-8") as f:
                    ts = [row[0] for row in json.load(f)]
                g = next((x for x in self.groups if not x.used and [r[0] for r in x.rows] == ts), None)
                how = "exact"
                if g is None and ts:
                    best, bo = None, 0.0
                    for x in self.groups:
                        if x.used:
                            continue
                        ov = len(set(ts) & {r[0] for r in x.rows}) / len(ts)
                        if ov > bo:
                            best, bo = x, ov
                    if best is not None and bo >= 0.9:
                        g, how = best, f"overlap {bo:.3f}"
                if g is None:
                    summ["unmatched_dirs"].append(name); continue
                g.used = True
                want = set(ts); frames = [[t, c] for t, c in g.rows if t in want]
                path = os.path.join(self.live_root, name, _BIN_CONTACTS_FILE)
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(dict(version=1, frames=frames), f)
                os.replace(path + ".tmp", path)
                summ["files"].append(dict(dir=name, path=path, rows=len(frames), match=how))
            summ["unmatched_groups"] = sum(1 for g in self.groups if g.rows and not g.used)
            summ["ok"] = self.started and not self.d["errors"]
        except Exception as e:
            self._err("write", e); summ["error"] = repr(e)[:200]
        tok = {"floor": 0, "wall": 0, "part": 0, "other": 0}
        for fi in summ["files"]:
            try:
                for _, c in json.load(open(fi["path"], encoding="utf-8"))["frames"]:
                    for lst in c.values():
                        for t in lst:
                            tok[t.split(":")[0] if ":" in t else t] += 1
            except Exception as e:
                self._err("count", e)
        summ["token_counts"] = tok; summ["errors"] = list(self.d["errors"])
        if diag_dir:
            try:
                with open(os.path.join(diag_dir, _BIN_CONTACTS_DIAG), "w", encoding="utf-8") as f:
                    json.dump(dict(summary=summ, counters={k: v for k, v in self.d.items() if k != "errors"},
                                   backend=self._cb.diag(), groups=[dict(rows=len(g.rows), first_t=g.rows[0][0] if g.rows else None,
                                                                         last_t=g.rows[-1][0] if g.rows else None, matched=g.used) for g in self.groups]),
                              f, indent=1, default=str)
            except Exception as e:
                self._err("diag", e)
        for g in self.groups:
            g.pk = None                                     # 不留 picker 的參照
        return summ


class _KitContactBackend:
    """真的 Isaac Sim 接觸後端：在 session layer 對要看的 prim 套 PhysxContactReportAPI（threshold 0），訂閱接觸回報與物理步；
    結束時取消訂閱、把 session layer 還原成原樣（做法同 wall_contact_counter.py）。"""

    def __init__(self):
        self._subs = []; self._patched = []; self._paths = {}; self._tools = None
        self._d = dict(apis_applied=0, apis_already=0, errors=[])

    def diag(self):
        return dict(self._d)

    def _err(self, where, e):
        if len(self._d["errors"]) < 20:
            self._d["errors"].append(f"{where}: {e!r}"[:200])

    def active_picker(self):
        return getattr(getattr(_builtins, _WALL_COUNTER_SLOT, None), "picker", None)

    def _apply(self, path):
        import omni.usd
        from pxr import PhysxSchema, Sdf, Usd
        st = omni.usd.get_context().get_stage(); sl = st.GetSessionLayer(); prim = st.GetPrimAtPath(path)
        if not prim.IsValid():
            self._err("missing prim", path); return
        had_api = bool(prim.HasAPI(PhysxSchema.PhysxContactReportAPI))
        chain = []; q = Sdf.Path(path)
        while q != Sdf.Path.absoluteRootPath:
            chain.append(q); q = q.GetParentPath()
        spec = sl.GetPrimAtPath(path); had_thr = bool(spec and _THRESHOLD in spec.properties)
        rec = dict(path=path, existed=[str(c) for c in chain if sl.GetPrimAtPath(c)], chain=[str(c) for c in chain], had_api=had_api,
                   api_before=spec.GetInfo("apiSchemas") if spec and spec.HasInfo("apiSchemas") else None,
                   had_thr=had_thr, thr_before=spec.properties[_THRESHOLD].default if had_thr else None)
        self._patched.append(rec)                                             # 先記再改：stop() 一定能還原
        with Usd.EditContext(st, sl):
            api = PhysxSchema.PhysxContactReportAPI(prim) if had_api else PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)
        self._d["apis_already" if had_api else "apis_applied"] += 1

    def _restore(self):
        import omni.usd
        from pxr import Sdf
        sl = omni.usd.get_context().get_stage().GetSessionLayer()
        for rec in reversed(self._patched):
            try:
                spec = sl.GetPrimAtPath(rec["path"])
                if spec:
                    if not rec.get("had_api"):
                        if rec["api_before"] is None:
                            spec.ClearInfo("apiSchemas")
                        else:
                            spec.SetInfo("apiSchemas", rec["api_before"])
                    if _THRESHOLD in spec.properties:
                        if rec["had_thr"]:
                            spec.properties[_THRESHOLD].default = rec["thr_before"]
                        else:
                            spec.RemoveProperty(spec.properties[_THRESHOLD])
                for c in rec["chain"]:
                    if c not in rec["existed"]:
                        s = sl.GetPrimAtPath(c)
                        if s and s.IsInert():
                            ed = Sdf.BatchNamespaceEdit(); ed.Add(c, Sdf.Path.emptyPath); sl.Apply(ed)
            except Exception as e:
                self._err("restore " + rec["path"], e)
        self._patched = []

    def _path(self, i):
        p = self._paths.get(i)
        if p is None:
            p = self._paths[i] = str(self._tools.intToSdfPath(i))
        return p

    def start(self, paths, on_contacts, on_step):
        from omni.physx import get_physx_simulation_interface, get_physx_interface
        from pxr import PhysicsSchemaTools
        self._tools = PhysicsSchemaTools

        def _cb(headers, data):
            try:
                rows = []
                for h in headers:
                    pts = [(float(d.separation), _math.sqrt(sum(float(v) * float(v) for v in d.impulse)))
                           for d in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]]
                    rows.append(dict(type=str(h.type), actor0=self._path(h.actor0), actor1=self._path(h.actor1),
                                     collider0=self._path(h.collider0), collider1=self._path(h.collider1), points=pts))
                on_contacts(rows)
            except Exception as e:
                self._err("contact callback", e)
        try:
            for p in paths:
                self._apply(p)
            self._subs.append(get_physx_simulation_interface().subscribe_contact_report_events(_cb))
            self._subs.append(get_physx_interface().subscribe_physics_step_events(on_step))
        except Exception:
            self.stop(); raise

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


# ---------------------------------------------------------------- 模組層級鉤子（features/ 用這組；R4：只准獨立一行語句呼叫）
# 全部回傳 None；內部用模組內唯一的觀察器實例（第一次呼叫才建立，預設 Kit 後端）。
# 公開名稱只有：常數、sim_time_s、sample_due、TruthProbe（測試注入假後端用）、下面 5 個鉤子。
_PROBE = None
_BIN = None


def _probe():
    global _PROBE
    if _PROBE is None:
        _PROBE = TruthProbe()
    return _PROBE


def _bin_start(record):
    """整場開始：記錄器建起來、套接觸回報、訂閱。失敗只記進 record["bin_contacts"]（沒有碰觸紀錄；不丟例外、不影響手臂）。"""
    leftover = getattr(_builtins, _RECORDER_SLOT, None)
    if leftover is not None:                                   # 上一場沒收尾（例外中斷）：先停掉，還原 session layer
        try:
            leftover._cb.stop()
        except Exception:
            pass
        delattr(_builtins, _RECORDER_SLOT)
    rec = _BinContactRecorder(TruthProbe(), _KitContactBackend())
    try:
        rec.start()
        setattr(_builtins, _RECORDER_SLOT, rec)
    except Exception as e:
        rec.error = repr(e)[:300]
        try:
            rec._cb.stop()
        except Exception:
            pass
        rec.started = False
    try:
        record["bin_contacts"] = dict(started=rec.started, error=rec.error)
    except Exception:
        pass
    globals()["_BIN"] = rec


def _bin_end(record, run_dir):
    rec = globals().get("_BIN")
    if rec is None:
        return
    try:
        summ = rec.finish(run_dir) if rec.started else dict(ok=False, error=rec.error or "not started", files=[])
        if getattr(_builtins, _RECORDER_SLOT, None) is rec:
            delattr(_builtins, _RECORDER_SLOT)
        record["bin_contacts"] = dict(ok=summ.get("ok"), error=summ.get("error"), files=len(summ.get("files") or []),
                                      unmatched_dirs=summ.get("unmatched_dirs"), unmatched_groups=summ.get("unmatched_groups"),
                                      token_counts=summ.get("token_counts"), errors=(summ.get("errors") or [])[:5])
    except Exception as e:
        try:
            record["bin_contacts"] = dict(ok=False, error=repr(e)[:300])
        except Exception:
            pass
    globals()["_BIN"] = None


def on_run_start(record, scope="sort"):
    """B04b（sort_parts.py 整場開始）：開始記目標箱碰觸。永遠回傳 None、不丟例外。"""
    if scope == "sort":
        _bin_start(record)


def on_sample(frame):
    """已停用（保留空函式相容 sort_parts._load_truth_probe）。"""
    return None


def on_run_end(record, run_dir, scope="sort"):
    """B04b（sort_parts.py 整場結束）：停止記錄並寫入 bin_contacts.json。永遠回傳 None、不丟例外。"""
    if scope == "sort":
        _bin_end(record, run_dir)


def on_poses(row, names):
    """已停用（保留空函式相容 sort_parts._load_truth_probe）。"""
    return None


def on_final(doc, names):
    """已停用（保留空函式相容 sort_parts._load_truth_probe）。"""
    return None
