"""lab/pile_layout.py -- 成堆擺放 layout_pile(seed, n)（S1，測試中；執行官 afa75dea，2026-11-13）。

照 YOLO 訓練的倒料（yolo/pipeline/sdg/pile/pile_drop.py，凍結只讀）在 lab_cell_g1 的來源籃做一堆：
  * 3 類輪流發牌（每輪打散）、黑／鍍鋅各 0.5 機率、姿態 SO(3) 均勻；
  * 每波最多 25 件；起始位置在籃內側上方抽樣，兩兩外接球間隔 >= 5 mm、離牆 0.02 m；
    球底高度 = max(籃牆頂 + 0.06 - 0.10, 現有堆頂 + 0.04)，高度帶 0.12 m，每 500 次沒放進去就加高 0.04 m（pile_drop.place_wave）；
  * 一波靜止（每件 < 1 mm/s、< 0.01 rad/s 持續 0.5 s，gen_config physics.settle）或到 4 s 模擬時間，才放下一波。
與訓練不同的地方：亂數 default_rng([seed, n])（任務檔）；碰撞體與物理沿用 layout()（零件 USD 原樣，不加 CCD、不換碰撞變體）；
第 2 波以後在播放中生成，不暫停時間軸；第 1 波照 apply_layout：stop -> 移除上一次的件 -> set_steps_while_stopped -> play。
只寫 session layer，不存場景。長迴圈每段都 await 讓出一格畫面（不卡 GUI）。

上半部是純計算（numpy，Isaac 外也能跑：outputs/tests/20261113_S1_pile_layout/ 的離線檢查）；下半部 layout_pile_run() 在 Kit 裡由
features/entry/api2.layout_pile() 經 _schedule() 呼叫，第三個參數是 api2._load_sort() 的命名空間（沿用 sort_parts 的 _state、
set_steps_while_stopped、part_pose、_boxes、where_is、SPEED）。
"""
PILE_VERSION = "2026-11-13 S1"
import builtins, datetime, json, math, os, time

import numpy as np

LROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__") or __file__)), ".."))
CLASSES = ("flange_round", "bracket_mid", "bracket_end")
# lab_cell_g1 來源籃（BasketColliders 世界座標，Kit 唯讀探測 outputs/tests/20261113_S1_pile_layout/exec/probe_readonly.json；
# 與 features/config.json scene_values_note 相同）。執行時會再從 stage 讀一次，讀不到才用這組。
BASKET = dict(inner_x=(0.1709, 0.8089), inner_y=(-0.2389, 0.3691), floor_z=0.6047, rim_z=0.7392)
# pile_config.yaml drop: 與 pile_drop.place_wave 內的常數
DROP = dict(margin_m=0.02, first_layer_above_rim_m=0.06, below_rim_m=0.10, above_top_m=0.04, wave_size=9, wave_max_seconds=4.0,
            wave_wall_seconds=180.0, gap_m=0.005, height0_m=0.12, grow_m=0.04, grow_every=500, max_attempts=6000, black_fraction=0.5,
            pile_height0_m=0.04, drop_clear_m=0.03)   # 第 2 波以後：零件剛好不碰堆面再抬高 drop_clear_m，高度帶起算寬度 pile_height0_m
SETTLE = dict(lin_m_s=0.001, ang_rad_s=0.01, hold_seconds=0.5)          # yolo/pipeline/sdg/gen_config.yaml physics.settle
POSE_BINS = dict(upright_max_deg=20.0, inverted_min_deg=160.0, side_deg=(70.0, 110.0))   # 任務檔：正立 <20、倒放 >160、側躺 70–110、其餘斜放
YIELD_EVERY = 200                                                         # 抽樣每 200 次讓出一格畫面


# ------------------------------------------------------------------ 純計算
def random_quat(rng):
    """SO(3) 均勻（pile_drop.random_quat），w x y z。"""
    u1, u2, u3 = rng.random(3)
    return np.array([math.sqrt(u1) * math.cos(2 * math.pi * u3), math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
                     math.sqrt(1 - u1) * math.cos(2 * math.pi * u2), math.sqrt(u1) * math.sin(2 * math.pi * u3)])


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_deg(q):
    """零件自己的 +Z 軸和世界 +Z 的夾角（度）。"""
    return float(math.degrees(math.acos(max(-1.0, min(1.0, quat_mat(q)[2, 2])))))


def pose_class(tilt):
    if tilt < POSE_BINS["upright_max_deg"]:
        return "upright"
    if tilt > POSE_BINS["inverted_min_deg"]:
        return "inverted"
    if POSE_BINS["side_deg"][0] <= tilt <= POSE_BINS["side_deg"][1]:
        return "side"
    return "tilted"


def ang_speed(Q0, Q1, dt):
    """兩組四元數（每列 w x y z）之間的角速度（rad/s）。先各自正規化成單位四元數再取內積。
    11/13 監察官（task-01 審查 F1）：PhysX 回傳的是 float32，長度略小於 1；不正規化時，完全沒動的零件（Q0 == Q1）內積 = |q|^2 < 1，
    2*arccos(1 - 3.5e-8)/0.05 = 0.0106 rad/s，超過 SETTLE["ang_rad_s"] = 0.01，那一波永遠判不出靜止。"""
    Q0 = np.asarray(Q0, float); Q1 = np.asarray(Q1, float)
    Q0 = Q0 / np.linalg.norm(Q0, axis=1, keepdims=True); Q1 = Q1 / np.linalg.norm(Q1, axis=1, keepdims=True)
    return 2 * np.arccos(np.abs((Q0 * Q1).sum(1)).clip(0, 1)) / dt


def sample_parts(seed, n):
    """3 類輪流發牌（每輪打散）、黑／鍍鋅、姿態；名稱照 sort_parts.plan_layout：<類別>_<表面>_<該類第幾件>。"""
    rng = np.random.default_rng([int(seed), int(n)])
    classes = []
    while len(classes) < n:
        r = list(CLASSES); rng.shuffle(r); classes += r
    classes = classes[:n]; parts = []
    for i, c in enumerate(classes):
        fin = "black" if rng.random() < DROP["black_fraction"] else "galvanized"
        idx = sum(1 for c2 in classes[:i] if c2 == c) + 1
        parts.append(dict(name=f"{c}_{fin}_{idx:02d}", cls=c, finish=fin, quat_wxyz=[float(v) for v in random_quat(rng)]))
    return parts, rng


def wave_floor(top_z, basket=BASKET):
    """這一波最低的外接球底（pile_drop.trial）。"""
    return max(basket["rim_z"] + DROP["first_layer_above_rim_m"] - DROP["below_rim_m"], top_z + DROP["above_top_m"])


def pile_heightmap(pile_pts, basket, cell=0.01):
    """現有堆（N×3 實際網格點，世界座標）的高度圖：每 cell（1 cm）一格取最高 z，再向四周多算 1 格（保守）；沒有點的格子＝籃底。
    回傳 dict(H, x0, y0, cell)。"""
    x0, y0 = basket["inner_x"][0], basket["inner_y"][0]
    nx = int(math.ceil((basket["inner_x"][1] - x0) / cell)) + 1; ny = int(math.ceil((basket["inner_y"][1] - y0) / cell)) + 1
    H = np.full((nx, ny), float(basket["floor_z"]))
    if pile_pts is not None and len(pile_pts):
        ix = np.clip(((pile_pts[:, 0] - x0) / cell).astype(int), 0, nx - 1); iy = np.clip(((pile_pts[:, 1] - y0) / cell).astype(int), 0, ny - 1)
        np.maximum.at(H, (ix, iy), pile_pts[:, 2])
        P = np.pad(H, 1, mode="edge"); H = np.max([P[i:i + nx, j:j + ny] for i in range(3) for j in range(3)], axis=0)
    return dict(H=H, x0=x0, y0=y0, cell=cell)


def origin_z_above_pile(hmap, pts_local, R, ox, oy):
    """零件（網格點 pts_local、轉動 R）原點放在水平 (ox, oy) 時，剛好不碰到堆的最低原點 z：每個網格點的正下方堆面高度減掉該點相對原點的高度，取最大。"""
    Q = pts_local @ R.T; H = hmap["H"]
    ix = np.clip(((ox + Q[:, 0] - hmap["x0"]) / hmap["cell"]).astype(int), 0, H.shape[0] - 1)
    iy = np.clip(((oy + Q[:, 1] - hmap["y0"]) / hmap["cell"]).astype(int), 0, H.shape[1] - 1)
    return float((H[ix, iy] - Q[:, 2]).max())


def place_wave_gen(parts, z_floor, spheres, rng, basket=BASKET, hmap=None, geo_pts=None):
    """pile_drop.place_wave 的產生器版：每 YIELD_EVERY 次抽樣 yield 一次（讓 Kit 推進一格畫面），完成時 return 起始外接球。
    hmap（第 2 波以後的現有堆高度圖）與 geo_pts（每類零件網格點）都給了：每個抽樣點的最低位置 = 這個姿態的零件剛好不碰到正下方堆面、再抬高
    drop_clear_m，上面再隨機加 [0, 高度帶]（高度帶從 pile_height0_m 起算、放不進去才加高）；零件從自己正下方的堆面上方一小段落下，
    不從整堆的頂上丟（外接球比扁平的支架大很多，用球頂量會讓下一波從 10 cm 以上丟、撞堆速度 > 2 m/s，薄支架一步穿進堆而被彈出籃）。
    沒給（第 1 波）：維持原本以 z_floor 起算的高度帶。"""
    placed_c, placed_r, height, k = [], [], (DROP["height0_m"] if hmap is None else DROP["pile_height0_m"]), 0
    m = DROP["margin_m"]
    for p in parts:
        c, r = spheres[p["cls"]]
        q = np.array(p["quat_wxyz"])
        for attempt in range(DROP["max_attempts"]):
            if attempt and attempt % DROP["grow_every"] == 0:
                height += DROP["grow_m"]
            cx = rng.uniform(basket["inner_x"][0] + m + r, basket["inner_x"][1] - m - r)
            cy = rng.uniform(basket["inner_y"][0] + m + r, basket["inner_y"][1] - m - r)
            if hmap is None:
                cz = rng.uniform(z_floor + r, z_floor + r + height)
            else:
                off = quat_mat(q) @ np.asarray(c, float)                   # 球心 − 零件原點
                oz = origin_z_above_pile(hmap, geo_pts[p["cls"]], quat_mat(q), cx - off[0], cy - off[1]) + DROP["drop_clear_m"]
                cz = oz + off[2] + rng.uniform(0.0, height)
            ctr = np.array([cx, cy, cz])
            k += 1
            if k % YIELD_EVERY == 0:
                yield None
            if not placed_c or bool((np.linalg.norm(np.array(placed_c) - ctr, axis=1) >= np.array(placed_r) + r + DROP["gap_m"]).all()):
                break
        else:
            raise RuntimeError(f"could not place the wave ({p['name']})")
        placed_c.append(ctr); placed_r.append(r)
        p["xyz"] = [float(v) for v in ctr - quat_mat(q) @ np.asarray(c, float)]
        p["sphere_ctr"] = [float(v) for v in ctr]; p["sphere_r"] = float(r)
    return [list(map(float, c)) for c in placed_c]


def run_gen(g):
    """離線：把產生器跑完，回傳它的 return 值。"""
    try:
        while True:
            next(g)
    except StopIteration as e:
        return e.value


def plan_offline(seed, n, spheres, basket=BASKET):
    """離線檢查用：只算第一波＋之後每波都假設堆頂＝籃底（真的堆頂要在 Kit 裡量），回傳各件起始位置。"""
    parts, rng = sample_parts(seed, n)
    for w0 in range(0, n, DROP["wave_size"]):
        run_gen(place_wave_gen(parts[w0:w0 + DROP["wave_size"]], wave_floor(basket["floor_z"], basket), spheres, rng, basket))
    return parts


# ------------------------------------------------------------------ Kit 端
async def _frames(n):
    import omni.kit.app
    for _ in range(n):
        await omni.kit.app.get_app().next_update_async()


async def part_geometry(root):
    """每類零件的外接球（網格點的 bbox 中心、最遠點距離；同 pile_drop.part_spheres）與最多 3000 個網格點（量穿底用）。
    同一個 Kit 裡只算一次（builtins._pile_part_geometry），每類之間讓出一格畫面。"""
    cache = getattr(builtins, "_pile_part_geometry", None)
    if cache:
        return cache
    from pxr import Usd, UsdGeom
    out = {}
    for c in CLASSES:
        ps = Usd.Stage.Open(os.path.join(root, "parts", "usd", f"{c}.usd"))
        pts = np.vstack([np.array(UsdGeom.Mesh(q).GetPointsAttr().Get(), float) for q in ps.Traverse() if q.IsA(UsdGeom.Mesh)])
        ctr = (pts.min(0) + pts.max(0)) / 2
        sub = pts[np.linspace(0, len(pts) - 1, min(3000, len(pts))).astype(int)]
        out[c] = dict(center=ctr, radius=float(np.linalg.norm(pts - ctr, axis=1).max()), pts=sub)
        await _frames(1)
    builtins._pile_part_geometry = out
    return out


def read_basket():
    """BasketColliders 的世界座標；讀不到就用 BASKET。"""
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
        st = omni.usd.get_context().get_stage(); base = "/World/container_h20/container_h20_inst/BasketColliders"
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"], useExtentsHint=False)
        box = lambda n: bc.ComputeWorldBound(st.GetPrimAtPath(f"{base}/{n}")).ComputeAlignedRange()
        fl, xn, xp, yn, yp = (box(n) for n in ("floor", "wall_xn", "wall_xp", "wall_yn", "wall_yp"))
        b = dict(inner_x=(float(xn.GetMax()[0]), float(xp.GetMin()[0])), inner_y=(float(yn.GetMax()[1]), float(yp.GetMin()[1])),
                 floor_z=float(fl.GetMax()[2]), rim_z=float(xn.GetMax()[2]), source="stage BasketColliders")
        if not (0.5 < b["inner_x"][1] - b["inner_x"][0] < 0.8 and 0.5 < b["inner_y"][1] - b["inner_y"][0] < 0.8 and 0.1 < b["rim_z"] - b["floor_z"] < 0.2):
            raise ValueError(f"implausible basket {b}")
        return b
    except Exception as e:
        return dict(BASKET, source=f"constant (stage read failed: {e!r})")


def _poses(sp, names):
    """PhysX 位姿（sort_parts.part_pose）；還沒建好的件回 None。"""
    out = []
    for n in names:
        try:
            out.append(sp["part_pose"](n))
        except Exception:
            out.append(None)
    return out


def _lowest_z(pose, geo):
    R = quat_mat(pose[3:7]); return float((geo["pts"] @ R.T)[:, 2].min() + pose[2])


async def settle_wave(sp, tl, names, geo_by_name, t_wall0):
    """等到每件都靜止 SETTLE["hold_seconds"]（模擬時間），或 DROP["wave_max_seconds"]。每格畫面只讀位姿（不卡 GUI）。"""
    import time as _t
    start = t_prev = tl.get_current_time(); still_since = None; settled = False; frames = 0; peak = 0.0
    prev = _poses(sp, names)
    while tl.get_current_time() - start < DROP["wave_max_seconds"]:
        if _t.time() - t_wall0 > DROP["wave_wall_seconds"]:
            break
        await _frames(1); frames += 1
        tt = tl.get_current_time(); dt = tt - t_prev
        if dt <= 0:
            continue
        cur = _poses(sp, names)
        if any(p is None for p in cur) or any(p is None for p in prev):
            prev, t_prev, still_since = cur, tt, None; continue
        P0, P1 = np.array([p[:3] for p in prev]), np.array([p[:3] for p in cur])
        Q0, Q1 = np.array([p[3:] for p in prev]), np.array([p[3:] for p in cur])
        lin = np.linalg.norm(P1 - P0, axis=1) / dt; ang = ang_speed(Q0, Q1, dt)
        peak = max(peak, float(lin.max()))
        if (lin < SETTLE["lin_m_s"]).all() and (ang < SETTLE["ang_rad_s"]).all():
            still_since = tt if still_since is None else still_since
            if tt - still_since >= SETTLE["hold_seconds"]:
                settled = True; break
        else:
            still_since = None
        prev, t_prev = cur, tt
    return dict(settled=settled, sim_seconds=round(tl.get_current_time() - start, 3), frames=frames, peak_speed_m_s=round(peak, 3),
                wall_seconds=round(_t.time() - t_wall0, 2))


def _spawn(st, root, path, p):
    from pxr import Gf, UsdGeom
    prim = st.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(os.path.join(root, "parts", "usd", f"{p['cls']}.usd"))
    vs = prim.GetVariantSets().GetVariantSet("finish")
    if vs:
        vs.SetVariantSelection(p["finish"])
    x = UsdGeom.Xformable(prim); x.ClearXformOpOrder()
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*p["xyz"]))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*[float(a) for a in p["quat_wxyz"]]))


def _moved(start_xyz, poses):
    """這一波每件從生成位置到現在的位移（m）：證明播放中生成的件真的有掉、PhysX 讀得到。讀不到的件數另計。"""
    d = [float(np.linalg.norm(np.asarray(p[:3]) - np.asarray(s))) for s, p in zip(start_xyz, poses) if p is not None]
    return dict(unread=sum(1 for p in poses if p is None), min=round(min(d), 4) if d else None,
                median=round(float(np.median(d)), 4) if d else None, max=round(max(d), 4) if d else None)


async def layout_pile_run(seed, n, sp, wave_size=None):
    """sp = api2._load_sort() 的命名空間；wave_size 預設 25（訓練值），測試「播放中生成」時可設小。
    回傳摘要；layout.json 寫到 outputs/sort/<時間>_pile_s<seed>_n<n>/。"""
    import omni.usd, omni.timeline
    from pxr import Usd
    seed = int(time.time()) % 100000 if seed is None else int(seed); n = int(n)
    t0 = time.time(); root = sp["SROOT"]; PARTS = sp["PARTS"]
    run = os.path.join(sp["SOUT"], datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"_pile_s{seed}_n{n}"); os.makedirs(run, exist_ok=True)
    geo = await part_geometry(root)
    spheres = {c: (g["center"], g["radius"]) for c, g in geo.items()}
    basket = read_basket()
    parts, rng = sample_parts(seed, n)
    st = omni.usd.get_context().get_stage(); tl = omni.timeline.get_timeline_interface(); sl = st.GetSessionLayer()
    # 第 1 波之前：照 sort_parts.apply_layout（stop、步數設定、只刪只存在於 session layer 的件、原本 6 件 inactive、清箱子紀錄）
    tl.stop(); await _frames(10)
    steps_info = sp["set_steps_while_stopped"](sp["DEFAULT_CONFIG"]["steps_per_frame"])
    st.SetEditTarget(Usd.EditTarget(sl))                                   # 畫面跟著 PhysX（history/failures.md 四、11-08）
    removed = []; others = [l for l in st.GetLayerStack(includeSessionLayers=False)]
    with Usd.EditContext(st, sl):
        pr = st.GetPrimAtPath(PARTS)
        for ch in list(pr.GetAllChildren()):
            nm = ch.GetName(); path = ch.GetPath()
            if nm in sp["ORIGINAL_PARTS"]:
                ch.SetActive(False)
            elif sl.GetPrimAtPath(path) and not any(l.GetPrimAtPath(path) for l in others):
                st.RemovePrim(path); removed.append(nm)
    s = sp["_state"](); s["layout"] = None; s["maps"] = {}
    builtins._lab_basket = None; builtins._lab_basket_empty = True
    await _frames(2)
    names, waves = [], []
    ws = int(wave_size or DROP["wave_size"])
    for w0 in range(0, n, ws):
        wave = parts[w0:w0 + ws]
        top = basket["floor_z"]; pile_pts = None
        if names:                                                          # 現有堆的實際網格點（世界座標）；堆頂只記在報告裡
            pts = []
            for k, p in enumerate(_poses(sp, names)):
                if p is not None:
                    pts.append(geo[parts[k]["cls"]]["pts"] @ quat_mat(p[3:7]).T + np.asarray(p[:3], float))
            if pts:
                pile_pts = np.vstack(pts); top = max(top, float(pile_pts[:, 2].max()))
        z_floor = wave_floor(top, basket)
        g = place_wave_gen(wave, z_floor, spheres, rng, basket, pile_heightmap(pile_pts, basket) if pile_pts is not None else None,
                           {c: gg["pts"] for c, gg in geo.items()})
        cpu = 0.0; seg_max = 0.0; n_seg = 0
        while True:                                                        # 抽樣分段：每段之間讓出一格畫面；量每段的 Python 時間
            c0 = time.perf_counter()
            try:
                next(g); done = False
            except StopIteration:
                done = True
            dtc = time.perf_counter() - c0; cpu += dtc; seg_max = max(seg_max, dtc); n_seg += 1
            if done:
                break
            await _frames(1)
        sample_cpu = dict(total_s=round(cpu, 4), max_segment_s=round(seg_max, 4), segments=n_seg)
        with Usd.EditContext(st, sl):
            for p in wave:
                _spawn(st, root, f"{PARTS}/{p['name']}", p); names.append(p["name"])
        start_of_wave = [p["xyz"] for p in wave]
        await _frames(3)
        if tl.is_stopped():
            tl.play()
        await _frames(2)
        r = await settle_wave(sp, tl, names, geo, time.time())
        r.update(wave=len(waves), parts=len(names), release_floor_z=round(z_floor, 4), pile_top_before_z=round(float(top), 4), sample_cpu=sample_cpu,
                 moved_after_spawn_m=_moved(start_of_wave, _poses(sp, [p["name"] for p in wave])))
        waves.append(r)
    # 真值（只用於評分，不進任何決策）
    boxes = sp["_boxes"](); fl = basket["floor_z"]; truth = []; settled = {}
    for k, (p, pose) in enumerate(zip(parts, _poses(sp, names))):
        if pose is None:
            truth.append(dict(name=p["name"], error="no PhysX pose")); continue
        tl_ = tilt_deg(pose[3:7]); low = _lowest_z(pose, geo[p["cls"]])
        rec = dict(name=p["name"], cls=p["cls"], xyz=[round(v, 5) for v in pose[:3]], quat_wxyz=[round(v, 6) for v in pose[3:7]],
                   at=sp["where_is"](pose, boxes), tilt_deg=round(tl_, 2), pose=pose_class(tl_), lowest_z=round(low, 5),
                   below_floor_mm=round(1000 * (fl - low), 2), start_xyz=[round(v, 5) for v in p["xyz"]], start_quat_wxyz=p["quat_wxyz"])
        truth.append(rec); settled[p["name"]] = dict(xyz=rec["xyz"], at=rec["at"], below_floor_mm=rec["below_floor_mm"])
    from collections import Counter
    at_c = Counter(t.get("at", "error") for t in truth); pose_c = Counter(t.get("pose", "error") for t in truth if t.get("at") == "source")
    counts = dict(Counter(p["cls"] for p in parts)); finishes = dict(Counter(p["finish"] for p in parts))
    worst = max((t.get("below_floor_mm", -1e9) for t in truth), default=None)
    lay = dict(mode="pile", version=PILE_VERSION, seed=seed, count=n, counts=counts, finishes=finishes,
               parts=[dict(name=p["name"], cls=p["cls"], finish=p["finish"]) for p in parts], run_dir=run,
               applied=dict(steps=steps_info, removed=removed, settled=settled, boxes=boxes),
               rules=dict(source="yolo/pipeline/sdg/pile/pile_drop.py (frozen)", rng="default_rng([seed, n])", drop=DROP, settle=SETTLE,
                          pose_bins=POSE_BINS, physics="layout() as is: part USD colliders, no per-body CCD, no collision variant",
                          later_waves="spawned while playing (no pause)", wave_size_used=ws),
               basket=basket, spheres={c: dict(center=[float(v) for v in g["center"]], radius=g["radius"]) for c, g in geo.items()},
               waves=waves, wall_seconds=round(time.time() - t0, 2),
               truth_for_scoring_only=dict(parts=truth, at=dict(at_c), pose_in_source=dict(pose_c), max_below_floor_mm=worst,
                                           max_center_z=max((t["xyz"][2] for t in truth if "xyz" in t), default=None),
                                           max_lowest_z=max((t["lowest_z"] for t in truth if "lowest_z" in t), default=None)))
    json.dump(lay, open(os.path.join(run, "layout.json"), "w"), indent=1, default=str)
    s["layout"] = lay
    n_src = at_c.get("source", 0)
    print(f"layout_pile seed {seed} n {n}: {n_src} in the source basket, {n - n_src} outside {dict(at_c)}; poses in the basket {dict(pose_c)}; "
          f"deepest below floor {worst} mm; waves settled {[w['settled'] for w in waves]}; {round(time.time() - t0, 1)} s  {run}/layout.json")
    return dict(seed=seed, n=n, in_source=n_src, at=dict(at_c), pose_in_source=dict(pose_c), max_below_floor_mm=worst,
                waves=[dict(settled=w["settled"], sim_s=w["sim_seconds"], frames=w["frames"]) for w in waves], run_dir=run)
