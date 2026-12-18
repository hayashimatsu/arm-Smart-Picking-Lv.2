"""lab/place_by_map.py -- task-10 下一階段（執行官 [(idxL)G3-Executor(1)]，2026-11-15）：放置先看箱內、不硬塞。測試中，三個開關預設關（＝舊行為）。
Lin 11/15：「『放在』別件上是沒問題的，但是現在的測試當中好像都沒在判斷箱子裡面有沒有東西一樣在硬塞手上的零件到箱子內。我不允許這樣。」
只讀腕上深度做出的箱內高度圖（features/camera/live_perception.BasketMap.top，每格＝看到的最高點離箱底高度），不讀真值、不讀 CAD（D5）。
開關（features/grasp/live_pick.py 的 P）：
  place_z_from_map        放置高度＝零件佔地範圍內高度圖第 3 高的格（支撐）＋吊掛＋間隙；張開的兩指範圍內的高度也算進來，指尖不得低於它。
                          取代一律「箱底＋吊掛＋間隙」（live_pick.py:1187）。下降前再用最新高度圖算一次，只會往上修。看到的格 <70% 就照舊、記錄。
  place_stack_fallback    BasketMap 找不到空位時，不退到 emptiest_spot，改選「佔地範圍內高度差最小」的點（最安穩的疊放點）。
  place_verify_after_release  放開後往上離開時，高度圖若更新過，看佔地範圍：看到 ≥70% 且有東西（>occ_h）→ place_verified=True（只記錄、不擋）。
評分（不屬於規劃；只用真值，和規劃不共用公式）：jam_events()＝放置段期間箱內已放件位移 >10 mm 或轉 >10° 即「硬塞」。"""
import math
import numpy as np

PCT = 98.0               # 只在紀錄欄位 p98 用（對照）；支撐高度用第 3 高的格（support()）
SEEN_MIN = 0.7           # 同 BasketMap.evaluate 的「看過」門檻


def geom_of(bmap):
    return dict(x0=bmap.x0, y0=bmap.y0, R=bmap.RES, nx=bmap.nx, ny=bmap.ny, floor_z=bmap.floor_z, rim_z=bmap.rim_z, occ_h=bmap.occ_h, wall_m=bmap.wall_m)


def geom_from_snapshot(g):
    return dict(x0=float(g[0]), y0=float(g[1]), R=float(g[2]), nx=int(g[3]), ny=int(g[4]), floor_z=float(g[5]), rim_z=float(g[6]), wall_m=float(g[7]), occ_h=float(g[8]))


def poly_mask(geom, polys):
    """多個凸多邊形（世界 xy 角點）蓋到的格（同 BasketMap._px 的 (col=y, row=x) 慣例）"""
    import cv2
    m = np.zeros((geom["nx"], geom["ny"]), np.uint8)
    for poly in polys:
        pts = np.array([(int(round((p[1] - geom["y0"]) / geom["R"])), int(round((p[0] - geom["x0"]) / geom["R"]))) for p in poly], np.int32)
        cv2.fillConvexPoly(m, pts, 1)
    return m > 0


BLOCK = 9.0             # mark_stale(block=True)：剛放、地圖還沒看到的件所在格（疊放退路不可選）


def mark_stale(top, geom, outlines, block=False):
    """BasketMap 記住的已放件外形（add_outline）裡，高度圖仍是空（< occ_h）的格＝那件放下後地圖還沒更新（放下後只慢舉 3 cm，閘門要手在高處才更新）。
    這些格當「沒看過」（NaN），不讓「剛放的件在地圖上還是空地」被當成可以放、或被當成支撐 0。回傳 (新 top, 改了幾格)。"""
    if outlines is None or len(outlines) == 0:
        return top, 0
    t = top.copy(); n = 0
    for o in outlines:                                                       # 一個外形一個外形看：外形裡任何一格 ≥ occ_h＝那件被看到過（直立 flange 只有管口一圈高 55 mm、盤面約 5 mm，盤面是真的低，不是過時）
        m = poly_mask(geom, [[tuple(c) for c in o]])
        if not m.any() or float(np.nan_to_num(t[m], nan=0.0).max()) >= geom["occ_h"]:
            continue
        mm = m & ~(np.nan_to_num(t, nan=0.0) >= geom["occ_h"]); t[mm] = BLOCK if block else np.nan; n += int(mm.sum())
    return t, n


def support(top, geom, polys, pct=PCT):
    """多邊形蓋到的格：看過的比例、看過的格裡高度第 pct 百分位（m，離箱底；沒看過的格不算）、最高"""
    m = poly_mask(geom, polys)
    n = int(m.sum())
    if n == 0:
        return dict(n=0, seen=0.0, h=0.0, hmax=0.0)
    v = top[m]; ok = np.isfinite(v)
    if not ok.any():
        return dict(n=n, seen=0.0, h=0.0, hmax=0.0)
    vv = np.sort(np.maximum(v[ok], 0.0))
    h = float(vv[-3]) if vv.size >= 3 else float(vv[-1])                    # 第 3 高的格：容許 1–2 格深度雜點，但薄邊（flange 盤緣 5 mm、只佔佔地 <2%）也算支撐——第 98 百分位會漏掉它而壓進 2 mm（圖 B）
    return dict(n=n, seen=round(float(ok.mean()), 3), h=h, hmax=float(vv[-1]), p98=float(np.percentile(vv, pct)))


def z_place_map(top, geom, part_polys, finger_polys, hold_off, place_clear, finger_descent, z_old):
    """放置 TCP 高度。part：零件底部（TCP 下 hold_off）要在佔地支撐之上 place_clear；finger：指尖（TCP 下 finger_descent）要在指墊範圍的高度之上 place_clear。
    只會比舊值高（舊值＝箱底＋吊掛＋間隙）。回傳 (z, rec)；看過的格不夠（<SEEN_MIN）→ 回舊值，rec["used"]=False。"""
    sp = support(top, geom, part_polys); sf = support(top, geom, finger_polys) if finger_polys else dict(n=0, seen=1.0, h=0.0, hmax=0.0)
    z_part = geom["floor_z"] + sp["h"] + hold_off + place_clear
    z_fing = geom["floor_z"] + sf["h"] + finger_descent + place_clear
    ok = sp["seen"] >= SEEN_MIN and (sf["n"] == 0 or sf["seen"] >= SEEN_MIN)
    z = max(z_old, z_part, z_fing) if ok else z_old
    rec = dict(used=bool(ok), z_old=round(z_old, 4), z=round(z, 4), raise_mm=round(1000 * (z - z_old), 1), part_support_mm=round(1000 * sp["h"], 1), part_max_mm=round(1000 * sp["hmax"], 1),
               part_seen=sp["seen"], finger_support_mm=round(1000 * sf["h"], 1), finger_seen=sf["seen"], by=("finger" if z_fing > z_part else "part") if ok else "old (map not seen)")
    return z, rec


def stable_stack_spot(top, geom, wall_mask, part_poly_fn, finger_poly_fn, yaws, step=0.01, margin=0.03):
    """BasketMap 找不到空位時的退路（取代 emptiest_spot）：每 step 一個候選中心 × yaws，佔地（零件＋兩指）不碰牆帶、看過 ≥70%；
    取「零件佔地內高度差（第 3 高 − p10）最小」，同分取支撐較低者。回傳 dict(xy, yaw_deg, spread_mm, support_mm, n_cand) 或 None。"""
    best = None; n = 0
    xs = np.arange(geom["x0"] + margin, geom["x0"] + geom["nx"] * geom["R"] - margin, step)
    ys = np.arange(geom["y0"] + margin, geom["y0"] + geom["ny"] * geom["R"] - margin, step)
    for yaw in yaws:
        for x in xs:
            for y in ys:
                pp = part_poly_fn((x, y), yaw); fp = finger_poly_fn((x, y), yaw)
                m_all = poly_mask(geom, [pp] + list(fp))
                if (m_all & wall_mask).any() or (np.nan_to_num(top[m_all], nan=0.0) >= BLOCK).any():
                    continue
                m = poly_mask(geom, [pp]); v = top[m]; ok = np.isfinite(v)
                if m.sum() == 0 or ok.mean() < SEEN_MIN:
                    continue
                vv = np.sort(np.maximum(v[ok], 0.0)); sup = float(vv[-3]) if vv.size >= 3 else float(vv[-1]); spread = sup - float(np.percentile(vv, 10)); n += 1   # 支撐＝第 3 高（同 support）
                key = (round(spread, 4), round(sup, 4))
                if best is None or key < best[0]:
                    best = (key, dict(xy=[round(float(x), 4), round(float(y), 4)], yaw_deg=round(float(yaw), 2), spread_mm=round(1000 * spread, 1), support_mm=round(1000 * sup, 1)))
    if best is None:
        return None
    best[1]["n_cand"] = n; return best[1]


stable_stack_spot_exact = stable_stack_spot          # 逐點畫遮罩的原版（離線對照用；GUI B 場在 Kit 主執行緒一次 2.8–5.4 s，Reviewer F1）

# ---------------------------------------------------------------- 修正 1（監察官 00:58；Reviewer F1）：疊放點搜尋要有時間上限、不重找
BUDGET_S = 0.25          # 一次搜尋的牆上時間上限（到時回傳目前最好的點，timed_out=True）
_STACK_CACHE = {}        # 同一張地圖＋同一組 yaw＋同一個佔地 → 直接用上次的結果（夾住拉測後的重選不再整套重找）


def _kernel(poly_fn, yaw, R, half=0.20):
    """佔地多邊形（以 (0,0) 為放置點）畫在 K×K 的小格上；中心格＝放置點。poly_fn 回傳一個多邊形或多邊形清單。"""
    K = int(round(2 * half / R)) | 1; g = dict(x0=-(K // 2 + 0.5) * R, y0=-(K // 2 + 0.5) * R, R=R, nx=K, ny=K)
    ps = poly_fn((0.0, 0.0), yaw)
    if len(ps) and not hasattr(ps[0][0], "__len__"):
        ps = [ps]
    return poly_mask(g, list(ps)).astype(np.uint8)


def stable_stack_spot_fast(top, geom, wall_mask, part_poly_fn, finger_poly_fn, yaws, margin=0.03, budget_s=BUDGET_S, slow_hook=None, use_cache=True):
    """同 stable_stack_spot 的準則，但每個 yaw 用整張圖的濾波算（OpenCV：旋轉後的佔地當核，dilate＝佔地內最高、erode＝最低、filter2D＝看過比例），
    不逐點畫遮罩。支撐用佔地內**最高**（比第 3 高保守：只會更高，不會壓）；高度差＝最高 − 最低（看過的格）。
    budget_s：每換一個 yaw 檢查一次牆上時間，超過就回傳目前最好的點（timed_out=True）；None＝不設上限（只給反向檢查用）。
    slow_hook(yaw)：反向檢查用，模擬很慢的搜尋。回傳 dict(xy, yaw_deg, spread_mm, support_mm, n_cand, ms, timed_out, yaws_done, cached) 或 None。"""
    import cv2, time as _t
    t0 = _t.time(); R = geom["R"]
    key = None
    if use_cache:
        k0 = _kernel(part_poly_fn, yaws[0], R).tobytes() if len(yaws) else b""
        key = (hash(np.nan_to_num(top, nan=-1.0).tobytes()), hash(np.asarray(wall_mask).tobytes()), tuple(round(float(y), 2) for y in yaws), hash(k0), round(margin, 3))
        if key in _STACK_CACHE:
            r_ = dict(_STACK_CACHE[key]); r_.update(cached=True, ms=round(1000 * (_t.time() - t0), 1)); return r_
    fin = np.isfinite(top); hv = np.where(fin, np.maximum(top, 0.0), -1.0).astype(np.float32); lo_src = np.where(fin, np.maximum(top, 0.0), 99.0).astype(np.float32)
    forbid = (np.asarray(wall_mask, bool) | (np.nan_to_num(top, nan=0.0) >= BLOCK)).astype(np.uint8)
    ii, jj = np.meshgrid(np.arange(geom["nx"]), np.arange(geom["ny"]), indexing="ij")
    xs = geom["x0"] + (ii + 0.5) * R; ys = geom["y0"] + (jj + 0.5) * R
    inbox = (xs >= geom["x0"] + margin) & (xs <= geom["x0"] + geom["nx"] * R - margin) & (ys >= geom["y0"] + margin) & (ys <= geom["y0"] + geom["ny"] * R - margin)
    best = None; n = 0; done = 0; timed_out = False
    for yaw in yaws:
        if budget_s is not None and done > 0 and _t.time() - t0 > budget_s:
            timed_out = True; break
        if slow_hook is not None:
            slow_hook(yaw)
        kp = _kernel(part_poly_fn, yaw, R); kf = _kernel(finger_poly_fn, yaw, R) if finger_poly_fn is not None else np.zeros_like(kp)
        ka = (kp | kf).astype(np.uint8)
        if kp.sum() == 0:
            continue
        bad = cv2.dilate(forbid, ka, borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
        mx = cv2.dilate(hv, kp, borderType=cv2.BORDER_CONSTANT, borderValue=0.0)
        mn = cv2.erode(lo_src, kp, borderType=cv2.BORDER_CONSTANT, borderValue=99.0)
        seen = cv2.filter2D(fin.astype(np.float32), -1, kp.astype(np.float32) / float(kp.sum()), borderType=cv2.BORDER_CONSTANT)
        ok = (~bad) & (seen >= SEEN_MIN) & inbox
        done += 1
        if not ok.any():
            continue
        spread = np.where(ok, np.maximum(mx, 0.0) - np.minimum(mn, np.maximum(mx, 0.0)), np.inf); n += int(ok.sum())
        flat = np.lexsort((np.where(ok, mx, np.inf).ravel(), np.round(spread, 4).ravel())); i0 = int(flat[0]); i, j = np.unravel_index(i0, ok.shape)
        cand = (round(float(spread[i, j]), 4), round(float(mx[i, j]), 4))
        if best is None or cand < best[0]:
            best = (cand, dict(xy=[round(float(xs[i, j]), 4), round(float(ys[i, j]), 4)], yaw_deg=round(float(yaw), 2), spread_mm=round(1000 * cand[0], 1), support_mm=round(1000 * max(cand[1], 0.0), 1)))
    ms = round(1000 * (_t.time() - t0), 1)
    if best is None:
        return None                                                          # 找不到（或時間到還沒找到）：同舊版回 None，掛接點保留原點
    res = dict(best[1], n_cand=n, ms=ms, timed_out=timed_out, yaws_done=done, cached=False)
    if use_cache and key is not None and not timed_out:
        if len(_STACK_CACHE) > 64:
            _STACK_CACHE.clear()
        _STACK_CACHE[key] = dict(res)
    return res


stable_stack_spot = stable_stack_spot_fast           # live_pick 的掛接點呼叫的名字：改成有時間上限＋快取的版本（函式介面相同，多了 budget_s 等選項）

RISE_RESPOT_M = 0.020    # 修正 2：下降前佔地支撐比選點時高出 >20 mm → 重選（監察官 00:58）


def need_respot(rec_first, rec_pre, thr=RISE_RESPOT_M):
    """rec_first／rec_pre＝z_place_map 的紀錄（選點時、下降前）。下降前佔地支撐（第 3 高）比選點時高出 > thr → True（選點用的地圖過時：B 場藍箱那次 5 → 39.9 mm）。"""
    if not rec_first or not rec_pre or not rec_first.get("used") or not rec_pre.get("used"):
        return False
    return (rec_pre["part_support_mm"] - rec_first["part_support_mm"]) > 1000 * thr


def verify_placed(top, geom, part_polys):
    """放開後：佔地範圍看過 ≥70% 且支撐（第 3 高的格）> occ_h（那裡現在有東西）→ True；看過不夠 → None；看過但空 → False"""
    s = support(top, geom, part_polys)
    if s["seen"] < SEEN_MIN:
        return None, s
    return bool(s["h"] > geom["occ_h"]), s


# ---------------------------------------------------------------- 評分（真值；不屬於規劃）
def _qang(a, b):
    d = abs(sum(x * y for x, y in zip(a, b))) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def jam_events(before, after, tol_mm=10.0, tol_deg=10.0, skip=()):
    """before／after＝{件名: [x,y,z,qw,qx,qy,qz]}（放置段開始前與放開離開後，真值，只評分）。箱內已放件任一件位移 >tol_mm 或轉 >tol_deg → 一筆「硬塞」。"""
    out = []
    for n, a in before.items():
        if n in skip or n not in after:
            continue
        b = after[n]; dm = 1000.0 * math.dist(a[:3], b[:3]); da = _qang(a[3:7], b[3:7])
        if dm > tol_mm or da > tol_deg:
            out.append(dict(name=n, mm=round(dm, 1), deg=round(da, 1)))
    return out


# ---------------------------------------------------------------- F2（監察官 11:45；Lin 11/16「這個慢慢離開在未來可以拿掉，可以直接離開」）：放開後直接離開、途中確認
def arm_deferred_verify(bmap, geom, part_polys, rec, on_verified=None, gate=None):
    """放開後不另外停：把 bmap.update 包一層（只這個 BasketMap 物件，不改 live_perception），之後第一次「高度圖真的更新了」就看一次佔地
    （同 verify_placed：看過 ≥70% 且支撐 > occ_h → True），結果寫進 rec（verified、seen、support_mm、updates_waited），然後拆掉這層。
    下一段（回 view A 或飛去下一件）本來就先垂直升到搬運高度，地圖在手高時更新——確認就在那段路上做，不多一段路、不多一次停。
    再次呼叫（下一件放開）會先拆掉上一層；一直沒更新 → rec["verified"] 維持 None（只記錄）。
    R08 E（11/17）：gate()＝(可以判嗎, 紀錄)——手還低時（手指擋住剛放的件，被擋的格保留放置前的值卻算「看過」）不判，等下一次新鮮更新；
    判的當下把 gate 的紀錄（手的高度）寫進 rec["at"]。gate=None＝舊行為。"""
    disarm_deferred_verify(bmap)
    orig = bmap.update; fresh0 = int(bmap.fresh); rec.update(verified=None, armed=True, updates_waited=0)
    last = [fresh0]

    def update(P, ok, _orig=orig):
        _orig(P, ok)
        rec["updates_waited"] = rec.get("updates_waited", 0) + 1
        if int(bmap.fresh) > last[0] and rec.get("verified") is None:
            last[0] = int(bmap.fresh)
            if gate is not None:
                g_ok, g_info = gate()
                if not g_ok:
                    rec["skipped_low"] = rec.get("skipped_low", 0) + 1; return
                rec["at"] = g_info
            with bmap.lock:
                top = bmap.top.copy()
            v_, s_ = verify_placed(top, geom, part_polys)
            rec.update(verified=v_, seen=s_["seen"], support_mm=round(1000 * s_["h"], 1), fresh=int(bmap.fresh) - fresh0)
            if v_ is True and on_verified is not None:
                on_verified()                                                 # 掛接點用它把該次放置的 place_verified 設成 True（sort 的計數讀這一欄）
            disarm_deferred_verify(bmap)
    bmap._pbm_orig_update = orig; bmap.update = update


def disarm_deferred_verify(bmap):
    o = getattr(bmap, "_pbm_orig_update", None)
    if o is not None:
        if "update" in getattr(o, "__dict__", {}) or getattr(o, "_pbm_forwarder", False):
            bmap.update = o                                                   # R08 E：包之前已經有轉發（forward_pending），拆包裝時留著它
        else:
            try:
                del bmap.update                                               # 拿掉實例上的包裝，回到類別的 update
            except AttributeError:
                pass
        bmap._pbm_orig_update = None


FORWARD_MAX = 60        # R08 E：換箱後最多轉發這麼多次更新給舊箱地圖（約 2–3 s 的畫面；手早就離開舊箱，再轉也看不到）


def forward_pending(prev_map, new_map, rec=None, limit=FORWARD_MAX):
    """R08 E（11/17）：下一件換箱時 live.basket_map 換成新箱的地圖，舊箱地圖的延後確認就收不到畫面（021409：5/5 個 None 都是這樣）。
    舊地圖還在等（_pbm_orig_update 不是 None）→ 把新地圖的 update 包一層：每一格畫面也交給舊地圖（它用自己的箱子範圍篩點，
    看不到舊箱的格會自己略過）；舊地圖確認完、或轉發 limit 次後，拆掉這層。rec＝舊放置的 place_verify_after（記轉發幾次、為什麼停）。
    回傳 True＝有裝轉發。"""
    if prev_map is None or prev_map is new_map or getattr(prev_map, "_pbm_orig_update", None) is None:
        return False
    orig = new_map.update; n = [0]
    if rec is not None:
        rec["forwarded"] = 0

    def update(P, ok, _orig=orig):
        _orig(P, ok)
        if getattr(prev_map, "_pbm_orig_update", None) is not None and n[0] < limit:
            prev_map.update(P, ok); n[0] += 1
            if rec is not None:
                rec["forwarded"] = n[0]
            return
        if rec is not None and rec.get("verified") is None:
            rec["why_none"] = f"bin switched; no fresh view of this bin in {n[0]} forwarded updates"
        if new_map.__dict__.get("update") is update:                          # 只拆自己這層（之後新地圖自己的延後確認會再包）
            del new_map.update
        elif getattr(new_map, "_pbm_orig_update", None) is update:
            new_map._pbm_orig_update = _orig                                  # 新地圖在這層上面又包了延後確認：把底下換回原本的
    update._pbm_forwarder = True
    new_map.update = update
    return True


def box_point_dist(P, box):
    """點到有向方塊的距離（m；方塊內為 0）。box＝(中心, 3 軸, 半長)，同 t08_plan.boxes／finger_boxes。"""
    cc, Ax, h = box; loc = np.abs((np.asarray(P) - cc) @ np.asarray(Ax).T) - np.asarray(h)
    return np.linalg.norm(np.maximum(loc, 0.0), axis=1)


def rounded_up_then_over(p0, zt, target, r=0.07, step=0.004):
    """放開點 p0 垂直升到 zt，再水平去 target（xy）；轉角用半徑 r 的四分之一圓（同 fly 的 fillet 做法，近似）。回傳 TCP 路徑點（N×3）。"""
    p0 = np.asarray(p0, float); t = np.asarray(target, float); d = t[:2] - p0[:2]; L = float(np.linalg.norm(d))
    u = d / L if L > 1e-6 else np.array([1.0, 0.0]); r = min(r, max(zt - p0[2], 0.0), L)
    pts = [p0 + np.array([0, 0, s]) for s in np.arange(0.0, max(zt - r - p0[2], 0.0), step)]
    c = np.array([p0[0] + u[0] * r, p0[1] + u[1] * r, zt - r])
    for th in np.linspace(0, math.pi / 2, 24):
        pts.append(np.array([c[0] - u[0] * r * math.cos(th), c[1] - u[1] * r * math.cos(th), c[2] + r * math.sin(th)]))
    for s in np.arange(r, L, 0.01):
        pts.append(np.array([p0[0] + u[0] * s, p0[1] + u[1] * s, zt]))
    return np.array(pts)
