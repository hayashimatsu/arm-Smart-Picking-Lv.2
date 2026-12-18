"""lab/place_lowest.py -- W11 放置：看得到的最低處、放了就走（執行官 (idxL)G3-Executor(1)，2026-11-16；測試中，開關 P["place_lowest"] 預設關＝舊行為）。
Lin 11/16（R02 §5）：「需要的是放置的xy平面中選擇最低處（z的世界座標最小處）」「我們可以瞄準籃子可以看到底部的地方去放置」
「按照零件的輪廓所代表的外框去想要怎麼擺設在箱子內部」「零件本身不會放在超過箱子以外的地方」
「放了就要走，零件撞到箱子裡的東西是正常的，因為你會『堆』東西」。
只讀腕上深度做出的箱內高度圖（BasketMap.top：每格＝看到的最高點離箱底高度，NaN＝沒看過）與零件外框（view A 深度量的 footprint），不讀真值、不讀 CAD（D5）。
箱子內框＝BasketMap 的框（箱子 bbox，含牆）扣牆厚 BIN_WALL_M（場景 lab_cell_g1.usda 的 lab_cell.bin_size.wall＝0.01 m；環境常數，不是零件尺寸）。
純計算（numpy＋cv2），Isaac 外也能跑；live_pick 的掛接點在 outputs/tests/20261116_weisung_fix/W11/ 的補丁裡。

選點（lowest_spot）：
  候選＝高度圖每一格的中心（place_map_res_m＝5 mm）× yaws（夾取角度、＋90°；flange 只有夾取角度）。
  候選＝外框四角整個在內框裡、且離牆（與鄰件）留餘裕者；餘裕分級（DECISIONS #24(c)）：MARGIN_TIERS_M＝20 mm → 5 mm → 0 mm，每級第一個「最佳解下方是箱底」就採用；
  三級都沒有箱底空位、或根本沒有整件在內的點時，才放寬（第四級；M3a）（GOAL §2.4、DECISIONS 第 22 點 (b)：靠牆可以、越過牆頂一頭伸到牆外上空也可以）：
  逐位置判斷：該位置的外框在 x 軸不是兩頭都越出內框、y 軸也不是兩頭都越出內框（兩頭都越＝橫跨牆頂、只靠牆頂撐著，不准；外框比內框長不代表兩頭都越，要看這個位置），且外框中心（四角平均）在內框裡者也收。沒看過的格當成滿（箱沿高）。
  越牆者的承托高度（support_m）取外框下地圖最高點與牆頂高（rim_z − floor_z，靜態牆高）較高者（同 support_under）：牆區格（格心在牆內面外）的地圖值不可信，所以至少是牆頂高。
  分數（字典序）：⓪ 外框越出內框的最大量（每 SUP_Q_M 一級，整件在內＝0 級，越出越少越好；整件在內者的選位與放寬前逐格相同）
                 ① 外框下是箱底（≤ occ_h）者先，再比外框下最高點（每 SUP_Q_M 一級，越低越好）② 外框下看得到箱底（≤ occ_h）的比例（每 FLOOR_Q 一級，越高越好）
                 ③ 外框外一圈 RING_M 裡看到的鄰件比例（越高越好＝靠已放的件；牆與未見格不算，兩牆交會角落不再勝過開闊點，分 CONTACT_Q 一級）④ 手腕轉得少 ⑤ 離牆越遠越好（到 CLEAR_PREF_M 為止）。
放置高度（place_tcp_z）：零件底＝外框下最高點＋PLACE_ABOVE_M；TCP＝箱底＋那個高度＋吊掛（夾取時 TCP 離零件底）。
下放被擋（stall）：手在 STALL_S 內移動 < STALL_TOL_M、離目標高度還有 > ARRIVE_TOL_M、但 ≤ 零件高 → 就地張開（不是停止條件：照樣放開、離開）。
"""
import math
import numpy as np

BIN_WALL_M = 0.010      # 場景 lab_cell.bin_size.wall
MARGIN_TIERS_M = (0.020, 0.005, 0.0)   # DECISIONS #24(c)（Lin 2026-12-17）：目標箱分級離牆餘裕 20 mm → 5 mm → 0 mm（→ 再不行才單頭越牆，見 lowest_spot）；取代 R4 的 IN_MARGIN_M=0.0 無條件貼角。
                                       # 20 mm＝計畫外框比實際外框朝牆偏移 p90 6.6／max 24.0 mm（work/stage2-5/m3-prep-notes.md，落定 83 件蓋住 82 件）的實測誤差餘裕；餘裕同時用於鄰件（核膨脹 margin）。
CLEAR_PREF_M = 0.030    # 同 support、同鄰件接觸時，離牆越遠越好，量到 30 mm 為止（不再用「靠牆比例」排序，兩牆交會角落不再勝過開闊點）
CONTACT_Q = 0.05        # 排序時「外框外一圈有鄰件」比例分級
PLACE_ABOVE_M = 0.010   # 零件底在外框下最高點上方（派工建議值，量後再定）
SUP_Q_M = 0.005         # 排序時最高點分級
FLOOR_Q = 0.05          # 排序時看得到箱底比例分級
RING_M = 0.010          # 靠牆／靠件：外框外一圈的寬
STALL_S = 0.3
STALL_TOL_M = 0.003
ARRIVE_TOL_M = 0.004    # 同 live_pick 的 arrive(…, 0.004, …)


def geom_of(bmap):
    return dict(x0=bmap.x0, y0=bmap.y0, R=bmap.RES, nx=bmap.nx, ny=bmap.ny, floor_z=bmap.floor_z, rim_z=bmap.rim_z, occ_h=bmap.occ_h)


def geom_from_snapshot(g):
    return dict(x0=float(g[0]), y0=float(g[1]), R=float(g[2]), nx=int(g[3]), ny=int(g[4]), floor_z=float(g[5]), rim_z=float(g[6]), occ_h=float(g[8]))


def inner_box(geom, wall=BIN_WALL_M, margin=0.0):
    """可放的內框 (xlo, xhi, ylo, yhi)：箱子 bbox 扣牆厚、再扣餘量。"""
    x1 = geom["x0"] + geom["nx"] * geom["R"]; y1 = geom["y0"] + geom["ny"] * geom["R"]; d = wall + margin
    return (geom["x0"] + d, x1 - d, geom["y0"] + d, y1 - d)


def heights(top, geom):
    """離箱底高度（m）；沒看過的格（NaN）＝箱沿高（當成滿，不放上去）。"""
    return np.where(np.isfinite(top), np.maximum(top, 0.0), geom["rim_z"] - geom["floor_z"]).astype(np.float32)


def mark_unseen_placed(top, geom, outlines):
    """BasketMap 記住的已放件外框（add_outline）裡，高度圖一格 ≥ occ_h 都沒有＝那件放下後地圖還沒看到（放開後手不在高處、地圖不更新）。
    這些格（< occ_h 或 NaN 的）改成 NaN＝看不到＝滿，不讓「剛放的件在地圖上還是空地」被選成最低處（W1 GUI 161816 第 3 次：地圖 0 mm、真值 55 mm）。
    外框裡有任何一格 ≥ occ_h＝那件已被看到，照地圖（flange 盤面本來就低）。回傳 (新 top, 改了幾格)。"""
    if outlines is None or len(outlines) == 0:
        return top, 0
    t = np.array(top, dtype=float, copy=True); n = 0
    for o in outlines:
        m = poly_mask(geom, [[tuple(c) for c in o]])
        if not m.any() or float(np.nan_to_num(t[m], nan=0.0).max()) >= geom["occ_h"]:
            continue
        mm = m & ~(np.nan_to_num(t, nan=0.0) >= geom["occ_h"]); t[mm] = np.nan; n += int(mm.sum())
    return t, n


def poly_mask(geom, polys):
    """凸多邊形（世界 xy 角點）蓋到的格，同 BasketMap._px 的 (col=y, row=x) 慣例。"""
    import cv2
    m = np.zeros((geom["nx"], geom["ny"]), np.uint8)
    for poly in polys:
        pts = np.array([(int(round((p[1] - geom["y0"]) / geom["R"])), int(round((p[0] - geom["x0"]) / geom["R"]))) for p in poly], np.int32)
        cv2.fillConvexPoly(m, pts, 1)
    return m > 0


def _kernel(poly, R, half=0.25):
    """以 TCP＝(0,0) 畫的外框，放在 K×K 小格上（中心格＝TCP）。"""
    K = int(round(2 * half / R)) | 1; g = dict(x0=-(K // 2 + 0.5) * R, y0=-(K // 2 + 0.5) * R, R=R, nx=K, ny=K)
    return poly_mask(g, [poly]).astype(np.uint8)


def poly_margin(poly, box):
    """外框四角離內框最近的距離（m；負＝伸出內框）。"""
    P = np.asarray(poly, float); xlo, xhi, ylo, yhi = box
    return float(min((P[:, 0] - xlo).min(), (xhi - P[:, 0]).min(), (P[:, 1] - ylo).min(), (yhi - P[:, 1]).min()))


def lowest_spot(top, geom, poly_fn, yaws, yaw0=None, wall=BIN_WALL_M, margin=None, x_hi_fn=None):
    """poly_fn(xy, yaw) -> 外框四角（世界 xy；TCP 在 xy、閉合軸 yaw）。回傳 dict 或 None（沒有任何一個 yaw 有候選：每個位置都在某一軸兩頭都越出內框，或外框中心出內框，或被 x_hi_fn 排除）。
    margin_mm（離真內框 inner_box(geom, wall, 0) 最近的外框角距離）< 0＝這個選位越牆（外框一頭伸出內框）。
    x_hi_fn(yaw) -> TCP x 上界（spec03-003b：手不碰緊鄰的來源籃 xn 牆外面；None＝不限）。
    分級離牆餘裕（DECISIONS #24(c)）：margin=None 時依序跑四級——餘裕 MARGIN_TIERS_M＝0.020、0.005、0.0（整件在內且外框離真內框 ≥ 餘裕、與鄰件也隔 ≥ 餘裕），
    第四級＝餘裕 0.0＋單頭越牆（每軸最多一頭越牆，外框中心在內框內；GOAL §2.4、#22(b)）；第一個「最佳解下方是箱底（support_m ≤ occ_h）」的級別就採用；
    四級都沒有箱底空位才取 support 最低者（以 SUP_Q_M 分級，同分取較寬餘裕）。margin 給數字＝只跑那一級（含單頭越牆，舊行為）。回傳 margin_tier_mm（採用級的餘裕 mm）、tier（0～3）、tiers（各級試算摘要）。"""
    import time as _t
    t0 = _t.time()
    tiers = [(float(m), False) for m in MARGIN_TIERS_M] + [(0.0, True)] if margin is None else [(float(margin), True)]
    tried = []; chosen = None
    for ti, (mg, one_end_ok) in enumerate(tiers):
        r = _spot_tier(top, geom, poly_fn, yaws, yaw0, wall, mg, one_end_ok, x_hi_fn)
        if r is None:
            tried.append(dict(margin_mm=round(1000 * mg, 1), one_end=one_end_ok, n=0)); continue
        r["tier"] = ti
        floor_ok = r["support_m"] <= geom["occ_h"] + 1e-9
        tried.append(dict(margin_mm=round(1000 * mg, 1), one_end=one_end_ok, n=r["n_cand"], support_m=r["support_m"], floor=floor_ok))
        if floor_ok:
            chosen = r; break
        key = (round(r["support_m"] / SUP_Q_M), ti)                       # 都沒箱底空位：support 最低，同分取較寬餘裕（較前面的級）
        if chosen is None or key < chosen["_key"]:
            chosen = dict(r, _key=key)
    if chosen is None:
        return None
    chosen.pop("_key", None)
    return dict(chosen, tiers=tried, ms=round(1000 * (_t.time() - t0), 1))


def _spot_tier(top, geom, poly_fn, yaws, yaw0, wall, margin, one_end_ok, x_hi_fn):
    """lowest_spot 的一級：以 margin 為離牆（與鄰件）餘裕，one_end_ok＝這級才收單頭越牆者。回傳 dict 或 None（這級沒有候選）。"""
    import cv2
    R = geom["R"]; nx, ny = geom["nx"], geom["ny"]; box = inner_box(geom, wall, margin)
    h = heights(top, geom); fin = np.isfinite(top)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    xs = geom["x0"] + (ii + 0.5) * R; ys = geom["y0"] + (jj + 0.5) * R
    wl = inner_box(geom, wall, 0.0)                                         # 真正的牆內面
    obj = (fin & (h > geom["occ_h"]) & (xs >= wl[0]) & (xs <= wl[1]) & (ys >= wl[2]) & (ys <= wl[3])).astype(np.float32)   # 看到的鄰件（牆面格與未見格都不算；排序只比鄰件接觸，不比牆）
    floor = ((h <= geom["occ_h"]) & fin).astype(np.float32)
    yaw0 = yaws[0] if yaw0 is None else yaw0
    mc = int(round(margin / R)); best = None; n = 0; per_yaw = []
    for yaw in yaws:
        P0 = np.asarray(poly_fn((0.0, 0.0), yaw), float)
        ov = np.maximum.reduce([box[0] - (xs + P0[:, 0].min()), (xs + P0[:, 0].max()) - box[1], box[2] - (ys + P0[:, 1].min()), (ys + P0[:, 1].max()) - box[3]])   # 外框越出內框（含餘裕）的最大量（≤0＝整件在內）
        inside = ov <= 0
        if one_end_ok:
            both_x = (xs + P0[:, 0].min() < box[0]) & (xs + P0[:, 0].max() > box[1])   # 該位置 x 軸兩頭都越出內框＝橫跨牆頂（只靠牆頂撐著）
            both_y = (ys + P0[:, 1].min() < box[2]) & (ys + P0[:, 1].max() > box[3])   # 該位置 y 軸兩頭都越出內框
            one_end = ~both_x & ~both_y                                              # 逐位置：每軸最多一頭越牆
            ok = inside | (one_end & (xs + P0[:, 0].mean() >= box[0]) & (xs + P0[:, 0].mean() <= box[1]) & (ys + P0[:, 1].mean() >= box[2]) & (ys + P0[:, 1].mean() <= box[3]))
        else:
            ok = inside
        if x_hi_fn is not None:
            ok &= xs <= float(x_hi_fn(yaw))
        per_yaw.append(dict(yaw=round(float(yaw), 2), n=int(ok.sum())))
        if not ok.any():
            continue
        kp = _kernel(P0, R)
        if kp.sum() == 0:
            continue
        kpm = kp if mc <= 0 else (cv2.dilate(kp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mc + 1,) * 2)) > 0).astype(np.uint8)   # 餘裕也用在鄰件：外框外擴 margin 內不得有東西
        ring = (cv2.dilate(kp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(RING_M / R)) + 1,) * 2)) > 0) & (kp == 0)
        mx = cv2.dilate(h, kpm, borderType=cv2.BORDER_CONSTANT, borderValue=float(geom["rim_z"] - geom["floor_z"]))
        fl = cv2.filter2D(floor, -1, kpm.astype(np.float32) / float(kpm.sum()), borderType=cv2.BORDER_CONSTANT)
        if ring.any():                                                      # 外框外一圈裡看到的鄰件比例（牆、未見格都不算；地圖外補 0）
            ct = cv2.filter2D(obj, -1, ring.astype(np.float32) / float(ring.sum()), borderType=cv2.BORDER_CONSTANT)
        else:
            ct = np.zeros_like(h)
        clear = np.minimum.reduce([xs + P0[:, 0].min() - wl[0], wl[1] - (xs + P0[:, 0].max()), ys + P0[:, 1].min() - wl[2], wl[3] - (ys + P0[:, 1].max())])   # 外框離真內框最近的距離（負＝越牆）
        mx = np.where(inside, mx, np.maximum(mx, np.float32(geom["rim_z"] - geom["floor_z"])))   # 越牆者：承托取地圖最高點與牆頂高較高者（同 support_under）
        n += int(ok.sum())
        k1 = np.where(ok, np.round(mx / SUP_Q_M), np.inf); k2 = np.where(ok, -np.round(fl / FLOOR_Q), np.inf)
        k3 = np.where(ok, -np.round(ct / CONTACT_Q), np.inf); k5 = np.where(ok, -np.round(np.clip(clear, 0.0, CLEAR_PREF_M) / SUP_Q_M), np.inf)
        k0 = np.where(ok, np.ceil(np.maximum(ov, 0.0) / SUP_Q_M), np.inf)   # 越出量分級：整件在內＝0 級
        k1a = np.where(ok, (mx > geom["occ_h"]).astype(np.float32), np.inf)   # 先分「下方是箱底（≤ occ_h）」與否：同一個 5 mm 分級裡 12.2 mm 的疊放不得勝過 11.9 mm 的箱底
        flat = np.lexsort((k5.ravel(), k3.ravel(), k2.ravel(), k1.ravel(), k1a.ravel(), k0.ravel())); i, j = np.unravel_index(int(flat[0]), ok.shape)
        cand = (float(k0[i, j]), float(k1a[i, j]), float(k1[i, j]), float(k2[i, j]), float(k3[i, j]), abs(((yaw - yaw0) + 180.0) % 360.0 - 180.0), float(k5[i, j]))
        if best is None or cand < best[0]:
            xy = [round(float(xs[i, j]), 4), round(float(ys[i, j]), 4)]; poly = [list(map(float, c)) for c in poly_fn(xy, yaw)]
            best = (cand, dict(xy=xy, yaw_deg=round(float(yaw), 2), support_m=round(float(mx[i, j]), 4), floor_frac=round(float(fl[i, j]), 3), contact=round(float(ct[i, j]), 3),
                               poly=poly, margin_mm=round(1000 * poly_margin(poly, wl), 1), margin_tier_mm=round(1000 * margin, 1)))
    if best is None:
        return None
    return dict(best[1], n_cand=n, per_yaw=per_yaw, box=[round(v, 4) for v in box])


SPOT_ROUND_M = 1e-4     # lowest_spot 回傳 xy 取到小數 4 位（進位刻度 0.1 mm）→ 進位誤差最大 0.05 mm；容許取一個進位刻度 0.1 mm（只給 support_under 判越牆用，不是行為門檻）


def support_under(top, geom, poly):
    """外框下最高點（m，離箱底；沒看過＝箱沿高）與看過比例：下降前用最新地圖再算一次用。
    只計格心在真內框（inner_box(geom, BIN_WALL_M, 0)）內的格，牆面深度格不當成下方障礙（M3a，DECISIONS #24(c)；實跑 s1～s13 離牆 ≤5 mm 的 69 筆有 41 筆回地圖上限 86 mm＝牆面汙染）。
    外框越出內框（越牆）者至少回牆頂高（rim_z − floor_z）：牆區格的地圖值不可信，且零件底不會低於牆頂。
    越出量超過 SPOT_ROUND_M（0.1 mm）才算越牆：lowest_spot 回傳的 xy 取到小數 4 位（＝0.1 mm），整件在內的選位重算外框時
    可能因進位多出不到 0.1 mm；這 0.1 mm 來自座標進位，不是行為門檻。"""
    m = poly_mask(geom, [poly]); h = heights(top, geom)
    if not m.any():
        return 0.0, 0.0
    wl = inner_box(geom, BIN_WALL_M, 0.0)                                   # M3a：牆面深度格（格心在真內框外）的地圖值是牆面不是下方障礙（可到 rim_z−4 mm＝86 mm），不計入
    xs = geom["x0"] + (np.arange(geom["nx"]) + 0.5) * geom["R"]; ys = geom["y0"] + (np.arange(geom["ny"]) + 0.5) * geom["R"]
    mi = m & ((xs >= wl[0]) & (xs <= wl[1]))[:, None] & ((ys >= wl[2]) & (ys <= wl[3]))[None, :]
    if mi.any():
        m = mi                                                              # 外框完全壓在牆面格上（沒有格心在內框內的格）時才退回整個遮罩（保守）
    s = float(h[m].max())
    if poly_margin(poly, inner_box(geom, BIN_WALL_M, 0.0)) < -SPOT_ROUND_M:
        s = max(s, float(geom["rim_z"] - geom["floor_z"]))
    return s, float(np.isfinite(top[m]).mean())


def place_tcp_z(geom, support_m, hold_off, above=PLACE_ABOVE_M, fresh=None, last_fresh_m=None):
    """TCP 放置高度：零件底＝箱底＋外框下最高點＋above；TCP 在零件底上方 hold_off（夾取時 TCP 離零件底）。
    ISSUE-002c（Lin 11/26 Q2/Q9）：fresh=0（地圖這次放置還沒新鮮更新）→ support 不信當下地圖：取 max(當下, 最後新鮮量到的外框下高度)
    再加 STALE_MARGIN_M（最壞落差 above＋10 mm＝20 mm）。fresh=None（舊呼叫）或 ≥1 → 原公式。"""
    if fresh is not None and int(fresh) < 1:
        s_ = max(float(support_m), float(last_fresh_m) if last_fresh_m is not None else float(support_m))
        return geom["floor_z"] + s_ + above + STALE_MARGIN_M + hold_off
    return geom["floor_z"] + support_m + above + hold_off


STALE_MARGIN_M = 0.010  # ISSUE-002c：不新鮮地圖的保守裕度（Lin 11/26 Q9「採用推薦」）
TOUCH_LAG_M = 0.00618   # ISSUE-002c：觸底落後量門檻＝lag_threshold(同 run 105430 正常放置下降末段最大落後量 [6.17, 4.05, 6.18] mm)（tests/data/issue002c_k12_descent.json；test_placer 斷言相等）
CARRY_BIN_CLEAR_M = 0.010  # M3c：在目標箱上方平移時手上零件底離牆頂至少 10 mm
LIFT_M = 0.010          # ISSUE-002c：觸底後上抬（Lin 11/26 Q7「上抬 1 cm 再開」）


def lag_threshold(normal_max_lags):
    """觸底門檻（m）＝正常放置下降段（carry_to_place＋arrive）每段 TCP z − IK 目標 z 最大值的最大者：正常段從未超過。"""
    return float(max(normal_max_lags))


def touchdown(tcp_z, tgt_z, thr=TOUCH_LAG_M):
    """放置下降中 TCP 落後 IK 目標（tcp_z − tgt_z）超過門檻＝零件已觸底（只用追蹤量，D5）。回傳 dict 或 None。"""
    lag = float(tcp_z) - float(tgt_z)
    return dict(lag_mm=round(1000 * lag, 2), thr_mm=round(1000 * thr, 2)) if lag > thr else None


def release_after_touchdown(tcp_xyz, lift=LIFT_M):
    """觸底後的指令序：停止下降 → 從觸底時 TCP 上抬 lift → 開爪（順序即執行序）。"""
    x, y, z = (float(v) for v in tcp_xyz)
    return [("stop",), ("lift", [x, y, z + lift]), ("open",)]


# M3c（DECISIONS #24(c)）：觸底判法改看「TCP 沒照正常跟隨走」而不是「落後量 > 固定門檻」。
# 舊判法（TOUCH_LAG_M 6.18 mm）把「下降加速時 TCP 本來就落後目標」當成接觸：smoke 20261218-075617（run_20261218_075629）24 次放手 20 次在計畫放手高度上方
# 約 25 mm（最高 143 mm）誤觸發。正常下降落後量 ≈ 速度 × 15 ms ＋ 加速項（高速段可到 9–10 mm），6.25–9.2 mm 的「超標」全是正常跟隨。
# 新判法：用自由下降（無接觸）的跟隨模型預測這一幀 TCP 該下降多少，實際下降比預測少 > TOUCH_RESID_M ＝ TCP 被擋住（零件頂到東西）。
#   tcp[n] − tcp[n−1] ＝ a·(tgt[n] − tcp[n−1]) ＋ b·(tgt[n−1] − tcp[n−1]) ＋ c·(tgt[n−2] − tcp[n−1])
#   係數 FOLLOW_ABC 由 run_20261218_075629 的 6 段垂直自由下降（carry_to_pre_place，無接觸；28 幀）最小平方擬合：RMS 0.77 mm、最大 2.3 mm。
#   重播 run_20261218_075629 放置下降（carry_to_place）：自由幀殘差 −1.0 … ＋0.9 mm（k18 −7.9 為該段向上，不在判定範圍）；真接觸幀 k14 ＋7.8、k26 ＋12.8 mm；
#   舊 fixture k12（tests/data/issue002c_k12_descent.json）真接觸第一幀 ＋7.7 mm（與舊判法同一幀）。門檻 4 mm 落在自由最大（2.3；他場 pre_place 3.3）與接觸最小（6.6）之間。
#   殘差與高度無關，所以不另設「離計畫放手高度多近才判」的窗：提早頂到障礙（地圖沒看到的下方零件）一樣抓得到。
FOLLOW_ABC = (0.5415, 0.8819, -0.0626)
TOUCH_RESID_M = 0.004
TOUCH_MIN_FRAMES = 3   # armed 腿開頭的換腿暫態（前一腿高速飛行尾段 TCP 還有 10–30 mm 落後；k11 第 2 幀殘差 ＋4.4 mm 誤判）不判：armed 後至少 3 幀（殘差用到的 3 個目標高都在 armed 腿內）（tgt_hist 只含 armed 腿內的幀）才開始判


def follow_residual(tcp_zs, tgt_zs, abc=FOLLOW_ABC):
    """最後一幀 TCP 實際下降量與自由跟隨模型預測的差（m，正＝實際比預測少下降／被擋住）。tcp_zs／tgt_zs 各自最新在後、至少 3 筆（取最後 3 筆）；
    只在下降腿（live_pick 只在最後一段 carry_to_place 餵）用：接觸後 carrot 會停（scale 0）、目標不再往下，但 TCP 仍被擋住，殘差仍為正，所以不要求這一幀目標還在下降。"""
    if len(tcp_zs) < 3 or len(tgt_zs) < 3:
        return None
    t0, t1, t2 = (float(v) for v in tgt_zs[-1:-4:-1])          # tgt[n], tgt[n−1], tgt[n−2]
    c1, c0 = float(tcp_zs[-1]), float(tcp_zs[-2])
    a, b, c = abc
    pred = a * (t0 - c0) + b * (t1 - c0) + c * (t2 - c0)
    return (c1 - c0) - pred


def touchdown_resid(tcp_zs, tgt_zs, thr=TOUCH_RESID_M):
    """M3c 觸底：下降腿上 TCP 比自由跟隨預測少下降超過 thr。回傳 dict（resid_mm、thr_mm、lag_mm 供紀錄）或 None。"""
    r = follow_residual(tcp_zs, tgt_zs)
    if r is None or r <= thr:
        return None
    return dict(resid_mm=round(1000 * r, 2), thr_mm=round(1000 * thr, 2), lag_mm=round(1000 * (float(tcp_zs[-1]) - float(tgt_zs[-1])), 2))


def carry_clear_z(geom, hold_off, margin=CARRY_BIN_CLEAR_M):
    """M3c：在目標箱上方平移（改選位置）時 TCP 至少要多高，手上零件底才高於箱牆頂 margin（預設 10 mm）：牆頂 ＋ hold_off（TCP 到零件底）＋ margin。"""
    return float(geom["rim_z"]) + float(hold_off) + float(margin)


def descent_watch(hist, z_target, part_h, tgt_z=None, armed=False, thr=TOUCH_LAG_M, tgt_hist=None, resid_thr=TOUCH_RESID_M):
    """放置下降每幀檢查（live_pick 與離線重播同用）。hist 同 stall()。
    tgt_hist（armed 腿內每幀的 IK 目標 z，最新在後，最後一筆與 hist[-1] 同幀；少於 TOUCH_MIN_FRAMES 筆不判）有給 → M3c 判法：armed（只有最後一段 carry_to_place 下降腿）且 TCP 比自由跟隨預測少下降 > resid_thr → place_touchdown；
    平移（改選位置）等沒有 armed 的腿不判。沒給 tgt_hist → 舊判法（落後量 > thr；只剩舊單測與離線重播用）。
    都沒觸發 → 原 stall()（STALL_S 0.3 s 後備，不改）。"""
    if armed and hist:
        td_ = None
        if tgt_hist is not None:
            td_ = None if len(tgt_hist) < TOUCH_MIN_FRAMES else touchdown_resid([h[3] for h in hist[-3:]], list(tgt_hist)[-3:], resid_thr)
        elif tgt_z is not None:
            td_ = touchdown(hist[-1][3], tgt_z, thr)
        if td_ is not None:
            t1, x1, y1, z1 = hist[-1]
            return dict(td_, kind="place_touchdown", t=t1, tcp=[x1, y1, z1])
    st_ = stall(hist, z_target, part_h)
    return None if st_ is None else dict(st_, kind="place_stall")


def stall(hist, z_target, part_h, window=STALL_S, tol=STALL_TOL_M, arrive_tol=ARRIVE_TOL_M):
    """hist＝[(sim_s, x, y, z), ...]（TCP，最新在後）。手停住 ≥ window 秒（這段內離最新點最遠 < tol）、還沒到（z − 目標 > arrive_tol）、
    且離目標 ≤ part_h → 回傳 dict（就地張開用）；否則 None。"""
    if len(hist) < 2:
        return None
    t1, x1, y1, z1 = hist[-1]
    if t1 - hist[0][0] < window:
        return None
    dz = z1 - z_target
    if dz <= arrive_tol or dz > part_h:
        return None
    seg = [h for h in hist if h[0] >= t1 - window]
    far = max(math.dist(h[1:4], (x1, y1, z1)) for h in seg)
    if far >= tol:
        return None
    return dict(above_target_mm=round(1000 * dz, 1), still_s=round(t1 - seg[0][0], 3), moved_mm=round(1000 * far, 2), part_h_mm=round(1000 * part_h, 1))
