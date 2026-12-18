"""lab/pose_from_cloud.py -- task-09（執行官 bc230ad0，2026-11-15）：純點雲估姿態與尺寸（Lin 11/15 D5 裁決：
「我們必須作到我們出去的系統可以直接利用深度相機來得到這些尺寸外型……cad的資料不應該在日後的計算上出現」）。
輸入只有：view A 一個偵測的遮罩點雲（世界座標，features/camera/geometry.py 換算）、YOLO 類別、相機位置、籃底高度。
**本檔沒有任何零件尺寸常數**；只有感測／幾何的通用門檻（列在下面），尺寸全部從點雲量。測試中，sort() 不呼叫本檔。只限模擬內。

通用門檻（不是零件尺寸）：
  PLANE_TOL 1.5 mm   RANSAC 平面內距離（深度雜訊等級）
  OFF_M     8 mm     離平面多遠算「不在板上」【注意：這個值是在知道板厚約 6 mm 的情況下選的，照實標出】
  CYL_NT    0.12     圓柱面：法向和軸的 |cos| < 0.12（約 83°–97°）
  AX_REL    45°      判斷平面和圓柱軸是否符合類別預期（預期 0° 或 90°，取中間）
類別只用來決定「管軸和板的關係」（flange／end：管軸 ⟂ 板；mid：管軸在板面內）——這是 YOLO 類別給的拓撲，不是尺寸。

步驟：
  1. 最大平面（RANSAC）→ 法向 n 朝相機；平面前方（相機側）離面點多 → 管在相機側。
  2. 每點法向（k 近鄰 PCA）→ 用點對的法向外積做 RANSAC 找圓柱軸 a、圓柱面點。
  3. 一致性：flange／end 預期 a ∥ n，mid 預期 a ⟂ n。不符合 → 找到的平面不是板（多半是側躺件的頂面），改用「圓柱座標系」。
  4. 量尺寸：盤徑（盤外緣擬圓）、管外徑／內徑（管口那圈的半徑分布、或圓柱截面擬圓）、管長（管口離板面的距離；
     管在板後面看不到時，用「零件靠在籃底」推：板面到籃底沿管軸的距離＝總高）、板長／板寬（板上點的範圍）。
  5. 管心＝管軸上、管段中點（量到的）；板外面的中心（盤水平時看得到）＝ origin_face。
輸出 dict：ok、frame（plane／cylinder）、R（prim 軸：flange／end 的 z＝管軸從板指向管；mid 的 y＝管軸、z＝從板指向管）、
  tube_axis、tube_center、origin_face（看得到時）、tilt_deg、plate_on_top、meas（量到的尺寸，公尺，附 how）、flags。
    python3 lab/pose_from_cloud.py --selftest
"""
import math, sys
import numpy as np

PLANE_TOL = 0.0015
OFF_M = 0.008
CYL_NT = 0.12
AX_REL = 45.0
MID_BACK_MIN = 40               # runB1:FB2-1（FB2-2 共用）：倒扣 mid 板後面露出的管壁點至少幾點才擬截面圓（點數門檻，不是尺寸）
MID_TUBE_R_REL = (0.25, 1.0)    # runB1:FB2-1（FB2-2 共用）：露出管壁擬圓半徑／同件量到的板寬 的合理範圍（無因次比，擋掉別件點或雜點擬出的圓）
MID_INVERT_TILT = 135.0         # runB1:FB2-1（FB2-2 共用）：倒扣 bracket_mid＝傾角 > 135°（同 cloud_grasp._mode_order 的「板在上且 >135 → B 優先」；側立 ~90° 不走 FB2）
MID_BACK_INL_MIN = 0.6          # M2a-pose：板後露出管壁點中落在截面圓上的比例 ≥ 此值，才信「管軸 ∥ 板短軸、管心在圓心」（無因次；擋雜點擬出的圓）
MID_AXIS_VETO_DEG = 30.0        # M2a-pose：截面圓成立時，量到的圓柱軸與板短軸夾角超過此度數＝假圓柱軸（度，同 AX_REL 的通用角度門檻性質）
MID_RATIO_OK = (0.3, 3.0)       # runB1:FB2-2：同籃「管高／板寬」比的合理範圍（無因次）
FLANGE_WALL_MIN = 5             # runB1:FB3-AC：倒扣／斜躺 flange 板後面露出的管外壁點至少幾點才算量到管外徑（點數門檻，不是尺寸）
FLANGE_WALL_BAND = 0.0015       # runB1:FB3-AC：管外壁點離管軸距離的群聚帶寬（＝PLANE_TOL，深度雜訊等級）
FLANGE_BORE_CLR = 0.002         # runB1:FB3-AC：比孔緣半徑再遠這麼多才算管外壁（排除孔內壁點；深度雜訊等級）
FLANGE_RIM_MIN = 5              # runB1:FB4-depth：盤緣側面點至少幾點才量板厚（點數門檻）


def _clean(pts, floor_z):
    P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]; P = P[P[:, 2] > floor_z + 0.002]
    if len(P):
        med = np.median(P, 0); P = P[np.linalg.norm(P - med, axis=1) < 0.15]
    return P


def _ransac_plane(P, iters=400, tol=PLANE_TOL, seed=0):
    rng = np.random.default_rng(seed); n_best, best = -1, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nv = np.cross(b - a, c - a); L = np.linalg.norm(nv)
        if L < 1e-9:
            continue
        nv /= L; k = int((np.abs((P - a) @ nv) < tol).sum())
        if k > n_best:
            n_best, best = k, (nv, a)
    if best is None:
        return None
    nv, a = best; Q = P[np.abs((P - a) @ nv) < 2 * tol]; c0 = Q.mean(0)
    nv = np.linalg.svd(Q - c0, full_matrices=False)[2][2]
    return nv, c0


def _normals(P, k=12):
    """每點法向（k 近鄰 PCA，暴力分塊）"""
    N = np.empty_like(P)
    for s in range(0, len(P), 300):
        D = ((P[s:s + 300, None, :] - P[None, :, :]) ** 2).sum(2); idx = np.argpartition(D, k, axis=1)[:, :k]
        for i, row in enumerate(idx):
            Q = P[row] - P[row].mean(0); N[s + i] = np.linalg.svd(Q, full_matrices=False)[2][2]
    return N


def _ransac_circle(xy, tol=0.0015, iters=300, seed=2):
    """截面擬圓（RANSAC，三點定圓）：圓柱面點裡混進來的板面點不會把圓拉偏"""
    rng = np.random.default_rng(seed); best, nb = None, -1
    for _ in range(iters):
        p = xy[rng.choice(len(xy), 3, replace=False)]
        try:
            c, r = _circle(p)
        except Exception:
            continue
        if not (0.005 < r < 0.15):
            continue
        k = int((np.abs(np.hypot(*(xy - c).T) - r) < tol).sum())
        if k > nb:
            nb, best = k, (c, r)
    if best is None:
        return _circle(xy) + (len(xy),)
    c, r = best; m = np.abs(np.hypot(*(xy - c).T) - r) < 2 * tol
    c, r = _circle(xy[m]); return c, r, int(m.sum())


def _ransac_axis(N, iters=300, seed=1):
    rng = np.random.default_rng(seed); best, nb = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(N), 2, replace=False); a = np.cross(N[i], N[j]); L = np.linalg.norm(a)
        if L < 0.5:                                           # 兩個法向太接近平行（同一平面）不能定軸
            continue
        a /= L; k = int((np.abs(N @ a) < CYL_NT).sum())
        if k > nb:
            nb, best = k, a
    if best is None:
        return None, 0
    inl = np.abs(N @ best) < CYL_NT                            # 用內點的法向重估軸：法向矩陣最小特徵向量
    if inl.sum() >= 10:
        w, v = np.linalg.eigh(N[inl].T @ N[inl]); best = v[:, 0]
    return best, int((np.abs(N @ best) < CYL_NT).sum())


def _circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]; b = (xy ** 2).sum(1); s, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([s[0], s[1]]), math.sqrt(max(1e-12, s[2] + s[0] ** 2 + s[1] ** 2))


AMBIG_LO, AMBIG_HI = 30.0, 60.0                                   # W10：圓柱軸和平面法向夾角落在這裡＝兩種假設之間（模糊），要第二個證據


def top_ring(P, band=0.008, tol=0.002):
    """W10 第二個證據：俯視最高那一層（頂面往下 band）裡有沒有「中空的圓環」（管口朝上）。只用點雲，不用 CAD。
    做法：最高層的點投影到 xy，RANSAC 擬圓；看擬到的圓（1）圓周上有點的角度 ≥180°、（2）圓心附近（<0.6 r）的最高層點 ≤5%（中空）、（3）圓上點 ≥20。
    回傳 dict(found, r_mm, center, cover_deg, hollow_frac, n_ring, n_top)。半徑只要求 5–80 mm（夾爪尺度的通用範圍，不是零件尺寸）。"""
    P = np.asarray(P, float)
    if len(P) < 30:
        return dict(found=False, why="few points")
    top = float(np.percentile(P[:, 2], 99.5)); T = P[P[:, 2] >= top - band]
    if len(T) < 30:
        return dict(found=False, why="few top points", n_top=int(len(T)))
    cc, r, n_in = _ransac_circle(T[:, :2], tol=tol)
    dxy = T[:, :2] - cc; rr = np.hypot(*dxy.T); on = np.abs(rr - r) < 2 * tol
    ang = np.degrees(np.arctan2(dxy[on, 1], dxy[on, 0])); cover = 10.0 * len(set(((ang + 180.0) // 10).astype(int).tolist()))
    hollow = float((rr < 0.6 * r).sum()) / max(1, len(T)); ring_frac = float(on.sum()) / max(1, len(T))
    # （4）最高層的點大多在圓上（管口朝上時頂層主要就是那一圈；板平放時圓只是板面上隨便一圈）
    found = bool(0.005 <= r <= 0.08 and cover >= 180.0 and hollow <= 0.05 and on.sum() >= 20 and ring_frac >= 0.3)
    return dict(found=found, r_mm=round(1000 * r, 1), center=[round(float(v), 4) for v in cc], cover_deg=cover, hollow_frac=round(hollow, 3),
                ring_frac=round(ring_frac, 3), n_ring=int(on.sum()), n_top=int(len(T)))


def _rim_circle(uv, bins=36):
    """盤外緣：每格取離圓心最遠的平面點，擬圓。R09 C-est：最後一輪改用 RANSAC 擬圓（_ransac_circle，1.5 mm）——被擋住的那幾格
    「最遠點」其實在盤面內，最小平方會把圓心拉過去（task-09 12 件 flange 的孔心橫向誤差 p90 3.1 → 1.0 mm，R09/cest_probe.txt）"""
    c = uv.mean(0); r_ = float("nan")
    for it in range(2):
        d = uv - c; ang = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(d[:, 0], d[:, 1])
        b = ((ang + math.pi) / (2 * math.pi) * bins).astype(int) % bins
        rim = [uv[b == k][r[b == k].argmax()] for k in range(bins) if (b == k).sum() >= 3]
        if len(rim) < 6:
            return c, float("nan"), len(rim)
        if it == 0:
            c, r_ = _circle(np.array(rim))
        else:
            c, r_, _ = _ransac_circle(np.array(rim), tol=0.0015)
    return c, r_, len(rim)


def _basis(n):
    e_a = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e_a) < 1e-6:
        e_a = np.array([1.0, 0.0, 0.0])
    e_a /= np.linalg.norm(e_a); return e_a, np.cross(n, e_a)


def _frame(z, y_hint=None, x_hint=None):
    z = z / np.linalg.norm(z)
    if y_hint is not None:
        y = y_hint - z * (y_hint @ z)
        if np.linalg.norm(y) > 1e-6:
            y /= np.linalg.norm(y); return np.c_[np.cross(y, z), y, z]
    x = (x_hint if x_hint is not None else np.array([1.0, 0, 0])) - z * ((x_hint if x_hint is not None else np.array([1.0, 0, 0])) @ z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x /= np.linalg.norm(x); return np.c_[x, np.cross(z, x), z]


def _len_to_floor(p, d, floor_z):
    """從點 p 沿 d 走到籃底平面的距離（d 要朝下；否則 None）"""
    if d[2] > -0.2:
        return None
    return float((p[2] - floor_z) / (-d[2]))


def _mid_back_tube(P, c0, n, e1, off, plate_wid):
    """runB1:FB2-1／FB2-2（倒扣 bracket_mid）：板後面（−法向側）露出的管壁點，在「板長軸 × 法向」平面上 RANSAC 擬截面圓。
    回 (沿板長軸座標, 沿法向座標, 半徑, 圓上點數) 或 None。合理性只用同件點雲量到的板寬做比例檢查（半徑 MID_TUBE_R_REL 倍板寬內、
    圓心在板後面），不用任何零件尺寸。內外壁同心，混到內壁只影響半徑、不影響圓心。"""
    B = P[off < -OFF_M]
    if len(B) < MID_BACK_MIN or plate_wid is None or plate_wid <= 0:
        return None
    cc, r, n_c = _ransac_circle(np.c_[(B - c0) @ e1, (B - c0) @ n])
    lo, hi = MID_TUBE_R_REL
    if n_c < MID_BACK_MIN or not (lo * plate_wid <= r <= hi * plate_wid) or cc[1] >= 0:
        return None
    return float(cc[0]), float(cc[1]), float(r), int(n_c)


def _mid_back_inlier_ratio(P, c0, n, e1, off, back, tol=0.0015):
    """M2a-pose：_mid_back_tube 的圓有多少比例的板後點落在圓上（≥ MID_BACK_INL_MIN 才算截面圓夠乾淨）。純點雲。"""
    B = P[off < -OFF_M]
    if back is None or len(B) == 0:
        return 0.0
    xy = np.c_[(B - c0) @ e1, (B - c0) @ n]
    return float((np.abs(np.hypot(xy[:, 0] - back[0], xy[:, 1] - back[1]) - back[2]) < 2 * tol).sum()) / float(len(B))


def _flange_tube_wall(P, face_c, d, rb, rp, h):
    """runB1:FB3-AC（flange，板在相機側、管在板後面）：板後面露出的管外壁點 → 管外半徑。只用這件的點與同件量到的孔徑／盤徑／管長：
    候選＝沿管軸在板後 (OFF_M, h] 內、離管軸 (孔緣 + FLANGE_BORE_CLR, 0.9 盤徑) 的點；取最多點的 ±FLANGE_WALL_BAND 群聚，
    至少 FLANGE_WALL_MIN 點才算量到。回 (半徑, 點數) 或 None。"""
    if rb is None or not np.isfinite(rp) or h is None:
        return None
    ax = (P - face_c) @ d; rr = np.linalg.norm(np.cross(P - face_c, d), axis=1)
    m = (ax > OFF_M) & (ax <= h) & (rr > rb + FLANGE_BORE_CLR) & (rr < 0.9 * rp)
    if m.sum() < FLANGE_WALL_MIN:
        return None
    r = np.sort(rr[m]); cnt = np.searchsorted(r, r + 2 * FLANGE_WALL_BAND, side="right") - np.arange(len(r)); i = int(cnt.argmax())
    if cnt[i] < FLANGE_WALL_MIN:
        return None
    return float(np.median(r[i:i + cnt[i]])), int(cnt[i])


def _flange_plate_t(P, face_c, d, rp):
    """runB1:FB4-depth：板厚＝盤緣側面點（離管軸 > 0.85 盤徑、板外面往管側 (2·PLANE_TOL, OFF_M) 內）沿管軸的 p95。
    點不夠回 (OFF_M, how)：本檔把「離板面 OFF_M 以內」都當板上點，板厚的上限就是 OFF_M。"""
    ax = (P - face_c) @ d; rr = np.linalg.norm(np.cross(P - face_c, d), axis=1)
    m = (rr > 0.85 * rp) & (ax > 2 * PLANE_TOL) & (ax < OFF_M)
    if m.sum() >= FLANGE_RIM_MIN:
        return float(np.percentile(ax[m], 95)), "盤緣側面點沿管軸 p95"
    return OFF_M, "盤緣側面看不到：取板面分離門檻 OFF_M（板厚上限）"


def _flange_centroid(face_c, d, rp, rb, ro, h, tp):
    """runB1:FB4-depth：整顆 flange 的 3D 型心（世界座標）。實心模型全由點雲量到的尺寸組成（零 CAD）：
    盤＝外半徑 rp、孔半徑 rb、厚 tp 的圓環板；管＝外半徑 ro、孔半徑 rb、長 h − tp 的圓管；型心在管軸上，離板外面
    (V盤·tp/2 + V管·(tp + (h−tp)/2)) / (V盤 + V管)。任一尺寸量不到回 None。"""
    if None in (rp, rb, ro, h, tp) or not all(np.isfinite([rp, rb, ro, h, tp])) or not (rp > rb and ro > rb and h > tp > 0):
        return None
    vp = (rp * rp - rb * rb) * tp; vt = (ro * ro - rb * rb) * (h - tp)
    zc = (vp * tp / 2 + vt * (tp + (h - tp) / 2)) / (vp + vt)
    return np.asarray(face_c, float) + np.asarray(d, float) * zc


def _mid_ratio(e):
    """runB1:FB2-2：一件 bracket_mid 估計結果的「管高／板寬」無因次比＝管外徑 ÷ 沿管軸方向的件長（板寬＝管長方向的範圍）。
    只用管面向相機（tube_front）或側躺圓柱座標系量到的管徑；量不到回 None。"""
    if not e or not e.get("ok") or e.get("cls") != "bracket_mid":
        return None
    m = e.get("meas") or {}; r = m.get("tube_r_out"); w = m.get("plate_wid") if e.get("frame") == "plane" else m.get("tube_len")
    if r is None or w is None or not (e.get("tube_front") or e.get("frame") == "cylinder") or w[0] <= 0:
        return None
    q = 2.0 * float(r[0]) / float(w[0])
    return q if MID_RATIO_OK[0] < q < MID_RATIO_OK[1] else None


MID_SYM_BIN = 0.003             # runB1:FB2-2：板沿長軸對稱檢核的格寬（＝深度雜訊等級的 2 倍，量測解析度，不是零件尺寸）
MID_SYM_MIN = 0.80              # runB1:FB2-2：鏡射重疊比 ≥ 此值才算板點沿長軸對稱（無因次）
MID_NORMAL_TOL_DEG = 3.0        # runB1:FB2-2：RANSAC 法向與板點 SVD 法向夾角超過此值＝法向不可靠（度）


def _mid_plate_symmetry(s1, lo1, hi1):
    """runB1:FB2-2（純）：倒扣底板全被遮擋（看不到板後管壁）時，板中心沿長軸只剩可見板點 p1–p99 中點可用 → 檢核它：
    把板點沿長軸分格，以該中點鏡射，回「鏡射後仍有點的格數／有點的格數」（1＝完全對稱；半截遮罩時偏低）。"""
    s1 = np.asarray(s1, float)
    if len(s1) < 30 or hi1 - lo1 <= 2 * MID_SYM_BIN:
        return 0.0
    nb = int(math.ceil((hi1 - lo1) / MID_SYM_BIN)) + 1
    idx = np.floor((s1 - lo1) / MID_SYM_BIN).astype(int); idx = idx[(idx >= 0) & (idx < nb)]
    occ = np.zeros(nb, bool); occ[idx] = True; cells = np.flatnonzero(occ)
    if len(cells) == 0:
        return 0.0
    return float(occ[nb - 1 - cells].sum()) / float(len(cells))      # 以 [lo1, hi1] 中點鏡射：格 i ↔ 格 nb−1−i


def _plate_normal_check(Q, n):
    """runB1:FB2-2（純）：板點（同一平面的 inliers）SVD 最小奇異向量 vs 給定法向。回 (夾角度, 與 n 同側的 SVD 法向)。"""
    Qc = np.asarray(Q, float) - np.mean(Q, 0); nv = np.linalg.svd(Qc, full_matrices=False)[2][-1]
    if nv @ n < 0:
        nv = -nv
    return math.degrees(math.acos(min(1.0, float(nv @ n)))), nv


def _mid_peer_ratio(peer_pts, cam_pos, floor_z, max_try=6, enough=3):
    """runB1:FB2-2：同一次規劃裡同籃其他 bracket_mid 的點雲 → 各自 estimate → _mid_ratio 的中位數；都量不到回 None（無狀態，每次重算）。
    計算量：一件 estimate 約 70 ms → 最多試 max_try 件、量到 enough 件就停。"""
    qs = []; n_try = 0
    for p in peer_pts:
        if p is None or len(p) < 150:
            continue
        if n_try >= max_try or len(qs) >= enough:
            break
        n_try += 1; q = _mid_ratio(estimate("bracket_mid", p, cam_pos, floor_z))
        if q is not None:
            qs.append(q)
    return float(np.median(qs)) if qs else None

PLATE_SLICE_M = 0.005           # M2b：由上往下切片的厚度（取樣解析度，不是零件尺寸）
PLATE_NARROW_REL = 0.5          # M2b：切片沿管軸的寬 < 整件沿管軸總寬 × 此比例，才算「只有板」的切片（無因次）
PLATE_MIN_PTS = 8               # M2b：一片至少幾點才算數（點數門檻，濾雜點）


def plate_end_measure(P, R, tube_c, floor_z, meas=None):
    """M2b（只加輸出、不動既有估計）：bracket_end 管軸近水平（立板）時，從點雲量板厚與板尾頂高。零 CAD、零尺寸常數。
    由上（z 最高）往下每 PLATE_SLICE_M 切一片，只要該片沿管軸 d 的寬（p2–p98）< 整件沿 d 總寬（p1–p99）× PLATE_NARROW_REL 就屬「只有板」的切片（管一出現，寬度就跳上去）；
    連續的窄切片點合起來＝板尾（板伸出管頂之上的部分）。回 dict：
      t（板厚＝板尾點沿 d 的 p2–p98）、top_z（板尾頂高 p99.5）、only_h（板尾連續窄切片的高度）、n、
      c_xy（板尾中心的水平座標：沿 d 的 p2–p98 中點、沿板寬方向 p1–p99 中點）、wid（板尾沿板寬 p1–p99）、
      tube_top_z（板尾之下、管那一段的頂高 p99.5；量不到＝None）。量不到（沒有窄切片）回 None。"""
    P = np.asarray(P, float)
    if len(P) < 100:
        return None
    d = np.asarray(R, float)[:, 2]; dh = np.array([d[0], d[1], 0.0])
    if np.linalg.norm(dh) < 1e-6:
        return None
    s = (P - tube_c) @ d; ext = float(np.percentile(s, 99) - np.percentile(s, 1))
    if ext < 0.01:
        return None
    zmax = float(np.percentile(P[:, 2], 99.5)); keep = np.zeros(len(P), bool); only_h = 0.0; k = 0; low_z = None
    while k < 40:
        hi = zmax - k * PLATE_SLICE_M; lo = hi - PLATE_SLICE_M
        m = (P[:, 2] <= hi + 1e-9) & (P[:, 2] > lo)
        k += 1
        if m.sum() < PLATE_MIN_PTS:
            if keep.any():
                break
            continue
        e_ = float(np.percentile(s[m], 98) - np.percentile(s[m], 2))
        if e_ >= PLATE_NARROW_REL * ext:
            break
        keep |= m; low_z = lo
    if keep.sum() < 3 * PLATE_MIN_PTS:
        return None
    Q = P[keep]; sq = s[keep]; c_h = dh / np.linalg.norm(dh); w_h = np.array([-c_h[1], c_h[0], 0.0])
    s_lo, s_hi = np.percentile(sq, [2, 98]); wq = (Q - tube_c) @ w_h; w_lo, w_hi = np.percentile(wq, [1, 99])
    base = np.asarray(tube_c, float) + d * 0.5 * (s_lo + s_hi) + w_h * 0.5 * (w_lo + w_hi)
    c_xy = base[:2]
    rest = P[(~keep) & (P[:, 2] <= low_z) & (s > float(np.percentile(sq, 98)) + 0.004)]
    tube_top = float(np.percentile(rest[:, 2], 99.5)) if len(rest) >= 30 else None
    return dict(t=float(s_hi - s_lo), top_z=float(np.percentile(Q[:, 2], 99.5)), only_h=float(zmax - low_z), n=int(keep.sum()), c_xy=[float(c_xy[0]), float(c_xy[1])],
                wid=float(w_hi - w_lo), tube_top_z=tube_top, d_z=float(d[2]))


def estimate(cls, pts, cam_pos, floor_z=0.6047, seed=0, mid_ratio=None):
    """mid_ratio（runB1:FB2-2）：同籃其他 bracket_mid 實測的管高／板寬比（float），或回傳它的無參數函式（要用時才算）；None＝冷啟動。"""
    out = dict(ok=False, cls=cls, flags=[], diag={}, meas={})
    if cls == "flange_round":
        out["centroid"] = None                                              # runB1:FB4-depth：整件 3D 型心（量不到＝None）
    if cls not in ("flange_round", "bracket_mid", "bracket_end"):
        out["flags"].append("unknown_class"); return out
    P = _clean(pts, floor_z); out["diag"]["n"] = int(len(P))
    if len(P) < 150:
        out["flags"].append("few_points"); return out
    cam = np.asarray(cam_pos, float); rng = np.random.default_rng(seed)
    Ps = P if len(P) <= 1200 else P[rng.choice(len(P), 1200, replace=False)]
    pl = _ransac_plane(Ps, seed=seed)
    if pl is None:
        out["flags"].append("no_plane"); return out
    n, c0 = pl
    if n @ (cam - c0) < 0:
        n = -n
    off = (P - c0) @ n; inl = np.abs(off) < 2 * PLANE_TOL
    n_front = int((off > OFF_M).sum()); n_back = int((off < -OFF_M).sum()); tube_front = n_front > max(30, n_back)
    # 圓柱軸（法向 RANSAC）
    Ns = _normals(Ps)
    cyl_cand = np.abs(Ns @ n) < 0.9                             # 和最大平面平行的面（板面、管口那圈）不參與找圓柱軸
    a_cyl, n_cyl = _ransac_axis(Ns[cyl_cand], seed=seed + 1) if cyl_cand.sum() >= 30 else (None, 0)
    rel = None if a_cyl is None else math.degrees(math.acos(min(1.0, abs(float(a_cyl @ n)))))
    out["diag"].update(n_plane=int(inl.sum()), n_front=n_front, n_back=n_back, n_cyl=n_cyl, axis_vs_plane_deg=None if rel is None else round(rel, 1))
    expect_parallel = cls in ("flange_round", "bracket_end")
    use_cyl = a_cyl is not None and n_cyl >= 80 and ((expect_parallel and rel > AX_REL) or ((not expect_parallel) and rel < AX_REL))
    out["frame"] = "cylinder" if use_cyl else "plane"
    meas = out["meas"]; origin_face = None
    if not use_cyl:
        if n_front <= 30 and n_back <= 30:
            out["flags"].append("side_by_default")
        d = n if tube_front else -n
        e_a, e_b = _basis(n); Q = P[inl]; uv = np.c_[(Q - c0) @ e_a, (Q - c0) @ e_b]
        def on_face(u, v):
            return c0 + e_a * u + e_b * v
        if cls == "flange_round":
            cxy, Rp, nb = _rim_circle(uv); face_c = on_face(*cxy); meas["plate_r"] = (Rp, f"盤外緣擬圓（{nb}/36 角度格）")
            r_face = np.hypot(*(uv - cxy).T)
            if tube_front:
                omax = float(np.percentile(off, 99.5))               # 管口高度（p99.5，不用最大值：遮罩邊混進的別件點會拉高）
                F = P[(off > max(OFF_M, 0.8 * omax)) & (off < omax + 0.003)]; rr = np.linalg.norm(np.cross(F - face_c, d), axis=1)
                meas["tube_r_out"] = (float(np.percentile(rr, 95)), "管口那圈半徑 p95"); meas["tube_r_in"] = (float(np.percentile(rr, 5)), "管口那圈半徑 p5")
                L = omax; meas["tube_len_from_face"] = (L, "管口離看到的板面（管側，p99.5）")
                tube_c = face_c + d * (L / 2)
                # runB1:FB4-depth：管朝相機（板在下）時看到的是板的管側面 → 板外面在 −d 側一個板厚處；型心照同一個實心模型算
                tp_, how_t = _flange_plate_t(P, face_c, -d, Rp); meas["plate_t"] = (tp_, how_t)
                cen = _flange_centroid(face_c - d * tp_, d, Rp, meas["tube_r_in"][0], meas["tube_r_out"][0], L + tp_, tp_)
                out["centroid"] = None if cen is None else [float(v) for v in cen]
                out["diag"]["centroid_how"] = "量到的盤徑／管內外徑／管長／板厚（管朝相機）"
            else:
                origin_face = face_c
                meas["bore_r"] = (float(np.percentile(r_face, 2)), "板面點離盤心最近的 p2（孔緣）")
                Lf = _len_to_floor(face_c, d, floor_z); B = P[off < -OFF_M]
                Lb = float(np.percentile(-off[off < -OFF_M], 99.5)) if len(B) >= 100 else None
                if Lb is not None:                                    # 先用看得到的：板後面露出的管點最遠距離
                    L, how = Lb, "板後面露出的管點最遠距離（p99.5；管端被擋時是下限）"
                elif Lf is not None and 0.02 < Lf < 0.15:
                    L, how = Lf, "板外面沿管軸到籃底（假設管端靠在籃底）"
                else:
                    L, how = None, "看不到"
                if L is None:
                    out["flags"].append("tube_len_unseen"); tube_c = face_c + d * 0.0
                else:
                    meas["total_h"] = (L, how); tube_c = face_c + d * (L / 2)
                rb_ = meas["bore_r"][0]
                tw = _flange_tube_wall(P, face_c, d, rb_, Rp, L)                 # runB1:FB3-AC：板在上斜躺時露出的管外壁 → 管外徑
                if tw is not None:
                    meas["tube_r_out"] = (tw[0], f"板後面露出的管外壁點離管軸（中位數，{tw[1]} 點）")
                tp_, how_t = _flange_plate_t(P, face_c, d, Rp); meas["plate_t"] = (tp_, how_t)
                # runB1:FB4-depth：管外壁完全被盤擋住時管外徑只知道介於孔徑與盤徑之間 → 取兩者中點（偏大＝型心估得偏深，手指只會伸得更深）
                ro_ = tw[0] if tw is not None else (0.5 * (rb_ + Rp) if np.isfinite(Rp) else None)
                cen = _flange_centroid(face_c, d, Rp, rb_, ro_, L, tp_)
                out["centroid"] = None if cen is None else [float(v) for v in cen]
                out["diag"]["centroid_how"] = "量到的盤徑／孔徑／管外徑／管長／板厚" if tw is not None else "管外徑看不到：取孔徑與盤徑中點"
            R = _frame(d)
        elif cls == "bracket_mid":
            U, S, Vt = np.linalg.svd(uv - uv.mean(0), full_matrices=False)
            e1 = e_a * Vt[0, 0] + e_b * Vt[0, 1]; e2 = e_a * Vt[1, 0] + e_b * Vt[1, 1]
            s1 = (Q - c0) @ e1; s2 = (Q - c0) @ e2; lo1, hi1 = np.percentile(s1, [1, 99]); lo2, hi2 = np.percentile(s2, [1, 99])
            meas["plate_len"] = (float(hi1 - lo1), "板上點沿長軸 p1–p99"); meas["plate_wid"] = (float(hi2 - lo2), "板上點沿短軸 p1–p99")
            face_c = c0 + e1 * 0.5 * (lo1 + hi1) + e2 * 0.5 * (lo2 + hi2)
            inverted = (not tube_front) and float(-n[2]) < -math.cos(math.radians(180.0 - MID_INVERT_TILT))   # 倒扣（傾角 > MID_INVERT_TILT）
            back = _mid_back_tube(P, c0, n, e1, off, float(hi2 - lo2)) if inverted else None
            # M2a-pose：非倒扣、管在板後面的側立件：板後露出的管壁點同樣能擬「板長軸×法向」截面圓（管軸 ∥ 板短軸時成立）。
            # 先只當備援（板外面沿 −法向到不了籃底、管長看不到時才用）；成立時也拿來否決假圓柱軸
            back_alt = None
            if (not inverted) and (not tube_front):
                back_alt = _mid_back_tube(P, c0, n, e1, off, float(hi2 - lo2))
                if back_alt is not None and not (lo1 <= back_alt[0] <= hi1 and _mid_back_inlier_ratio(P, c0, n, e1, off, back_alt) >= MID_BACK_INL_MIN):
                    back_alt = None
            if inverted and back is None:
                # runB1:FB2-2：全遮擋 → 板中心沿長軸不得只信 p1–p99 中點：做鏡射對稱檢核；法向用板點 SVD 複核（零 CAD，只用本件點雲）
                sym = _mid_plate_symmetry(s1, lo1, hi1); out["diag"]["mid_plate_sym"] = round(sym, 3)
                ang_n, n_svd = _plate_normal_check(Q, n); out["diag"]["mid_normal_dev_deg"] = round(ang_n, 2)
                out["diag"]["mid_face_how"] = "全遮擋：板點 p1–p99 中點（鏡射對稱 %.2f）" % sym
                if sym < MID_SYM_MIN:
                    out["flags"].append("plate_center_asym")
                if ang_n > MID_NORMAL_TOL_DEG:
                    out["flags"].append("plate_normal_unreliable"); n = n_svd; d = n if tube_front else -n   # 法向換成板點 SVD 法向（朝相機側）
            if back is not None and lo1 <= back[0] <= hi1:
                # runB1:FB2-1：管在板長軸中央（對稱特徵）→ 板面中心沿長軸＝露出管壁的截面圓心；可見板點 p1–p99 中點會被半截遮罩拉偏
                face_c = c0 + e1 * back[0] + e2 * 0.5 * (lo2 + hi2); out["diag"]["mid_face_how"] = "露出管壁截面圓心（板長軸對稱）"
            elif back is not None:
                back = None
            if tube_front:
                F = P[off > OFF_M]; u = (F - c0) @ e1; w = (F - c0) @ n; cc, r = _circle(np.c_[u, w])
                s_ax = (F - c0) @ e2; a_lo, a_hi = np.percentile(s_ax, [2, 98])
                meas["tube_r_out"] = (r, "管的截面擬圓（長軸×法向平面）"); meas["tube_len"] = (float(a_hi - a_lo), "管點沿短軸 p2–p98")
                tube_c = c0 + e1 * cc[0] + n * cc[1] + e2 * 0.5 * (a_lo + a_hi)
            else:
                origin_face = face_c; Lf = _len_to_floor(face_c, d, floor_z)
                Lf = Lf if (Lf is not None and 0.02 < Lf < 0.15) else None                # 法向合理性檢查（d 朝下、距離在合理範圍）
                q = None if back is not None else (mid_ratio() if callable(mid_ratio) else mid_ratio)   # 要用時才算（同籃 peer 估計不便宜）
                if back is not None:                                                       # runB1:FB2-2 (i)：板兩側露出的管壁點 → 截面圓心深度
                    meas["tube_depth"] = (-back[1], "露出管壁截面圓心離板外面（沿法向）"); out["diag"]["mid_depth_how"] = "露出管壁"
                    tube_c = face_c + n * back[1]
                elif q is not None:                                                        # runB1:FB2-2 (ii)：全遮擋 → 同籃比例 × 本件板寬，籃底當上限
                    h = q * float(hi2 - lo2); how = "同籃 bracket_mid 管高／板寬比 × 本件板寬"
                    if Lf is not None and Lf < h:
                        h, how = Lf, "板外面沿 −法向到籃底（比同籃比例推的還短：籃底是上限）"
                    meas["total_h"] = (h, how); out["diag"]["mid_depth_how"] = "同籃比例"; out["diag"]["mid_ratio"] = round(float(q), 4)
                    tube_c = face_c + d * (h / 2)
                elif Lf is not None:                                                       # 冷啟動：HEAD 的板面到籃底推算
                    meas["total_h"] = (Lf, "板外面沿 −法向到籃底（假設管靠在籃底）"); tube_c = face_c + d * (Lf / 2)
                elif back_alt is not None:                                                 # M2a-pose：管長看不到 → 板後露出管壁截面圓心（不再把管心放在板面）
                    face_c = c0 + e1 * back_alt[0] + e2 * 0.5 * (lo2 + hi2); origin_face = face_c
                    meas["tube_depth"] = (-back_alt[1], "露出管壁截面圓心離板外面（沿法向）"); meas["tube_r_out"] = (back_alt[2], "板後露出管壁截面擬圓半徑")
                    out["diag"]["mid_depth_how"] = "露出管壁（側立）"; out["diag"]["mid_face_how"] = "露出管壁截面圓心（板長軸對稱）"
                    tube_c = face_c + n * back_alt[1]
                else:
                    out["flags"].append("tube_len_unseen"); tube_c = face_c
            y_mid = e2; out["diag"]["mid_axis_how"] = "板短軸"
            cyl_ok = a_cyl is not None and n_cyl >= 80 and rel >= AX_REL
            bk = back if back is not None else back_alt
            if cyl_ok and bk is not None:                          # M2a-pose：板後截面圓成立（＝點雲本身支持管軸 ∥ 板短軸）→ 圓柱軸若偏離板短軸太多就是假軸
                yc = a_cyl - n * float(a_cyl @ n); yc = yc / max(1e-9, np.linalg.norm(yc))
                if math.degrees(math.acos(min(1.0, abs(float(yc @ e2))))) > MID_AXIS_VETO_DEG:
                    cyl_ok = False; out["flags"].append("cyl_axis_rejected")
            if cyl_ok:  # 圓柱軸量得到、且躺在板面內：管軸直接用量到的軸
                y_mid = a_cyl - n * float(a_cyl @ n); out["diag"]["mid_axis_how"] = "圓柱軸（投影到板面）"
            if rel is not None and AMBIG_LO <= rel <= AMBIG_HI:          # W10：模糊區（例 163132 的 58.7°）→ 不硬投影，看第二個證據
                out["flags"].append("axis_ambiguous"); ring = top_ring(P); out["diag"]["top_ring"] = ring
                zp = np.array([0.0, 0.0, 1.0]) - n * float(n[2])          # 垂直方向投影到板面
                if ring.get("found") and np.linalg.norm(zp) > 0.5:       # 俯視有中空圓環＝管口朝上 → 管軸垂直（在板面內）
                    y_mid = zp / np.linalg.norm(zp); out["diag"]["mid_axis_how"] = "管口環（俯視中空圓環）→ 管軸垂直"
                    rc = ring["center"]; tube_c = np.array([rc[0], rc[1], float(np.percentile(P[:, 2], 99.5)) - 0.5 * (float(np.percentile(P[:, 2], 99.5)) - floor_z)])
                    meas["tube_r_out"] = (ring["r_mm"] / 1000.0, "管口環擬圓（俯視）")
            R = _frame(d, y_hint=y_mid)
        else:                                                  # bracket_end
            U, S, Vt = np.linalg.svd(uv - uv.mean(0), full_matrices=False)
            e1 = e_a * Vt[0, 0] + e_b * Vt[0, 1]; e2 = e_a * Vt[1, 0] + e_b * Vt[1, 1]
            s1 = (Q - c0) @ e1; s2 = (Q - c0) @ e2; lo1, hi1 = np.percentile(s1, [1, 99]); lo2, hi2 = np.percentile(s2, [1, 99])
            meas["plate_len"] = (float(hi1 - lo1), "板上點沿長軸 p1–p99（管擋住時會短）"); meas["plate_wid"] = (float(hi2 - lo2), "板上點沿短軸 p1–p99")
            ax_pt = None
            if tube_front:
                omax = float(np.percentile(off, 99.5))
                F = P[(off > max(OFF_M, 0.8 * omax)) & (off < omax + 0.003)]
                if len(F) >= 20:
                    cc, r = _circle(np.c_[(F - c0) @ e_a, (F - c0) @ e_b]); ax_pt = on_face(*cc)
                    rr = np.linalg.norm(np.cross(F - ax_pt, n), axis=1)
                    meas["tube_r_out"] = (float(np.percentile(rr, 95)), "管口那圈半徑 p95"); meas["tube_r_in"] = (float(np.percentile(rr, 5)), "管口那圈半徑 p5")
                L = omax; meas["tube_len_from_face"] = (L, "管口離看到的板面（管側，p99.5）"); how_ax = "管口那圈擬圓"
            else:
                B = P[off < -OFF_M]
                if len(B) > 15:
                    Bp = np.c_[(B - c0) @ e_a, (B - c0) @ e_b]
                    # 孔緣：板面點裡、投影後旁邊 3 mm 內就有「板後面看穿的點」的那些
                    dmin = np.sqrt(((uv[:, None, :] - Bp[None, ::max(1, len(Bp) // 400), :]) ** 2).sum(2)).min(1)
                    edge = uv[dmin < 0.003]
                    if len(edge) >= 12:
                        # M2a-pose：edge 混有板外緣／鄰件旁的非孔緣點（最小平方圓半徑偏大 0.031–0.035、圓心被拉偏 8–20 mm）→ RANSAC 擬圓（1.5 mm 內點）
                        cc, r, n_in_ = _ransac_circle(edge)
                        if n_in_ < 12:
                            cc, r = _circle(edge)
                        meas["bore_r"] = (r, "板上看穿的孔緣擬圓（RANSAC）"); ax_pt = on_face(*cc); how_ax = "孔緣擬圓"
                    else:
                        cc = Bp.mean(0); ax_pt = on_face(*cc); how_ax = "看穿的點的重心（偏向遠側管壁）"
                origin_face = c0 + e1 * 0.5 * (lo1 + hi1) + e2 * 0.5 * (lo2 + hi2)
            if ax_pt is None:
                out["flags"].append("end_tube_unseen"); ax_pt = c0 + e1 * 0.5 * (lo1 + hi1) + e2 * 0.5 * (lo2 + hi2); how_ax = "看不到（用板中心）"
            out["diag"]["end_axis_how"] = how_ax
            pc = Q.mean(0); y_dir = pc - ax_pt; y_dir -= n * (y_dir @ n)          # 板往 +y 伸出：從管指向板上點的重心
            if np.linalg.norm(y_dir) < 0.005:
                out["flags"].append("end_plate_dir_unseen"); y_dir = e1
            if tube_front:
                tube_c = ax_pt + d * (L / 2)
            else:
                Lf = _len_to_floor(ax_pt, d, floor_z); nb_ = int((off < -OFF_M).sum())
                Lb = float(np.percentile(-off[off < -OFF_M], 99.5)) if nb_ >= 100 else None
                how_Lb = "板後面露出的點最遠距離（p99.5）"
                if Lb is not None and "bore_r" in meas:
                    # M2a-pose：孔緣量到後，只用「管壁環帶」的點量深度（離管軸 0.85–1.5 倍孔半徑）：穿過管另一端開口看到的籃底／鄰件點（離軸近）
                    # 與帶外雜點會把 p99.5 拉到 2 倍管長（s1.k31 軸向 +23 mm）。點數不足就退回原做法
                    Bw = P[off < -OFF_M]; rw = np.linalg.norm(np.cross(Bw - ax_pt, d), axis=1)
                    wall = (rw >= 0.85 * meas["bore_r"][0]) & (rw <= 1.5 * meas["bore_r"][0])
                    if int(wall.sum()) >= 100:
                        Lb = float(np.percentile(-off[off < -OFF_M][wall], 99.5)); how_Lb = "板後面露出的管壁環帶點最遠距離（離軸 0.85–1.5 倍孔半徑，p99.5）"
                if Lb is not None:
                    meas["total_h"] = (Lb, how_Lb); tube_c = ax_pt + d * (Lb / 2)
                elif Lf is not None and 0.02 < Lf < 0.15:
                    meas["total_h"] = (Lf, "板外面沿管軸到籃底（假設靠在籃底）"); tube_c = ax_pt + d * (Lf / 2)
                else:
                    out["flags"].append("tube_len_unseen"); tube_c = ax_pt
            R = _frame(d, y_hint=y_dir)
    else:                                                      # 圓柱座標系（側躺件）
        a = a_cyl / np.linalg.norm(a_cyl)
        C = Ps[cyl_cand & (np.abs(Ns @ a) < CYL_NT)]
        e_a, e_b = _basis(a); xy = np.c_[C @ e_a, C @ e_b]; cc, r, n_circ = _ransac_circle(xy)
        on_c = np.abs(np.hypot(*(xy - cc).T) - r) < 0.003; C = C[on_c] if on_c.sum() >= 20 else C
        out["diag"]["n_circle"] = n_circ
        q = e_a * cc[0] + e_b * cc[1]                           # 軸線上一點（只有 ⟂a 分量）
        s = C @ a; lo, hi = np.percentile(s, [2, 98])
        meas["tube_r_out"] = (r, "圓柱面點截面擬圓"); meas["tube_len"] = (float(hi - lo), "圓柱面點沿軸 p2–p98")
        tube_c = q + a * 0.5 * (lo + hi)
        rad = np.linalg.norm(np.cross(P - tube_c, a), axis=1); O = P[rad > r + 0.006]   # 管以外的點＝板
        out["diag"]["n_plate_pts"] = int(len(O))
        if len(O) < 20:
            out["flags"].append("plate_unseen")
        if cls == "bracket_mid":
            if len(O) >= 20:
                # ISSUE-003g ②：板點均值受不對稱遮擋偏移（R 歪 24°–31°）→ 改把板點投影到 ⊥a 平面做 SVD，第 1 主軸＝板在截面上的展開方向，
                # 法向 z＝±(x_svd × a)；均值只用來定號（板在管的 −z 側，同原語意）。純點雲、零 CAD（D5）
                Q = O - O.mean(0); Q -= np.outer(Q @ a, a)
                x_svd = np.linalg.svd(Q, full_matrices=False)[2][0]
                z = np.cross(x_svd, a); z /= max(1e-9, np.linalg.norm(z))
                if float((tube_c - O.mean(0)) @ z) < 0:
                    z = -z
            else:
                z = _basis(a)[0]
            if a[2] < 0:
                a = -a
            R = _frame(z, y_hint=a)
        else:                                                  # end（或 flange）：板在管的一端；從板指向管＝prim z
            if len(O) >= 20:
                sp = float(np.median((O - tube_c) @ a)); d = -a if sp > 0 else a
                v = O.mean(0) - tube_c; v -= a * (v @ a); y_dir = v
            else:
                d = a if a[2] > 0 else -a; y_dir = _basis(a)[0]; out["flags"].append("side_by_default")
            R = _frame(d, y_hint=y_dir) if cls == "bracket_end" else _frame(d)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    tube_axis = R[:, 1] if cls == "bracket_mid" else R[:, 2]
    out.update(ok=True, R=R.tolist(), tilt_deg=round(tilt, 2), plate_on_top=bool(R[2, 2] < 0), tube_axis=tube_axis.tolist(),
               tube_center=[float(v) for v in tube_c], origin_face=None if origin_face is None else [float(v) for v in origin_face],
               tube_front=bool(tube_front))
    out["meas"] = {k: (round(float(v[0]), 5), v[1]) for k, v in meas.items()}
    if cls == "bracket_end" and abs(float(tube_axis[2])) <= 0.35:
        pe = plate_end_measure(P, R, tube_c, floor_z)             # M2b：立板（管軸近水平）才量；只加欄位，上面的估計一個字不動
        if pe is not None:
            out["plate_end"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in pe.items() if k != "c_xy"}
            out["plate_end"]["c_xy"] = [round(v, 5) for v in pe["c_xy"]]
    return out


# ---------------------------------------------------------------- 已知答案（只測程式；尺寸只在這裡用來造合成點雲，估計函式不讀）
def selftest():
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import pose_from_depth as PFD                              # 借它的合成點雲產生器（測試用）
    ok = True; cam = np.array([0.49, -0.04, 1.153]); TC = dict(flange_round=(0, 0, 0.0303), bracket_mid=(0, 0, 0.030), bracket_end=(0, -0.0225, 0.023))
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); print(("selftest ok : " if cond else "selftest FAIL: ") + name)
    floor = 0.60
    for cls in ("flange_round", "bracket_mid", "bracket_end"):
        for tilt, ax in ((0, (1, 0, 0)), (30, (1, 0, 0)), (90, (1, 0, 0)), (90, (0, 1, 0)), (180, (1, 0, 0))):
            R = PFD._axis_angle_R(ax, tilt) @ PFD._axis_angle_R((0, 0, 1), 25)
            # 放在「最低點碰到籃底」的高度（推管長要靠這個）
            P0 = PFD._synth(cls, R, np.zeros(3), cam - np.array([0.45, 0, 0.0]))
            parts = PFD._shape_parts(cls); PL = np.vstack([p for p, _ in parts]); zmin = (PL @ R.T)[:, 2].min()
            o = np.array([0.45, 0.0, floor - zmin]); P = PFD._synth(cls, R, o, cam)
            e = estimate(cls, P, cam, floor_z=floor - 0.003)
            if not e["ok"]:
                chk(f"{cls} tilt {tilt}: ok", False); continue
            ax_t = R[:, 1] if cls == "bracket_mid" else R[:, 2]
            aerr = math.degrees(math.acos(min(1.0, abs(float(np.array(e["tube_axis"]) @ ax_t)))))
            terr = 1000 * np.linalg.norm(np.array(e["tube_center"]) - (o + R @ np.array(TC[cls])))
            chk(f"{cls} tilt {tilt}（{e['frame']}）: 管軸誤差 {aerr:.1f}°、管心誤差 {terr:.1f} mm  flags {e['flags']}  meas {{{', '.join(f'{k} {1000 * v[0]:.1f}' for k, v in e['meas'].items())}}}", aerr < 5 and terr < 8)
    chk("點太少 → few_points", "few_points" in estimate("flange_round", np.zeros((10, 3)) + [0.4, 0, 0.7], cam)["flags"])
    print("SELFTEST", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(0 if selftest() else 1)
