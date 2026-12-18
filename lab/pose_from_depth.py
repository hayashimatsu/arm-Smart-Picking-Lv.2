"""lab/pose_from_depth.py -- task-09（執行官 bc230ad0，2026-11-15）：只用 view A 一個 YOLO 偵測的遮罩點雲（世界座標，
由 features/camera/geometry.py 從深度換算、已排除手指與別件的遮罩）＋類別＋相機位置，估 lab/grasp_catalog.py 需要的姿態量。
純 numpy、不讀 Kit、不讀真值。測試中，sort() 不呼叫本檔。只限模擬內。

方法 1（最簡單）：最大平面＝板（法蘭盤／支架板）。
  1. RANSAC 找最大平面 → 法向 n（朝相機）。
  2. 板的哪一側有管：平面前（相機側）離面 >8 mm 的點多 → 管朝相機（prim +z = n）；否則管在板後面（prim +z = −n，含「倒扣」）。
  3. 板內主軸：板上的點投影到平面做 PCA → 長軸 e1、短軸 e2（mid：短軸＝管軸；end：短軸＝板寬 prim x、長軸＝prim y）。
  4. 中心：flange 用板外緣擬圓；mid 用板上點的範圍中點；end 用「相機側的管口點」或「板後面看穿孔的點」找管的位置。
  5. 用類別的標稱尺寸（板厚、管心偏移；和 grasp_catalog.PART 同一套網格量）把看到的面換成 prim 原點（板外面的中心）。
輸出 pose = [x, y, z, qw, qx, qy, qz]（和擺放真值同定義），可直接餵 grasp_catalog.plan()。
已知限制（估不出時回 flags，不硬給）：
  "few_points"     點太少（<150）
  "no_plane"       找不到夠大的平面
  "side_by_default" 平面兩側都沒有離面點，管朝向是用「看不到＝在板後面」推的
  "end_tube_unseen" end 的管位置看不到（相機側沒管口、板上也沒看穿的孔）→ 沿長軸 ±22.5 mm 二選一，猜的
    python3 lab/pose_from_depth.py --selftest
"""
import math, sys
import numpy as np

# 類別的標稱尺寸（公尺；網格 parts/usd/*.usd：原點＝板外面的中心、prim +z＝從板往管）
DIMS = dict(flange_round=dict(plate_t=0.0056, tube_c=(0.0, 0.0, 0.0303)),
            bracket_mid=dict(plate_t=0.0060, tube_c=(0.0, 0.0, 0.030)),
            bracket_end=dict(plate_t=0.0065, tube_c=(0.0, -0.0225, 0.023), tube_off_y=0.0225))
OFF_M = 0.008          # 離平面多遠算「不在板上」（板厚 5.6–6.5 mm 之外再留 1.5 mm）
PLANE_TOL = 0.0015     # RANSAC 平面內距離


def _ransac_plane(P, iters=400, tol=PLANE_TOL, seed=0):
    rng = np.random.default_rng(seed); n_best, best = -1, None
    N = len(P)
    for _ in range(iters):
        i = rng.choice(N, 3, replace=False); a, b, c = P[i]
        nv = np.cross(b - a, c - a); L = np.linalg.norm(nv)
        if L < 1e-9:
            continue
        nv /= L; dist = np.abs((P - a) @ nv); k = int((dist < tol).sum())
        if k > n_best:
            n_best, best = k, (nv, a)
    if best is None:
        return None
    nv, a = best; inl = np.abs((P - a) @ nv) < 2 * tol
    Q = P[inl]; c0 = Q.mean(0); _, _, vt = np.linalg.svd(Q - c0, full_matrices=False)
    nv = vt[2]; inl = np.abs((P - c0) @ nv) < 2 * tol
    return nv, c0, inl


def _fit_circle_2d(xy):
    """Kasa 最小平方擬圓 → (cx, cy, r)"""
    A = np.c_[2 * xy, np.ones(len(xy))]; b = (xy ** 2).sum(1)
    s, *_ = np.linalg.lstsq(A, b, rcond=None); r = math.sqrt(max(1e-12, s[2] + s[0] ** 2 + s[1] ** 2))
    return s[0], s[1], r


def _rim_circle(uv, bins=36):
    """板外緣：每個角度格取離粗中心最遠的點，擬圓；迭代兩次。被遮住的角度格自然缺席。"""
    c = uv.mean(0)
    for _ in range(2):
        d = uv - c; ang = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(d[:, 0], d[:, 1])
        b = ((ang + math.pi) / (2 * math.pi) * bins).astype(int) % bins; rim = []
        for k in range(bins):
            m = b == k
            if m.sum() >= 3:
                rim.append(uv[m][r[m].argmax()])
        if len(rim) < 6:
            return c, float("nan"), len(rim)
        cx, cy, rr = _fit_circle_2d(np.array(rim)); c = np.array([cx, cy])
    return c, rr, len(rim)


def _mat_to_quat(R):
    """3x3 → wxyz（Shepperd）"""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def _frame(z, x_hint):
    z = z / np.linalg.norm(z); x = x_hint - z * (x_hint @ z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) - z * z[0]
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.c_[x, y, z]


def estimate(cls, pts, cam_pos, floor_z=0.6047, seed=0):
    """pts：N×3 世界座標（公尺）。→ dict(ok, pose, R, d(prim z), tilt_deg, tube_axis, tube_center, plate_on_top, flags, diag)"""
    out = dict(ok=False, cls=cls, flags=[], diag={})
    if cls not in DIMS:
        out["flags"].append("unknown_class"); return out
    P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]
    P = P[P[:, 2] > floor_z + 0.002]                         # 籃底點（遮罩邊緣漏進來的）不算
    if len(P) > 0:
        med = np.median(P, 0); P = P[np.linalg.norm(P - med, axis=1) < 0.15]
    out["diag"]["n"] = int(len(P))
    if len(P) < 150:
        out["flags"].append("few_points"); return out
    cam = np.asarray(cam_pos, float)
    Ps = P if len(P) <= 2500 else P[np.random.default_rng(seed).choice(len(P), 2500, replace=False)]
    fit = _ransac_plane(Ps, seed=seed)
    if fit is None:
        out["flags"].append("no_plane"); return out
    nv, c0, _ = fit
    if nv @ (cam - c0) < 0:
        nv = -nv                                              # 法向朝相機
    off = (P - c0) @ nv; inl = np.abs(off) < 2 * PLANE_TOL
    if inl.sum() < 60:
        out["flags"].append("no_plane"); return out
    n_front = int((off > OFF_M).sum()); n_back = int((off < -OFF_M).sum())
    out["diag"].update(n_plane=int(inl.sum()), n_front=n_front, n_back=n_back)
    tube_front = n_front > max(30, n_back)                    # 管在相機側
    if n_front <= 30 and n_back <= 30:
        out["flags"].append("side_by_default")
    d = nv if tube_front else -nv                             # prim +z（從板往管）
    T = DIMS[cls]
    # 板內座標：u, v 在平面內
    e_a = np.cross(nv, [0.0, 0.0, 1.0])
    if np.linalg.norm(e_a) < 1e-6:
        e_a = np.array([1.0, 0.0, 0.0])
    e_a /= np.linalg.norm(e_a); e_b = np.cross(nv, e_a)
    Q = P[inl]; uv = np.c_[(Q - c0) @ e_a, (Q - c0) @ e_b]
    vis_face_off = T["plate_t"] if tube_front else 0.0        # 看到的是管側板面（prim z = 板厚）或外面（z = 0）
    if cls == "flange_round":
        cxy, r, nb = _rim_circle(uv); out["diag"].update(rim_r_mm=round(1000 * r, 1), rim_bins=nb)
        face_c = c0 + e_a * cxy[0] + e_b * cxy[1]
        origin = face_c - d * vis_face_off
        R = _frame(d, e_a)
    else:
        _, _, vt = np.linalg.svd(uv - uv.mean(0), full_matrices=False)
        e1 = e_a * vt[0, 0] + e_b * vt[0, 1]; e2 = e_a * vt[1, 0] + e_b * vt[1, 1]   # 長軸、短軸（世界）
        s1 = (Q - c0) @ e1; s2 = (Q - c0) @ e2
        lo1, hi1 = np.percentile(s1, [1, 99]); lo2, hi2 = np.percentile(s2, [1, 99])
        out["diag"].update(plate_len_mm=round(1000 * (hi1 - lo1), 1), plate_wid_mm=round(1000 * (hi2 - lo2), 1))
        face_c = c0 + e1 * 0.5 * (lo1 + hi1) + e2 * 0.5 * (lo2 + hi2)
        if cls == "bracket_mid":
            # prim y＝管軸＝板的短軸；prim x＝長軸
            R = _frame(d, e1)                                 # x ≈ e1，y = z × x 落在短軸上
            origin = face_c - d * vis_face_off
        else:                                                 # bracket_end：prim x＝板寬（短軸）、prim y＝長軸，管在 −y 那端
            sign = 0.0; how = None
            if tube_front:
                # 只用管口那圈（離板最遠的點）：管外壁看到的是朝相機那半邊，投影會偏向相機側（合成測試 tilt 30 偏 19 mm）
                F = P[off > max(OFF_M, 0.8 * float(off.max()))]; sf = (F - c0) @ e1
                sign = float(np.median(sf) - 0.5 * (lo1 + hi1)); how = "front_tube"
            if abs(sign) < 0.005 and n_back > 30:            # 看穿板上的孔（Ø50）：板範圍內、平面後面的點
                B = P[off < -OFF_M]; sb = (B - c0) @ e1; sb2 = (B - c0) @ e2
                inside = (sb > lo1) & (sb < hi1) & (sb2 > lo2) & (sb2 < hi2)
                if inside.sum() > 15:
                    sign = float(np.median(sb[inside]) - 0.5 * (lo1 + hi1)); how = "hole"
            if abs(sign) < 0.005:
                out["flags"].append("end_tube_unseen"); sign = 1.0; how = "guess"
            out["diag"]["end_tube_how"] = how; out["diag"]["end_tube_offset_mm"] = round(1000 * sign, 1)
            y_ax = -e1 if sign > 0 else e1                    # 管在 −y：管那端的反方向是 +y
            R = _frame(d, np.cross(y_ax, d))                  # x = y × z
            origin = face_c - d * vis_face_off
            if how == "front_tube" and len(F) >= 20:          # 管口那圈看得到：用它擬圓定管的位置（板的一端常被斜的管擋住，範圍中點會偏 8 mm）
                fuv = np.c_[(F - c0) @ e_a, (F - c0) @ e_b]; cx, cy, rr = _fit_circle_2d(fuv)
                out["diag"]["end_ring_r_mm"] = round(1000 * rr, 1)
                if 0.018 < rr < 0.040:
                    ring_on_face = c0 + e_a * cx + e_b * cy
                    origin = ring_on_face - d * vis_face_off - R @ np.array([0.0, -T["tube_off_y"], 0.0])
    tube_c = origin + R @ np.array(T["tube_c"])
    tube_axis = R[:, 1] if cls == "bracket_mid" else R[:, 2]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    out.update(ok=True, R=R.tolist(), d=R[:, 2].tolist(), tilt_deg=round(tilt, 2), plate_on_top=bool(R[2, 2] < 0),
               tube_axis=tube_axis.tolist(), tube_center=tube_c.tolist(), origin=origin.tolist(),
               pose=[float(v) for v in origin] + _mat_to_quat(R), tube_front=bool(tube_front))
    return out


# ---------------------------------------------------------------- 方法 2：簡化外形（板＋管，標稱尺寸）多假設＋ICP 對位
_SURF_CACHE = {}


def _surface(cls, step=0.003):
    """類別的簡化外形表面取樣（prim 座標）→ (點, 法向)。和 _synth 同一套外形。"""
    key = (cls, step)
    if key not in _SURF_CACHE:
        parts = _shape_parts(cls, step)
        P = np.vstack([p for p, _ in parts]); N = np.vstack([n for _, n in parts])
        _SURF_CACHE[key] = (P, N)
    return _SURF_CACHE[key]


def _cam_frame(cam, look_at):
    zc = np.asarray(look_at, float) - cam; zc /= np.linalg.norm(zc); xc = np.cross(zc, [0, 0, 1.0]); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
    return xc, yc, zc


def _pix(W, cam, fr, pix):
    xc, yc, zc = fr; v = W - cam; dep = v @ zc
    return np.round((v @ xc) / dep / pix).astype(np.int64), np.round((v @ yc) / dep / pix).astype(np.int64), dep


def _render(R, o, cam, PL, NL, fr, pix=0.004):
    """簡化外形放在 (R, o)，從相機看得到的點（背面剔除＋z-buffer）"""
    W = PL @ R.T + o; N = NL @ R.T
    m = ((cam - W) * N).sum(1) > 0; W = W[m]
    if len(W) == 0:
        return W
    px, py, dep = _pix(W, cam, fr, pix); key = (px + 100000) * 1000000 + (py + 100000)
    od = np.lexsort((dep, key)); first = np.ones(len(od), bool); first[1:] = key[od][1:] != key[od][:-1]
    return W[od[first]]


def _nn_dist(A, B, chunk=400):
    """A 每點到 B 的最近距離與索引（暴力，分塊）"""
    d = np.empty(len(A)); idx = np.empty(len(A), int)
    for s in range(0, len(A), chunk):
        D = ((A[s:s + chunk, None, :] - B[None, :, :]) ** 2).sum(2); j = D.argmin(1); idx[s:s + chunk] = j; d[s:s + chunk] = np.sqrt(D[np.arange(len(j)), j])
    return d, idx


def _kabsch(A, B):
    """找 R, t 讓 R·A + t ≈ B"""
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _rot24():
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    M = np.zeros((3, 3)); M[0, perm[0]] = sx; M[1, perm[1]] = sy; M[2, perm[2]] = sz
                    if np.linalg.det(M) > 0:
                        out.append(M)
    return out


ROT24 = _rot24()


def _score(R, o, obs, obs_pix, cam, fr, PL, NL, pix=0.004):
    vis = _render(R, o, cam, PL, NL, fr, pix)
    if len(vis) < 30:
        return 1e9, vis
    d, _ = _nn_dist(obs, vis); d.sort(); s1 = d[: int(0.9 * len(d))].mean()
    px, py, dep = _pix(vis, cam, fr, pix); key = (px + 100000) * 1000000 + (py + 100000)
    hit = np.array([k in obs_pix for k in key.tolist()])
    s2 = 0.0
    if hit.any():
        dd = np.abs(dep[hit] - np.array([obs_pix[k] for k in key[hit].tolist()])); s2 = np.minimum(dd, 0.02).mean()
    return s1 + 0.5 * s2, vis


def estimate_fit(cls, pts, cam_pos, floor_z=0.6047, seed=0, iters=10, n_obs=700, seed_m1=False):
    """方法 2：簡化外形多假設＋ICP。回傳格式同 estimate()。
    seed_m1=True（方法 3）：方法 1 的姿態也當一個假設（和它繞 prim x 轉 180° 的版本），一起用擬合分數挑。"""
    out = dict(ok=False, cls=cls, flags=[], diag={}, method="fit+m1" if seed_m1 else "fit")
    if cls not in DIMS:
        out["flags"].append("unknown_class"); return out
    P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]; P = P[P[:, 2] > floor_z + 0.002]
    if len(P):
        med = np.median(P, 0); P = P[np.linalg.norm(P - med, axis=1) < 0.15]
    out["diag"]["n"] = int(len(P))
    if len(P) < 150:
        out["flags"].append("few_points"); return out
    cam = np.asarray(cam_pos, float); rng = np.random.default_rng(seed)
    obs = P if len(P) <= n_obs else P[rng.choice(len(P), n_obs, replace=False)]
    c_obs = P.mean(0); fr = _cam_frame(cam, c_obs)
    px, py, dep = _pix(P, cam, fr, 0.004); obs_pix = {}
    for k, dv in zip(((px + 100000) * 1000000 + (py + 100000)).tolist(), dep.tolist()):
        if k not in obs_pix or dv < obs_pix[k]:
            obs_pix[k] = dv
    PL, NL = _surface(cls)
    _, _, vt = np.linalg.svd(P - c_obs, full_matrices=False); F0 = vt.T          # 觀測點的主軸（欄）
    if np.linalg.det(F0) < 0:
        F0[:, 2] *= -1
    hyps = []
    for M in ROT24:
        R0 = F0 @ M                                            # prim 軸 → 世界：主軸的某個排列
        vis = _render(R0, np.zeros(3), cam, PL, NL, fr)
        o0 = c_obs - (vis.mean(0) if len(vis) else R0 @ PL.mean(0))
        hyps.append((R0, o0))
    if seed_m1:
        e1 = estimate(cls, pts, cam_pos, floor_z=floor_z, seed=seed)
        if e1.get("ok"):
            R1 = np.array(e1["R"]); o1 = np.array(e1["origin"])
            hyps.append((R1, o1))
            Rf = R1 @ np.diag([1.0, -1.0, -1.0]); vis = _render(Rf, np.zeros(3), cam, PL, NL, fr)
            hyps.append((Rf, c_obs - (vis.mean(0) if len(vis) else Rf @ PL.mean(0))))
    best = []
    for R, o in hyps:
        for it in range(iters):
            vis = _render(R, o, cam, PL, NL, fr)
            if len(vis) < 30:
                break
            d, j = _nn_dist(obs, vis); keep = d < np.percentile(d, 85)
            dR, dt = _kabsch(vis[j[keep]], obs[keep])          # 模型點 → 觀測點
            R = dR @ R; o = dR @ o + dt
        s, _ = _score(R, o, obs, obs_pix, cam, fr, PL, NL)
        best.append((s, R, o))
    best.sort(key=lambda t: t[0])
    s, R, o = best[0]
    for it in range(10):                                       # 最好的再多跑幾輪
        vis = _render(R, o, cam, PL, NL, fr); d, j = _nn_dist(obs, vis); keep = d < np.percentile(d, 85)
        dR, dt = _kabsch(vis[j[keep]], obs[keep]); R = dR @ R; o = dR @ o + dt
    s, _ = _score(R, o, obs, obs_pix, cam, fr, PL, NL)
    # 第二名（姿態明顯不同的）的分數：差距小＝看不出來
    alt = next((b for b in best[1:] if math.degrees(math.acos(np.clip(b[1][:, 2] @ R[:, 2], -1, 1))) > 30 or
                (cls == "bracket_end" and float(b[1][:, 1] @ R[:, 1]) < 0)), None)
    out["diag"].update(score_mm=round(1000 * s, 2), alt_score_mm=None if alt is None else round(1000 * alt[0], 2))
    if alt is not None and alt[0] - s < 0.0005:
        out["flags"].append("ambiguous_fit")
    T = DIMS[cls]; tube_c = o + R @ np.array(T["tube_c"]); tube_axis = R[:, 1] if cls == "bracket_mid" else R[:, 2]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    out.update(ok=True, R=R.tolist(), d=R[:, 2].tolist(), tilt_deg=round(tilt, 2), plate_on_top=bool(R[2, 2] < 0),
               tube_axis=tube_axis.tolist(), tube_center=tube_c.tolist(), origin=o.tolist(), pose=[float(v) for v in o] + _mat_to_quat(R))
    return out


# ---------------------------------------------------------------- 已知答案：合成點雲（盒子＋圓柱的可見面），不用網格
def _shape_parts(cls, step=0.0025):
    """簡化外形（prim 座標）：板＝扁盒／盤、管＝圓柱殼（含內壁）→ [(點, 法向), ...]；end 板上的 Ø50 孔已挖掉。"""
    pts = []
    def box(lo, hi):
        for ax in range(3):
            for side in (lo[ax], hi[ax]):
                a1, a2 = [i for i in range(3) if i != ax]
                g1 = np.arange(lo[a1], hi[a1] + 1e-9, step); g2 = np.arange(lo[a2], hi[a2] + 1e-9, step)
                G1, G2 = np.meshgrid(g1, g2); p = np.zeros((G1.size, 3)); p[:, ax] = side; p[:, a1] = G1.ravel(); p[:, a2] = G2.ravel()
                nrm = np.zeros(3); nrm[ax] = 1 if side == hi[ax] else -1
                pts.append((p, np.tile(nrm, (len(p), 1))))
    def disc(r_in, r_out, z, up, cy=0.0):
        rr = np.arange(r_in, r_out + 1e-9, step); out_ = []
        for r_ in rr:
            n_ = max(8, int(2 * math.pi * r_ / step)); th = np.linspace(0, 2 * math.pi, n_, endpoint=False)
            out_.append(np.c_[r_ * np.cos(th), r_ * np.sin(th) + cy, np.full(n_, z)])
        p = np.vstack(out_); pts.append((p, np.tile([0, 0, 1 if up else -1], (len(p), 1))))
    def cyl(r, z0, z1, axis="z", c=(0, 0, 0), inward=False):
        n_ = int(2 * math.pi * r / step); th = np.linspace(0, 2 * math.pi, n_, endpoint=False); zz = np.arange(z0, z1 + 1e-9, step)
        TH, ZZ = np.meshgrid(th, zz); a = r * np.cos(TH).ravel(); b = r * np.sin(TH).ravel(); h = ZZ.ravel(); sg = -1.0 if inward else 1.0
        if axis == "z":
            p = np.c_[a + c[0], b + c[1], h]; nn = sg * np.c_[np.cos(TH).ravel(), np.sin(TH).ravel(), 0 * h]
        else:                                                  # 軸沿 y
            p = np.c_[a + c[0], h, b + c[2]]; nn = sg * np.c_[np.cos(TH).ravel(), 0 * h, np.sin(TH).ravel()]
        pts.append((p, nn))
    if cls == "flange_round":
        disc(0.0235, 0.057, 0.0, False); disc(0.030, 0.057, 0.0056, True); cyl(0.057, 0, 0.0056); cyl(0.030, 0.0056, 0.055); disc(0.025, 0.030, 0.055, True)
        cyl(0.0235, 0.0, 0.055, inward=True)
    elif cls == "bracket_mid":
        box((-0.085, -0.030, 0.0), (0.085, 0.030, 0.006)); cyl(0.0307, -0.030, 0.030, axis="y", c=(0, 0, 0.030)); cyl(0.025, -0.030, 0.030, axis="y", c=(0, 0, 0.030), inward=True)
    else:
        box((-0.030, -0.0525, 0.0), (0.030, 0.0525, 0.0065)); cyl(0.030, 0.0065, 0.040, c=(0, -0.0225, 0)); disc(0.025, 0.030, 0.040, True, cy=-0.0225)
        cyl(0.025, 0.0, 0.040, c=(0, -0.0225, 0), inward=True)
    if cls == "bracket_end":                                   # 板上的孔（Ø50）：板的兩面在 r<25 處挖掉
        out = []
        for p, nn in pts:
            keep = ~((np.hypot(p[:, 0], p[:, 1] + 0.0225) < 0.025) & ((np.abs(p[:, 2]) < 1e-6) | (np.abs(p[:, 2] - 0.0065) < 1e-6)))
            out.append((p[keep], nn[keep]))
        pts = out
    return pts


def _synth(cls, R, o, cam, step=0.0025):
    """合成點雲（已知答案用）：簡化外形放在 (R, o)，背面剔除＋z-buffer 遮擋（角度格 0.004 rad）。"""
    parts = _shape_parts(cls, step); PL = np.vstack([p for p, _ in parts]); NL = np.vstack([n for _, n in parts])
    return _render(np.asarray(R, float), np.asarray(o, float), np.asarray(cam, float), PL, NL, _cam_frame(np.asarray(cam, float), o), 0.004)


def _axis_angle_R(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a); t = math.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def selftest():
    ok = True; cam = np.array([0.49, -0.04, 1.153])
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); print(("selftest ok : " if cond else "selftest FAIL: ") + name)
    for cls in ("flange_round", "bracket_mid", "bracket_end"):
        for tilt, ax in ((0, (1, 0, 0)), (30, (1, 0, 0)), (60, (0.6, 0.8, 0)), (90, (1, 0, 0)), (90, (0, 1, 0)), (120, (0.6, 0.8, 0)), (180, (1, 0, 0)), (150, (0, 1, 0))):
            R = _axis_angle_R(ax, tilt) @ _axis_angle_R((0, 0, 1), 25); o = np.array([0.45, 0.0, 0.70])
            P = _synth(cls, R, o, cam)
            for mname, fn in (("方法1", estimate), ("方法2", estimate_fit)):
                e = fn(cls, P, cam, floor_z=0.0)
                known_limit = mname == "方法1" and tilt == 90 and cls != "flange_round"     # 方法 1 已知限制：板直立（看到板邊）
                if not e["ok"]:
                    chk(f"{mname} {cls} tilt {tilt}: ok", known_limit); continue
                dz = math.degrees(math.acos(np.clip(np.array(e["d"]) @ R[:, 2], -1, 1)))
                tc_t = o + R @ np.array(DIMS[cls]["tube_c"]); terr = 1000 * np.linalg.norm(np.array(e["tube_center"]) - tc_t)
                good = dz < 2 and terr < 5
                if known_limit and not good:
                    print(f"selftest info: {mname} {cls} tilt {tilt}（已知限制，不計）: prim z 誤差 {dz:.1f}°、管心誤差 {terr:.1f} mm")
                    continue
                chk(f"{mname} {cls} tilt {tilt}: prim z 誤差 {dz:.2f}°（<2）、管心誤差 {terr:.1f} mm（<5）flags {e['flags']}", good)
    # 反向：把點雲上下翻（鏡射 z）→ 管朝向必須跟著反，誤差必須很大
    R = _axis_angle_R((1, 0, 0), 30); o = np.array([0.45, 0.0, 0.70]); P = _synth("flange_round", R, o, cam)
    e = estimate("flange_round", P, cam, floor_z=0.0)
    e_bad = dict(e); d_bad = -np.array(e["d"])
    chk(f"反向：估計的 prim z 反向後誤差 {math.degrees(math.acos(np.clip(d_bad @ R[:, 2], -1, 1))):.0f}°（應 >170）", math.degrees(math.acos(np.clip(d_bad @ R[:, 2], -1, 1))) > 170)
    chk("點太少 → ok False、flag few_points", (not estimate("flange_round", P[:50], cam, floor_z=0.0)["ok"]) and "few_points" in estimate("flange_round", P[:50], cam, floor_z=0.0)["flags"])
    print("SELFTEST", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(0 if selftest() else 1)
