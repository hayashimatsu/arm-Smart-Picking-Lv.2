"""ISSUE-003h S2：手臂運動學預檢（純 numpy、離線、不碰 Kit）。FK／數值 DLS IK／連桿離籃牆距離。
來源：outputs/tests/ISSUE-003h/analysis/gov16_lib.py（FK 參數＝NHC12_A00.usd 6 個 PhysicsRevoluteJoint；底座／TCP＝scenes/lab_cell_g1.usda）
＋ gov16_sensitivity_sweep.py 的 stage2。機器人本體幾何（連桿／手網格、籃牆盒）取自 r5g 停住瞬間的碰撞幾何傾印，不含零件真值。
資料檔（lab/data/ISSUE-003h/）缺失 → AVAILABLE=False、ERR 記原因，stage2 回 None（呼叫端略過 S2，不擋不棄）。以 exec 共用命名空間載入（cloud_grasp._load）。"""
import json, math, os
import numpy as np

_AF_DIR = os.path.dirname(os.path.abspath(__file__))
_ISAAC = os.path.join(_AF_DIR, "data", "ISSUE-003h")                # 資料檔已入版控（F1：不依賴 gitignore 的 outputs/ symlink）
NDESC = 5                                                       # 下降段 pre→grasp 取樣點數（Gov16 量測採用值）
AVAILABLE = False; ERR = None


def qmat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _T(Rm, p):
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = p; return M


_JOINTS = [((0, 0, 0.245), (1, 0, 0, 0)), ((0, 0, 0), (-0.49999776, 0.50000226, 0.49999776, 0.50000226)),
           ((0.6, 0, 0), (0.0000012675908, -1, 0, 0)), ((0, -0.65, 0), (0.70710677, -0.70710677, 0, 0)),
           ((0, 0, 0), (0.70710677, 0.70710677, 0, 0)), ((-0.16, 0, 0), (0.70710677, 0, 0.70710677, 0))]
JT = [_T(qmat(*(np.array(q) / np.linalg.norm(q))), p) for p, q in _JOINTS]
BASE = _T(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), (0.0, -0.7, 0.3))
_L6 = _T(np.array([[-0.9999999941601326, -0.000050798816332964236, 0.00009538980405038093], [0.00005076745596022114, -0.9999999446783546, -0.00032873386357906926],
                   [0.00009540649806441842, -0.00032872901896163087, 0.9999999414174144]]).T, (-0.15705358982086182, 0.039805032312870026, 1.2326077222824097))
_TCP = _T(np.array([[-0.00005705115008155743, 0.9999999443396956, 0.000328733587953572], [0.9999999938214207, 0.000057082509930627285, -0.00009538734551051831],
                    [-0.00009540610513952853, 0.00032872814396470087, -0.9999999414177395]]).T, (-0.1570678202316888, 0.03985401280632078, 1.0836077310111665))
T6TCP = np.linalg.inv(_L6) @ _TCP


def _rz(t):
    c, s = np.cos(t), np.sin(t); return _T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), (0, 0, 0))


def fk(q):
    """[link_1..link_6 世界 4x4]、TCP 4x4"""
    M = BASE.copy(); out = []
    for k in range(6):
        M = M @ JT[k] @ _rz(q[k]); out.append(M)
    return out, out[5] @ T6TCP


def _rotvec(Rm):
    th = np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        _, V = np.linalg.eigh(Rm + Rm.T); return V[:, -1] * th
    return np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(th)) * th


def ik(Tt, q0, it=60, lam=0.02):
    """DLS 數值 IK。回 (q, 位置誤差 m, 姿態誤差 rad)"""
    q = np.array(q0, float)
    for _ in range(it):
        _, Tc = fk(q); e = np.r_[Tt[:3, 3] - Tc[:3, 3], _rotvec(Tt[:3, :3] @ Tc[:3, :3].T)]
        if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
            break
        J = np.zeros((6, 6)); h = 1e-5
        for j in range(6):
            dq = q.copy(); dq[j] += h; _, Td = fk(dq)
            J[:3, j] = (Td[:3, 3] - Tc[:3, 3]) / h; J[3:, j] = _rotvec(Td[:3, :3] @ Tc[:3, :3].T) / h
        q = q + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
    _, Tc = fk(q)
    return q, float(np.linalg.norm(Tt[:3, 3] - Tc[:3, 3])), float(np.linalg.norm(_rotvec(Tt[:3, :3] @ Tc[:3, :3].T)))


def _boxes_of(P, L, N, key):
    return {n.split("/")[-1]: (P[L == i].min(0), P[L == i].max(0)) for i, n in enumerate(N) if key in n}


def _init():
    global AVAILABLE, ERR, LIM, Q_R5G, LOCAL, WALLS, RIM, INNER
    try:
        LIM = np.radians(np.array(list(json.load(open(os.path.join(_ISAAC, "joint_limits.json"))).values()), float))
        geo = np.load(os.path.join(_ISAAC, "k11_r5g_stallgeo.npz")); N = [str(n) for n in geo["names"]]; P = geo["P"].astype(float); L = geo["L"]
        Q_R5G = geo["measured_arm"].astype(float); WALLS = _boxes_of(P, L, N, "BasketColliders")
        RIM = 0.7392; INNER = ((0.1709, -0.2389), (0.8089, 0.3691))   # 出處：r5g 停住瞬間 BasketColliders 傾印（gov21/q4_wall.json box；與 WALLS 牆盒同源，Lin 11/29 Q4-1＝B）
        Ms, _ = fk(Q_R5G)

        def local(keys, li):                                    # 世界點 → 連桿本體座標（以 r5g 停住瞬間的 FK 反轉）
            ids = [i for i, n in enumerate(N) if "ArmWithHandOnly" in n and any(k in n for k in keys)]
            Mi = np.linalg.inv(Ms[li]); return P[np.isin(L, ids)][::2] @ Mi[:3, :3].T + Mi[:3, 3]
        LOCAL = dict(link_3=local(["link_3_u"], 2), link_4=local(["link_4_r"], 3), link_5=local(["link_5_b"], 4), link_6=local(["link_6_t"], 5), hand=local(["2F_85"], 5))
        AVAILABLE = True
    except Exception as e:                                      # noqa: BLE001  資料檔缺失 → 略過 S2，不擋不棄
        ERR = repr(e)


_init()


def world_parts(q):
    Ms, _ = fk(q); idx = dict(link_3=2, link_4=3, link_5=4, link_6=5, hand=5)
    return {k: v @ Ms[idx[k]][:3, :3].T + Ms[idx[k]][:3, 3] for k, v in LOCAL.items()}


def wall_clear(Wp, names=("wall_yn",)):
    """各點到指定籃牆盒的最短距離 m（0＝碰到／侵入）"""
    return float(min(np.sqrt((np.maximum(np.maximum(lo - Wp, Wp - hi), 0.0) ** 2).sum(1)).min() for lo, hi in (WALLS[n] for n in names)))


ELBOW_ZONE_Y_PAD = 0.08                                         # M5a：肘「牆區」y 範圍＝wall_yn 牆厚往籃內外各擴這麼多 m（肘連桿半徑約 0.065 m；x 取牆盒 x 範圍）


def elbow_in_wall_zone(p):
    """M5a（純）：肘原點 p（世界 xyz）是否在 wall_yn 的牆區內（xy；與高度無關）"""
    lo, hi = WALLS["wall_yn"]
    return bool(lo[0] <= p[0] <= hi[0] and lo[1] - ELBOW_ZONE_Y_PAD <= p[1] <= hi[1] + ELBOW_ZONE_Y_PAD)


ALL_WALLS = ("wall_xn", "wall_xp", "wall_yn", "wall_yp")       # spec03-003b：來源籃四面牆（WALLS 牆盒，含牆厚；牆頂＝RIM）
HAND_VOXEL_M = 0.002                                            # 手網格點 2 mm 體素降採樣（每格留 1 點：誤差 ≤ 體素對角線 3.5 mm 的一半，點數約減半）
HAND_TCP = None                                                 # spec03-003b：剛性手（2F-85 全網格）＋ link_6 在 TCP 座標的點（TCP 之後不再有關節）


def _init_hand_tcp():
    global HAND_TCP
    if not AVAILABLE:
        return
    T = np.linalg.inv(T6TCP)
    P = np.vstack([LOCAL["hand"], LOCAL["link_6"]]) @ T[:3, :3].T + T[:3, 3]
    _, keep = np.unique(np.floor(P / HAND_VOXEL_M).astype(np.int64), axis=0, return_index=True)
    HAND_TCP = P[np.sort(keep)]


_init_hand_tcp()


def hand_world(tcp, Rm):
    """剛性手＋link_6 的世界點（TCP 位置 tcp、姿態 Rm＝cloud_grasp._qmat(quat)）"""
    return HAND_TCP @ np.asarray(Rm, float).T + np.asarray(tcp, float)


def hand_wall_mm(tcp, Rm, a, pre_m, n=NDESC, names=ALL_WALLS, z_top=None, step=0.01, far_m=0.05):
    """spec03-003b（純）：沿接近線 tcp − a·s（s 由 0 到 L）每 step 取一點，剛性手（指、指節、手掌 base_link）＋ link_6 到來源籃四面牆盒的
    最短 3D 距離 mm（0＝碰到／侵入）。L＝pre_m；給 z_top 時 L 延長到 TCP 升到 z_top（斜夾的整段斜向進出）。不需 IK（TCP 之後全是剛體）。
    撤出段走同一條線，同一個數也涵蓋撤出。整段手的 xy 外框離四面內牆都 > far_m 時直接回外框距離（下界，籃中央的件不必逐點算）。
    資料檔不可用回 None。"""
    if not AVAILABLE or HAND_TCP is None:
        return None
    tcp = np.asarray(tcp, float); a = np.asarray(a, float); Rm = np.asarray(Rm, float)
    L = float(pre_m)
    if z_top is not None and a[2] < -1e-6:
        L = max(L, (float(z_top) - tcp[2]) / -a[2])
    m = max(int(n), int(math.ceil(L / step)) + 1)
    S = tcp[None, :] - a[None, :] * np.linspace(0.0, L, m)[:, None]
    H = HAND_TCP @ Rm.T
    x0, x1 = WALLS["wall_xn"][1][0], WALLS["wall_xp"][0][0]; y0, y1 = WALLS["wall_yn"][1][1], WALLS["wall_yp"][0][1]
    gap = min(S[:, 0].min() + H[:, 0].min() - x0, x1 - S[:, 0].max() - H[:, 0].max(), S[:, 1].min() + H[:, 1].min() - y0, y1 - S[:, 1].max() - H[:, 1].max())
    if set(names) == set(ALL_WALLS) and gap > far_m:
        return round(1000.0 * float(gap), 2)
    # P-time（等價加速，結果逐位元不變）：原本每一步對整個手（約 3700 點）× 每面牆都算一次點到牆盒的距離。現在先用手的外框算每個（步、牆）的
    # 距離下界（外框內的點到牆盒的距離一定 ≥ 外框到牆盒的距離；浮點加減乘開根都單調，所以下界不會高估；再乘 (1 − 1e-9) 當保險），
    # 由近到遠處理，下界已經 > 目前最小值的（步、牆）一定不是最小值 → 跳過；沒跳過的用和原本完全相同的運算式算（同樣的 H + p、同樣的逐點公式）。
    # 最小值是「同一批浮點數裡的最小」，所以輸出和逐步全算完全相同（不降採樣、不改門檻、不用容許誤差）。
    lo_hi = [WALLS[n] for n in names]; los = np.array([w[0] for w in lo_hi], float); his = np.array([w[1] for w in lo_hi], float)
    A_lo = S + H.min(0); A_hi = S + H.max(0)                                                       # (m, 3) 每一步手外框的兩個角
    dd = np.maximum(np.maximum(los[None] - A_hi[:, None], A_lo[:, None] - his[None]), 0.0)           # (m, 牆, 3)
    lb_mm = 1000.0 * np.sqrt((dd * dd).sum(2)) * (1.0 - 1e-9)                                       # (m, 牆) 下界 mm
    best = 9e9
    for flat in np.argsort(lb_mm, axis=None, kind="stable"):
        i, w = divmod(int(flat), lb_mm.shape[1])
        if lb_mm[i, w] > best:
            break
        Wp = H + S[i]; lo, hi = lo_hi[w]
        best = min(best, 1000.0 * float(np.sqrt((np.maximum(np.maximum(lo - Wp, Wp - hi), 0.0) ** 2).sum(1)).min()))
    return round(float(best), 2)


def hand_extent(Rm, z_below=None):
    """spec03-003b（純）：剛性手＋link_6 相對 TCP 的世界軸向範圍 (xmin, xmax, ymin, ymax) m；z_below＝只取比 TCP 高不超過這麼多的點（None＝全部）"""
    P = HAND_TCP @ np.asarray(Rm, float).T
    if z_below is not None:
        P = P[P[:, 2] <= float(z_below)]
    if not len(P):
        return (0.0, 0.0, 0.0, 0.0)
    return (float(P[:, 0].min()), float(P[:, 0].max()), float(P[:, 1].min()), float(P[:, 1].max()))


def _elbow_rec(rec, q, W, names):
    """M5a：把這個 q 的 link_3 離牆距與肘高併入 rec（l3 取最小、elbow_z 取牆區內最低）"""
    rec["l3"] = min(rec["l3"], 1000 * wall_clear(W["link_3"], names))
    e = fk(q)[0][2][:3, 3]
    if elbow_in_wall_zone(e) and (rec["elbow_z"] is None or e[2] < rec["elbow_z"]):
        rec["elbow_z"] = float(e[2])


ELBOW_SWEEP_STEP_M = 0.03                                      # M5a：肘延伸掃描沿接近線每隔這麼多 m 取一點（pre 點之上到 z_top）


def stage2(tcp, Rm, a, pre_m, q0=None, names=("wall_yn",), z_top=None):
    """下降段 NDESC 點數值 IK → link_3（肘）／link_4/5/6 離 −Y 牆最小距 mm、手網格侵入 mm、IK 殘差；資料檔不可用回 None。
    M5a：l3＝link_3_u 網格（LOCAL["link_3"]）離牆盒的最短距 mm（0＝碰／侵入）；elbow_z＝肘原點（fk(q)[2] 平移）在牆區（elbow_in_wall_zone）內的最低高度 m
    （整段都不在牆區＝None；只記錄不判定，判定用 l3）。"""
    if not AVAILABLE:
        return None
    q = Q_R5G.copy() if q0 is None else np.array(q0, float)
    rec = dict(l3=9e9, l4=9e9, l5=9e9, l6=9e9, hand_intr_mm=-1.0, pos_mm=0.0, rot_deg=0.0, elbow_z=None)
    q_pre = None
    for s in np.linspace(0, 1, NDESC):
        q, pe, re = ik(_T(Rm, tcp - a * pre_m * (1 - s)), q); W = world_parts(q)
        if q_pre is None:
            q_pre = q.copy()
        _elbow_rec(rec, q, W, names)
        for k, kk in (("l4", "link_4"), ("l5", "link_5"), ("l6", "link_6")):
            rec[k] = min(rec[k], 1000 * wall_clear(W[kk], names))
        H = W["hand"]; out = ~((H[:, 0] > INNER[0][0]) & (H[:, 0] < INNER[1][0]) & (H[:, 1] > INNER[0][1]) & (H[:, 1] < INNER[1][1]))
        if out.any():
            rec["hand_intr_mm"] = max(rec["hand_intr_mm"], 1000 * float((RIM - H[out, 2]).max()))
        rec["pos_mm"] = max(rec["pos_mm"], 1000 * pe); rec["rot_deg"] = max(rec["rot_deg"], math.degrees(re))
    rec["lim_ok"] = bool(np.all(q >= LIM[:, 0]) and np.all(q <= LIM[:, 1]))
    rec["l3_desc"] = rec["l3"]                                       # 只含 pre→夾點的 l3（M5a 之前的取樣範圍；供對照）
    a_ = np.asarray(a, float)
    if z_top is not None and a_[2] < -1e-6:                          # M5a：斜進出的整段（TCP 升到 z_top）肘離牆；不看 IK 殘差（實機照樣朝目標走，肘會被牽到牆邊），只記肘／link_3 距離
        L = max(float(pre_m), (float(z_top) - float(np.asarray(tcp, float)[2])) / -a_[2]); n = int(math.ceil((L - pre_m) / ELBOW_SWEEP_STEP_M))
        qs = q_pre
        for d in np.linspace(pre_m, L, n + 1)[1:]:
            qs, _, _ = ik(_T(Rm, tcp - a * d), qs); _elbow_rec(rec, qs, world_parts(qs), names)
    return {k: (round(v, 4 if k == "elbow_z" else 1) if isinstance(v, float) else v) for k, v in rec.items()}


def fk_constants():
    """0b-B03：匯出 FK 常數（JT 六關節固定變換、BASE 基座世界變換、T6TCP link_6→TCP）的副本，供 features/motion/arm_pose.py 當預設值。只新增、不改上面任何函式。"""
    return dict(JT=[m.copy() for m in JT], BASE=BASE.copy(), T6TCP=T6TCP.copy())
