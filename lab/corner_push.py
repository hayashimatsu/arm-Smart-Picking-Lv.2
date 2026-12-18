"""M2b-r3 角落立板件「推倒」最後手段（DECISIONS #24(m)；GOAL §3 第 2 點「最後手段擾動」）。純幾何＋觸發判斷＋路徑點，不碰模擬器，不讀真值。

用法：由 features/grasp/live_pick.py 的 cp_lib() 以 exec 載入（共用命名空間，和 cloud_grasp 一樣）；每個函式第一個參數 cg ＝ lab/cloud_grasp.py 的命名空間（cgl_lib()）。
只用點雲量到的東西（pose_from_cloud 的 plate_end／管軸／管心）、籃內框／牆高、手的固定幾何（HAND）、FK／IK（arm_fk）。

動作（#24(m) ①，數字全照決定紀錄）：閉爪、指盒下緣＝plate_end.top_z − 15 mm、手在板的牆側（板被推倒方向的反面），手往基座傾 30–35°，
水平朝基座推 45 mm（0.10 m/s）→ 停 0.5 s → 上提 → 就地重看 → 走既有 A／W。
  「沿管軸往外離板背約 24 mm」的量法（Hub 離線數字 L3 +6.2、手離牆 12.9 mm 只有這個量法對得上）：指盒（沿推向的 fw）遠側面離板背面 24 mm
  ＝ TCP 離板背 24 mm − HAND["fw"]/2。閉合軸 c ⟂ 推向（兩指並排的 62 mm 寬面頂在板上，板寬 ~57 mm）。
"""
import math

import numpy as np

# ---- #24(m) 的數字（Lin 2026-12-18；不自行改）
TIP_BELOW_TOP_M = 0.015      # ① 指盒下緣 = plate_end.top_z − 15 mm
BOX_FAR_M = 0.024            # ① 指盒遠側面離板背約 24 mm（量法見檔頭）
LEAN_DEGS = (32.5, 30.0, 35.0)   # ① 手往基座傾 30–35°：先試中間值，過不了牆／IK 再試兩端（都在 30–35 內）
PUSH_M = (0.045, 0.060)      # ① 第 1 次推 45 mm；③ 第 2 次推 60 mm
PUSH_SPEED = 0.10            # ① 0.10 m/s
DWELL_S = 0.5                # ① 停 0.5 s
TOP_ABOVE_TUBE_MIN_M = 0.040     # ② 板尾頂比管頂高 ≥ 40 mm
WALL_MAX_M = 0.030           # ② 離兩面牆 ≤ 30 mm
FALL_LEN_M = 0.105           # ② 倒下範圍（往基座）長
FALL_WID_M = 0.060           # ② 倒下範圍寬
FALL_NB_H_M = 0.005          # ② 範圍內鄰件高於籃底超過這個就不推
PER_PART_MAX = 2             # ③ 每件 ≤ 2 次
PER_RUN_MAX = 2              # ③ 整場 ≤ 2 次
MOVED_MIN_M = 0.010          # ③ 推完管心移動 < 10 mm 算失敗 1 次
FAILS_MIN = 3                # ② 同件失敗 ≥ 3 次
REJECT_OK = ("L3", "L4", "S2")   # ② nothing_graspable 的拒絕全是這些
# ---- 路徑檢查門檻（任務卡）
IK_POS_MAX_MM = 1.0          # S2 IK 殘差（和 cloud_grasp._s2_check 同）
IK_ROT_MAX_DEG = 0.5
L3_MIN_MM = 0.0              # L3 餘裕 ≥ 0
HAND_WALL_MIN_MM = 8.0       # 手離牆 ≥ 8 mm（和 cloud_grasp.M_HAND_WALL_MM 同）
STEP_M = 0.005               # 路徑取樣間距（推動段）
NDESC = 6                    # 下降／上提段取樣點數


# ---------------------------------------------------------------- 觸發（純）
def wall_gaps(pts, inner, tube_center=None):
    """該件離四面內牆的距離 m（西 xn、東 xp、南 yn、北 yp）：own＝它自己的點（p1 分位，量到實體最靠牆處）；center＝管心（給記錄）。
    inner = ((x0, y0), (x1, y1))。"""
    P = np.asarray(pts, float)
    lo = lambda v: float(np.percentile(v, 1))
    hi = lambda v: float(np.percentile(v, 99))
    own = dict(xn=lo(P[:, 0]) - inner[0][0], xp=inner[1][0] - hi(P[:, 0]), yn=lo(P[:, 1]) - inner[0][1], yp=inner[1][1] - hi(P[:, 1]))
    cen = None
    if tube_center is not None:
        c = np.asarray(tube_center, float)
        cen = dict(xn=float(c[0] - inner[0][0]), xp=float(inner[1][0] - c[0]), yn=float(c[1] - inner[0][1]), yp=float(inner[1][1] - c[1]))
    return own, cen


def two_walls_near(own_gaps, max_m=WALL_MAX_M):
    """離牆 ≤ max_m 的牆有 ≥ 2 面（角落）"""
    near = [k for k, v in own_gaps.items() if v <= max_m]
    return len(near) >= 2, near


def reject_codes(rec):
    """該件這一輪的拒絕碼集合：why_counts 的鍵；S2 擋掉（s2_deferred）算 'S2'。rec = cloud_log tried 的一筆（或有 why_counts／s2_deferred 的 dict）。"""
    codes = set((rec.get("why_counts") or {}).keys())
    if rec.get("s2_deferred"):
        codes.add("S2")
    return codes


def fall_zone(plate_xy, push_h, length_m=FALL_LEN_M, width_m=FALL_WID_M):
    """倒下範圍：從板中心往推向（基座）延伸 length_m、寬 width_m 的矩形 → (起點 xy, 單位推向 h, 單位橫向 w)"""
    h = np.asarray(push_h, float)[:2]; h = h / np.linalg.norm(h)
    return np.asarray(plate_xy, float)[:2], h, np.array([-h[1], h[0]])


def fall_zone_blockers(nb_pts, plate_xy, push_h, floor_z, length_m=FALL_LEN_M, width_m=FALL_WID_M, h_m=FALL_NB_H_M):
    """倒下範圍內鄰件點（高於籃底 h_m）的個數。nb_pts＝別件的點（不含自己）。"""
    if nb_pts is None or len(nb_pts) == 0:
        return 0
    P = np.asarray(nb_pts, float)
    o, h, w = fall_zone(plate_xy, push_h, length_m, width_m)
    rel = P[:, :2] - o
    s = rel @ h; t = rel @ w
    return int(((s >= 0.0) & (s <= length_m) & (np.abs(t) <= width_m / 2) & (P[:, 2] > float(floor_z) + h_m)).sum())


def push_dir(plate_xy, base_xy):
    """水平朝基座的單位向量（3D，z=0）"""
    h = np.asarray(base_xy, float)[:2] - np.asarray(plate_xy, float)[:2]
    return np.array([h[0] / np.linalg.norm(h), h[1] / np.linalg.norm(h), 0.0])


def trigger(e, pts, nb_pts, inner, floor_z, base_xy, fails=0, rec=None, n_part=0, n_run=0):
    """② 觸發判斷（全部成立才推）。回 dict(push, why, **數值)。
    e＝pose_from_cloud.estimate（bracket_end）；pts＝該件點雲；nb_pts＝別件點雲（合併）；rec＝該件這輪的 cloud_log tried 筆（有 why_counts／s2_deferred）；
    fails＝該件已失敗次數；n_part／n_run＝已推次數（③ 上限：每件 ≤ 2、整場 ≤ 2）。
    why：不推的第一個原因（'ok' 才推）；'neighbor' 時另標 queue_tail（排隊末等鄰件清空，不是放棄）。"""
    out = dict(push=False, why=None, fails=int(fails), n_part=int(n_part), n_run=int(n_run))
    if n_part >= PER_PART_MAX:
        out["why"] = "per_part_cap"; return out
    if n_run >= PER_RUN_MAX:
        out["why"] = "per_run_cap"; return out
    codes = reject_codes(rec or {}); out["reject_codes"] = sorted(codes)
    all_l = bool(codes) and codes <= set(REJECT_OK)
    out["all_rejects_l3l4s2"] = all_l
    if not (fails >= FAILS_MIN or all_l):
        out["why"] = "not_stuck"; return out
    if not e or not e.get("ok") or e.get("cls") != "bracket_end":
        out["why"] = "no_estimate"; return out
    d = np.asarray(e["tube_axis"], float); out["axis_dz"] = round(float(d[2]), 3)
    if abs(float(d[2])) > cg_T_DZ:
        out["why"] = "tube_not_horizontal"; return out
    pe = e.get("plate_end")
    if not pe:
        out["why"] = "no_plate_end"; return out
    tt = pe.get("tube_top_z")
    if tt is None:
        out["why"] = "no_tube_top"; return out
    out["top_above_tube_mm"] = round(1000 * (pe["top_z"] - tt), 1)
    if pe["top_z"] - tt < TOP_ABOVE_TUBE_MIN_M:
        out["why"] = "plate_not_tall"; return out
    own, cen = wall_gaps(pts, inner, e.get("tube_center"))
    ok2, near = two_walls_near(own)
    out["wall_own_mm"] = {k: round(1000 * v, 1) for k, v in own.items()}; out["wall_center_mm"] = None if cen is None else {k: round(1000 * v, 1) for k, v in cen.items()}
    out["walls_near"] = near
    if not ok2:
        out["why"] = "not_in_corner"; return out
    h = push_dir(pe["c_xy"], base_xy)
    nb = fall_zone_blockers(nb_pts, pe["c_xy"], h, floor_z)
    out["fall_zone_nb_pts"] = nb
    if nb > 0:
        out["why"] = "neighbor"; out["queue_tail"] = True; return out
    out["why"] = "ok"; out["push"] = True
    return out


cg_T_DZ = 0.35               # 管軸近水平（和 cloud_grasp.T_DZ_MAX 同；那邊的 T 夾法也用這個定義「立板」）


# ---------------------------------------------------------------- 路徑（純）
def _lerp_pts(a, b, step):
    a = np.asarray(a, float); b = np.asarray(b, float); n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
    return [a + (b - a) * (i / n) for i in range(n + 1)]


def push_pose(cg, plate_end, base_xy, floor_z, lean_deg):
    """起點 TCP、閉合軸 c、接近軸 a、四元數。手往基座傾 lean_deg（手頂朝基座、指尖朝牆側）；c ⟂ 推向（水平）；
    指盒（兩指閉合）下緣 = top_z − 15 mm；指盒遠側面離板背 24 mm。"""
    HAND = cg["HAND"]; pe = plate_end
    pc = np.array([pe["c_xy"][0], pe["c_xy"][1], 0.0]); h = push_dir(pc, base_xy)
    b = math.radians(lean_deg)
    a = np.array([0.0, 0.0, -1.0]) * math.cos(b) - h * math.sin(b)
    c = np.array([-h[1], h[0], 0.0]); c = c - a * float(c @ a); c = c / np.linalg.norm(c)
    q, yaw, tsg = cg["hand_quat"](list(c), list(a))
    tcp = pc - h * (pe["t"] / 2 + BOX_FAR_M - HAND["fw"] / 2)
    tcp[2] = pe["top_z"] - TIP_BELOW_TOP_M + 0.05
    for _ in range(6):
        k = cg["_corners"](cg["_boxes"](tcp, c, a, 0.0, 0.0))
        tcp[2] += (pe["top_z"] - TIP_BELOW_TOP_M) - float(k[:, 2].min())
    return tcp, c, a, q, h, tsg


def plan_push(cg, e, floor_z, inner, rim, base_xy, push_m=PUSH_M[0], lean_degs=LEAN_DEGS):
    """① 的路徑：P0（板牆側正上方、手在牆頂之上）→ P1（下降到指盒下緣 top_z−15 mm）→ P2（水平朝基座推 push_m）→ P3（原地上提回 P0 高度）。
    每個取樣點驗：S2 IK 殘差（位置 ≤ 1 mm、姿態 ≤ 0.5°、關節在限內）、連桿離 −Y 牆（s2_link_margin）、手網格不侵入籃牆（hand_intr）、
    L3（閉爪指盒角點離四面內牆餘裕 ≥ 0）、手離牆 ≥ 8 mm（arm_fk.hand_wall_mm，四面牆）、指尖離籃底 > 0。
    回 dict(ok, why, lean_deg, points（世界 TCP 路徑點）, quat, a, c, push_dir, push_m, speed, dwell_s, metrics, tried)；全部傾角都過不了＝ok False 並附 tried 的數字。"""
    pe = (e or {}).get("plate_end")
    if not pe:
        return dict(ok=False, why="no_plate_end")
    AF = cg["AF"]; HAND = cg["HAND"]
    if not AF["AVAILABLE"]:
        return dict(ok=False, why="no_arm_fk")
    tried = []; best = None
    for lean in lean_degs:
        tcp0, c, a, q, h, tsg = push_pose(cg, pe, base_xy, floor_z, lean)
        Rm = cg["_qmat"](q)
        z_hi = max(float(tcp0[2]) + HAND["pre_m"], float(rim) + cg["HAND_SWEEP_ABOVE_RIM_M"])
        P0 = tcp0.copy(); P0[2] = z_hi
        P2 = tcp0 + h * float(push_m); P3 = P2.copy(); P3[2] = z_hi
        seg = _lerp_pts(P0, tcp0, (z_hi - tcp0[2]) / (NDESC - 1)) + _lerp_pts(tcp0, P2, STEP_M)[1:] + _lerp_pts(P2, P3, (z_hi - tcp0[2]) / (NDESC - 1))[1:]
        m = dict(lean_deg=lean, tilt_deg=round(float(tsg), 2), ik_pos_mm=0.0, ik_rot_deg=0.0, l3_mm=9999.0, hand_wall_mm=9999.0, tip_floor_mm=9999.0, link_mm=9999.0, hand_intr_mm=-1.0, lim_ok=True)
        thr = cg["s2_link_margin"](dict(tilt_deg=tsg))
        qj = AF["Q_R5G"].copy()
        for p in seg:                                                          # IK 連續追蹤（每點以上一點的解起算＝實機的連續運動）
            qj, pe_, re_ = AF["ik"](AF["_T"](Rm, p), qj)
            W = AF["world_parts"](qj)
            m["ik_pos_mm"] = max(m["ik_pos_mm"], 1000 * float(pe_)); m["ik_rot_deg"] = max(m["ik_rot_deg"], math.degrees(float(re_)))
            for kk in ("link_4", "link_5", "link_6"):
                m["link_mm"] = min(m["link_mm"], 1000 * AF["wall_clear"](W[kk], ("wall_yn",)))
            H = W["hand"]; out = ~((H[:, 0] > inner_af(AF)[0][0]) & (H[:, 0] < inner_af(AF)[1][0]) & (H[:, 1] > inner_af(AF)[0][1]) & (H[:, 1] < inner_af(AF)[1][1]))
            if out.any():
                m["hand_intr_mm"] = max(m["hand_intr_mm"], 1000 * float((AF["RIM"] - H[out, 2]).max()))
            m["lim_ok"] = bool(m["lim_ok"] and np.all(qj >= AF["LIM"][:, 0]) and np.all(qj <= AF["LIM"][:, 1]))
            K = cg["_corners"](cg["_boxes"](p, c, a, 0.0, 0.0))
            low = K[K[:, 2] < float(rim)]
            if len(low):
                inn = np.minimum.reduce([low[:, 0] - inner[0][0], inner[1][0] - low[:, 0], low[:, 1] - inner[0][1], inner[1][1] - low[:, 1]])
                m["l3_mm"] = min(m["l3_mm"], 1000 * float(inn.min()))
            m["tip_floor_mm"] = min(m["tip_floor_mm"], 1000 * (float(K[:, 2].min()) - float(floor_z)))
            hw = AF["hand_wall_mm"](p, Rm, np.array([0.0, 0.0, -1.0]), 0.0, n=1, z_top=None)
            if hw is not None:
                m["hand_wall_mm"] = min(m["hand_wall_mm"], hw)
        hw_up = AF["hand_wall_mm"](tcp0, Rm, np.array([0.0, 0.0, -1.0]), HAND["pre_m"], z_top=z_hi)       # 垂直下降／上提整條線（含手掌）
        if hw_up is not None:
            m["hand_wall_mm"] = min(m["hand_wall_mm"], hw_up)
        hw_up2 = AF["hand_wall_mm"](P2, Rm, np.array([0.0, 0.0, -1.0]), HAND["pre_m"], z_top=z_hi)
        if hw_up2 is not None:
            m["hand_wall_mm"] = min(m["hand_wall_mm"], hw_up2)
        bad = []
        if m["ik_pos_mm"] > IK_POS_MAX_MM or m["ik_rot_deg"] > IK_ROT_MAX_DEG or not m["lim_ok"]:
            bad.append("S2_IK")
        if m["link_mm"] < thr or m["hand_intr_mm"] > 0:
            bad.append("S2_link")
        if m["l3_mm"] < L3_MIN_MM:
            bad.append("L3")
        if m["hand_wall_mm"] < HAND_WALL_MIN_MM:
            bad.append("L4")
        if m["tip_floor_mm"] <= 0.0:
            bad.append("floor")
        m = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}; m["bad"] = bad; tried.append(m)
        if not bad:
            best = dict(ok=True, why=None, lean_deg=lean, points=[[float(v) for v in p] for p in (P0, tcp0, P2, P3)], quat=[float(v) for v in q], a=[float(v) for v in a], c=[float(v) for v in c],
                        push_dir=[float(v) for v in h], push_m=float(push_m), speed=PUSH_SPEED, dwell_s=DWELL_S, metrics=m, tried=tried)
            break
    if best is None:
        return dict(ok=False, why="path_check:" + "/".join(sorted({b for t in tried for b in t["bad"]})), tried=tried)
    return best


def inner_af(AF):
    return AF["INNER"]


# ---------------------------------------------------------------- 推完判定（純）
def moved_result(center_before, center_after, min_m=MOVED_MIN_M):
    """③ 推完管心移動量 mm 與結果：< 10 mm 算失敗（失敗 1 次）。看不到推後的件（center_after None）→ 'not_seen'（不算失敗，照既有流程重看）。"""
    if center_after is None:
        return dict(moved_mm=None, result="not_seen", fail=False)
    mv = float(np.linalg.norm(np.asarray(center_after, float) - np.asarray(center_before, float)))
    return dict(moved_mm=round(1000 * mv, 1), result="moved" if mv >= min_m else "not_moved", fail=bool(mv < min_m))


def next_push_m(n_part_done):
    """③ 第 1 次推 45 mm、第 2 次推 60 mm"""
    return PUSH_M[min(int(n_part_done), len(PUSH_M) - 1)]


class PushBudget:
    """③ 上限記帳：每件 ≤ 2 次、整場 ≤ 2 次。key＝件的位置鍵（2 cm 格；同一件推後會移動，所以用「推前位置」配對在 live_pick 另處理）。"""
    def __init__(self):
        self.n_run = 0; self.by_part = {}; self.log = []

    def count(self, key):
        return self.by_part.get(key, 0)

    def add(self, key):
        self.n_run += 1; self.by_part[key] = self.by_part.get(key, 0) + 1
