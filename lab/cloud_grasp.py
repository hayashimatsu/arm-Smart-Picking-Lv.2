"""lab/cloud_grasp.py -- task-11（執行官 (idxL)G3-Executor(3) bc230ad0）：只用 view A 點雲選夾法、算夾點。
S0 2026-11-16 00:10；更正 1 2026-11-16 12:xx（規則處置表，Lin 11/16「沒有東西是夾不起來的」）。sort() 由 P["cloud_grasp"] 開關呼叫（預設關）。只限模擬內。

輸入：一個 track 的遮罩點雲（世界座標）＋YOLO 類別＋相機位置＋籃底高度＋鄰件點雲＋籃內框／牆頂。
輸出：夾法、TCP、閉合軸 c、接近軸 a、手的四元數／yaw／手斜、開口；每個候選為什麼沒過（帶規則代碼）。
**不讀 CAD 常數、不讀真值**（Lin 11/15 D5）：
  - 姿態與尺寸全部來自 lab/pose_from_cloud.estimate()（meas）；量不到就照實標（開口張到夾爪最大），不拿 CAD 補。
  - 夾爪尺寸（HAND）是機器人本身；從 grasp_catalog 只借 hand_quat／tilt_about／HAND／TILT_MAX_DEG，不讀 PART。
夾法順序（catalog select_modes ＋ task-04 覆蓋表第一順位，用估出的傾角／板在上），最後一律加 "D"（退路）：
  flange：傾角 ≤150 → [A, D]；>150 → [C, D]
  mid  ：板在上且傾角 >135 → [B, A, D]；否則 [A, B, D]
  end  ：傾角 >150 → [W, A, D]；否則 [A, W, D]
  姿態估不出 → [D]。
  "D"＝直下夾點雲中心（不用 CAD、不用姿態）：TCP xy＝點雲重心、高度＝頂面與籃底的中間、閉合方向每 30° 一個、開口＝點雲沿閉合方向的寬（p2–p98）＋20 mm。
**規則處置（task-11 更正 1、更正 2／task-14）：只有下面幾條可以拒絕候選（＝讓零件「這輪不夾」）**，拒絕原因都帶代碼：
  L1  只繞閉合軸斜：閉合軸一律水平（候選本身就這樣產生）；夾法 B 要管軸水平（閉合軸＝管軸）→ 不水平記 "L1"
  L2  指尖不低於籃底（指墊掃過的方塊最低角 ≥ 籃底 − 1 mm）
  L3  指墊不出籃牆（牆頂以下在籃內框裡）＋基線 features/grasp/reach_table.finger_wall_clear ≥ 0
  L4  spec03-003b：剛性手（指、指節、手掌 base_link）＋link_6 沿接近／撤出線到來源籃四面牆盒的 3D 距離 ≥ M_HAND_WALL_MM（lab/arm_fk.hand_wall_mm）
  L5  spec03-003b：兩指墊閉合區內的鄰件點離來源籃內牆 < NB_WALL_M（那件會被一起夾起、上提時貼牆）
  REV 手頂背基座（反方向）且 task-04 帶號表這格這個角度做不到（Lin 11/16：「往反方向的才需要判斷為先不夾」）；正方向不設 45° 上限
  T60 |手斜| 超出帶號表的 ±60° 範圍（表外）
其他都只記錄或排序，不拒絕：自身點（指墊吃進自己的點）→ 排序（少的優先、記數量）；鄰件點 → 排序（少的優先、記數量）；
開口量不到或比夾爪最大還寬 → 張到最大、記錄；夾法 C 量不到孔徑 → 沒有 C 候選，但還有 D。
件內排序：夾法順位 → 自身點數 → 鄰件點數 → |手斜|。
一輪（plan_round）：先排「沒被延後的、上一輪沒估到的」，再依 view A 頂面高度（高的先）；延後的件（追蹤幀數 <3）排最後但仍會估；失敗過的件不延後，照 fail_ledger 換夾法並以 T4 排序，失敗滿 MAX_ATTEMPTS（3）次才放棄（gave_up，ISSUE-003c）。
  依序估到找到第一件有可行候選的就停；沒找到就繼續估下一件，直到全部估完或時間預算用完；回傳沒估到的件，下一輪先估它們。
    python3 lab/cloud_grasp.py --selftest
"""
import dataclasses, math, os, sys, threading, time
import numpy as np

_CG_DIR = os.path.dirname(os.path.abspath(__file__))           # exec 共用命名空間：載入時就存（CLAUDE.md）
_ROOT = os.path.dirname(_CG_DIR)


def _load(path, name):
    g = {"__file__": path, "__name__": name}
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), g); return g


PFC = _load(os.path.join(_CG_DIR, "pose_from_cloud.py"), "pose_from_cloud_cg")
_GC = _load(os.path.join(_CG_DIR, "grasp_catalog.py"), "grasp_catalog_cg")
HAND = dict(_GC["HAND"]); TILT_MAX = float(_GC["TILT_MAX_DEG"]); hand_quat = _GC["hand_quat"]; tilt_about = _GC["tilt_about"]
_RT = _load(os.path.join(_ROOT, "features", "grasp", "reach_table.py"), "reach_table_cg")
finger_wall_clear = _RT["finger_wall_clear"]
del _GC                                                         # 不留 catalog 的命名空間（裡面有 PART）
SS = _load(os.path.join(_CG_DIR, "select_snapshot.py"), "select_snapshot_cg")   # ISSUE-001d：k{n}_select.npz 背景快照
REJECTED_FINGERS_MAX = 32                                       # ISSUE-001d：每件最多記幾個 L2/L3 被拒候選的指墊（只記錄）

# ISSUE-003h S2：選件後的手臂 IK 離牆預檢。常數皆為機器人／實機量到的值，不是點數門檻。
M_WALL_MM = 1.0          # S2 連桿 link_4/5/6 離 −Y 籃牆最小距（mm）。來源：r5g 實機成功時 link_5 離牆 1.4 mm → 取 1.0 mm 為下限
S2_SCAN_MAX = 20         # S2 依 _pick_key 順序最多檢查幾件（取代舊「只查前 K 件」上限，Lin 11/29 Q4-2 已刪該常數）。
                         # 依據：S1 量到 stage2 最大 7.1 ms／次 → 20 件最壞約 142 ms（計算）＝5 s／件預算的 2.8%
ENABLE_S2 = True        # S2：False＝舊行為（供反向檢查）
ENABLE_L4 = True        # spec03-003b L4：剛性手＋link_6 離四面籃牆（arm_fk.hand_wall_mm）；False＝舊行為（只供反向檢查）
M_HAND_WALL_MM = 8.0    # spec03-003b：基線 k34 規劃時手掌離 xp 牆頂 3.3 mm（arm_fk.hand_wall_mm 量到）實際仍貼牆 99 幀 → 3.3 不夠；取 8 mm
S2_TILT_DEG = 30.0       # spec03-003b：|手斜| ≥ 這個角度算斜夾
M_LINK_WALL_TILT_MM = 25.0   # spec03-003b：斜夾的 S2 連桿離牆門檻（見 s2_link_margin）
M_ELBOW_WALL_MM = 0.0   # M5a：S2 肘部（link_3_u 網格）離 −Y 牆最小距門檻 mm（arm_fk.stage2 的 l3）。0.0＝只記錄 l3、不多擋任何候選（l3 恆 ≥ 0）。
                        # 為什麼是 0：離線 l3 分不開「實機撞牆」與「沒撞」的 cycle——332 個 cycle 中 3 個撞牆的預測 l3＝41.2／51.7／8.9 mm，
                        # 要全擋需 > 51.7 mm，會多擋 11／329 個沒撞的、且與最近一個沒撞（52.4 mm）只差 0.7 mm、0 餘裕（tools/probe_m5a_pred_vs_real.py）。
                        # 實機肘撞牆發生在進場／轉向途中，不在 S2 取樣的 pre→夾點。要不要定正數門檻等 Lin／父 agent 決定。
ENABLE_L5 = True        # spec03-003b L5：閉合區內的鄰件點離牆 < NB_WALL_M → 拒絕（會被一起夾起而貼牆）；False＝舊行為（反向檢查）
NB_WALL_M = 0.040        # spec03-003b：20 mm 在 132834／131922 仍夾到貼牆鄰件（閉合時鄰件被推向牆）→ 40 mm
NB_SLAB_W_M = 0.0        # 閉合區沿指寬方向加寬（量到：加寬 10 mm 在 104957_k1 等舊場景擋光所有候選 → 0）
OWN_NEAR_WALL_M = None   # 目標自身點離牆 < 這個值時閉合區內不得有任何鄰件點（量到：30／15 mm 都讓 104957_k12、105430_k14 無候選 → 關）
HAND_SWEEP_ABOVE_RIM_M = 0.08   # spec03-003b：L4 沿手軸掃到 TCP 高於牆頂 80 mm（斜 45° 時手側邊點比 TCP 低約 50 mm）
# spec03-003b 量到：S2 的 link_4/5 走無約束 DLS IK（r5g 初值）；改查四面牆時 105303_k3 下降取樣收斂到超限分支（關節 702°／−992°、
# lim_ok False）→ link_4 假碰 xn（實際夾取姿態離 xn 148 mm）而誤延後。故 S2 連桿維持原量測行為（只 −Y 牆），四面牆由 IK-free 的 L4 負責。
AF = _load(os.path.join(_CG_DIR, "arm_fk.py"), "arm_fk_cg")    # FK／IK／連桿離牆（資料檔缺失 → AF["AVAILABLE"] False，S2 略過）

SWEEP = np.arange(0.0, 0.1001, 0.02)                            # 接近段 0–100 mm 每 20 mm 一個指墊位置
C_DEPTH = 0.030                                                 # 夾法 C 伸進孔的深度：task-04 單件 GUI 實測選定（夾法參數，不是零件尺寸）
# runB1:FB4-depth：夾法 C 不再用上面這個固定深度（C_DEPTH 只剩夾法 M 沿用）；C 的指尖沿接近軸伸到「型心再深 C_PAST_CEN」
C_PAST_CEN = 0.005       # runB1:FB4-depth：指尖比型心再深多少（夾法參數＝型心估計誤差的包絡：k4／k5 實測 1.2–2.5 mm、管壁全遮退路 5.2 mm）；量不到型心退回指墊長一半
C_CONTOUR_DEG = 15.0     # runB1:FB4-contour：閉合軸離水平等高線 ±(n×ẑ) 這個角度內算「等高夾」（排序參數）
C_DOWNHILL_MM = 5.0      # runB1:FB4-contour：TCP 沿上坡方向比盤心低超過這個量算「夾下坡低處」（排序：只在沒有別的可行候選時才選）
YAW_AVOID = (15.0, -15.0, 30.0, -30.0)   # runB1:FB3-yaw：斜躺件／bracket_mid 的整手繞鉛直軸轉角（避鄰件與反方向；排序時沒轉的優先）
PALM_VOX = 0.005         # runB1:FB3-yaw：手掌／指節（指墊以上的剛性手網格）體素邊長（量測解析度）
SIDE_CLR_M = 0.010       # runB1:FB3-rank：指墊外側再寬這麼多內有鄰件點＝那一側被夾住（夾爪張開時會推到）
SIDE_MIN_PTS = 5         # runB1:FB3-rank：一側至少幾個鄰件點才算（點數門檻，濾雜點）
# M2b（DECISIONS #24 主刀路線；任務卡 T／W）：夾法 T（板厚夾）與 W 滑動的夾法參數（幾何與手的關係，不是零件尺寸；板厚、板尾頂高全從點雲量）
T_DZ_MAX = 0.35          # T：管軸 |d_z| ≤ 此值（立板）才出候選
T_TIP_BELOW_TOP_M = 0.022    # T：指尖在量到的板尾頂高之下多少（指墊吃進板的深度，最深的一檔；任務卡「約 22 mm」）
T_TIP_DEPTHS_M = (0.022, 0.016, 0.010)   # T：指尖吃進板的深度各檔（深的先、同分時先出；L4 手掌離牆頂 < 8 mm 的角落件，手要抬高才過：量到 s1 #14 22 mm 檔 hw ≤ 6.8、10 mm 檔 hw 10.1）
T_TIP_ABOVE_TUBE_M = 0.015   # T：指尖至少高於量到的管頂多少（不碰管）
T_SLIDE_M = 0.010        # T：沿板寬往離牆側滑的量
T_FANS = (-15.0, 0.0, 15.0)  # T：手斜（繞閉合軸 c，指墊仍平行板面）
W_SLIDE_MM = (30.0, 45.0)    # W：沿板長軸（從管指向板，往沒有管的開闊側）滑的量，仿 A 的 ax_mm
FAN_A = range(-45, 46, 15); FAN_B = range(-45, 46, 15); TILT_W = range(-45, 46, 15); YAWS = range(0, 180, 30)
# 更正 2（Lin 11/16）：手斜不再有 45° 上限。正方向（手頂朝基座）用到表的範圍 ±60°；反方向（手頂背基座）查 task-04 逐格帶號表，
# 這格這個角度做不到才拒絕（代碼 REV＝反方向不可達）。表：task-04 Stage 0 lab_cell_g1 運動學（手臂，不是零件 CAD），＋＝手頂朝基座。
TILT_TABLE_RANGE = 60.0
# 表不複製進 repo（監察官 11/16 22:15）：讀 task-04 的原表，載入時核對 sha256；不一致或找不到 → TT None（反方向不擋、只記錄），原因寫進 TT_ERR
_TT_PATH = os.path.join(_ROOT, "outputs", "tests", "20261114_task04_grasp", "tilt_table_coarse_rim7392.json")
TT_SHA256 = "b3e26237ee312e89cc39e57c242b0e745a3105330e4507dbab45ffa3c62c393d"
TT, TT_ERR = None, None
try:
    _raw = open(_TT_PATH, "rb").read()
    if __import__("hashlib").sha256(_raw).hexdigest() != TT_SHA256:
        TT_ERR = "tilt table sha256 mismatch: " + _TT_PATH
    else:
        TT = __import__("json").loads(_raw.decode("utf-8"))
except Exception as _e:
    TT_ERR = f"tilt table not loaded: {_e!r}"[:200]
BASE_XY = tuple(TT["base_xy"]) if TT else (0.0, -0.7)
BLOCKING = ("L1", "L2", "L3", "L4", "L5")                                   # R6：只留硬物理約束 L1–L5（REV／T60 已刪）


def tilt_table_ok(xy, h_mm, yaw, t_table, table=None):
    """task-04 帶號表：最近的格（xy）、最近的夾取高度（20／80 mm）、最近的閉合 yaw（每 15°，取 mod 180）、最近的帶號角度 → ok（True／False）；
    離最近的格 >60 mm（表外）→ None（不擋，只記錄）。"""
    T = table if table is not None else TT
    if T is None:
        return None, dict(why="no table")
    cells = T["cells"]; d = [math.dist(xy[:2], c["xy"]) for c in cells]; j = int(np.argmin(d))
    if d[j] > 0.06:
        return None, dict(why="outside table", d_mm=round(1000 * d[j], 1))
    bh = cells[j]["by_height_mm"]; hk = min(bh, key=lambda k: abs(float(k) - h_mm))
    y = float(yaw) % 180.0; yk = min(bh[hk]["by_yaw"], key=lambda k: min(abs(float(k) - y), 180 - abs(float(k) - y)))
    row = bh[hk]["by_yaw"][yk]; tk = min(row, key=lambda k: abs(float(k) - t_table))
    return bool(row[tk].get("ok")), dict(cell=cells[j]["xy"], h=hk, yaw=yk, tilt=tk, d_mm=round(1000 * d[j], 1))


POS_PREF = True     # GRP-06b-2（Lin 11/17 19:4x「+Ry 是偏好的傾斜方向」、15:0x「Rx −145」；兩者都是 t14 正方向）。False 只給反向檢查用（＝改前的排序）


def pos_pref(tcp, yaw, tilt_signed, floor_z, table=None):
    """M1b（DECISIONS #24(b)，Lin 2026-12-17）：不再用舊粗表（tilt_table_coarse_rim7392.json）把「乾淨直下」降級。
    原 GRP-06b-2 在表說「這格直下做不到」時，把直下候選排後（1）、表說做得到的斜手排前（0），結果平躺 bracket_end 被強迫斜 30° 下探、推飛目標（run 002309 k23）。
    現在一律回 (0, None)：直下可不可達交給 S2 真實 IK 逐候選預檢（_s2_pick／_s2_check，直下 IK 到不了就換下一個候選）。
    簽名與回傳格式不變（呼叫端與紀錄欄位照舊；pos_pref 紀錄欄不再出現）。"""
    return 0, None


def tilt_rule(tcp, c, tsg, floor_z, base_xy=None, table=None, allow_reverse=None):
    """R6：計算帶號手斜與方向（forward／reverse）；不再以 REV／T60 拒絕候選，改由 _rank_key 軟排序與 S2 逐候選預檢把關。
    allow_reverse 保留參數相容，無作用。回傳 (None, rec)。"""
    b = base_xy if base_xy is not None else BASE_XY
    side = np.array([-c[1], c[0]]); to_base = np.array([b[0] - tcp[0], b[1] - tcp[1]])
    lean = -side * math.sin(math.radians(tsg)); fwd = abs(tsg) < 0.5 or float(lean @ to_base) >= 0
    t_tab = abs(tsg) if fwd else -abs(tsg)
    rec = dict(tilt_signed=round(t_tab, 2), direction="forward" if fwd else "reverse")
    return None, rec


def _n(v):
    v = np.asarray(v, float); L = np.linalg.norm(v); return v / L if L > 1e-12 else v * 0


def _mode_order(cls, tilt, plate_on_top, e=None):
    # ISSUE-003e（Lin D1／D5）：flange 傾 ≤150°（含 >90° 圓盤朝上斜躺）且點雲量到 plate_r 與 bore_r → ["A","C"]（A 優先）
    # ISSUE-003e（Lin D2）：flange 估計 ok（plan_part 只在 ok 時呼叫這裡）不附加退路 D
    if cls == "flange_round":
        # runB1:FB3-AC（Lin Q5）：C 只限「圓盤正面朝上（板在上，傾角 >90°）且孔看得清楚（量到盤徑與孔徑）」；
        # 斜躺時圓管筒身外露（點雲量到管外徑）→ A 優先，沒露出（A 只能張到最大盲夾）→ C 優先、A 退後
        has_c = _meas(e, "plate_r") is not None and _meas(e, "bore_r") is not None and tilt > 90
        if tilt > 150:
            return ["C"]
        if not has_c:
            return ["A"]
        return ["A", "C"] if _meas(e, "tube_r_out") is not None else ["C", "A"]
    if cls == "bracket_mid":
        m = ["B", "A"] if (plate_on_top and tilt > 135) else ["A", "B"]
    elif cls == "bracket_end":
        m = ["W", "A"] if tilt > 150 else ["A", "W"]
        if _t_ready(e):
            m = m + ["T"]                                        # M2b：A、W 之後、D 之前；管軸近水平且點雲量到板厚／板尾頂高才排進來
    else:
        m = []
    return m + ["D"]


def _t_ready(e):
    """M2b：夾法 T 的前提（只看估計：立板、量到板尾）。False 時 _mode_order 不排 T（順位與修前完全相同）。"""
    if not e or not e.get("ok") or not e.get("plate_end"):
        return False
    return abs(float(np.array(e["tube_axis"])[2])) <= T_DZ_MAX


def _ac_same_rank(cls, tilt, order):
    """ISSUE-003f（Lin D2）：斜躺法蘭 A／C 同序位（rank 0），交既有 _rank_key 競爭。
    條件限定為 cls == 'flange_round' 且 has_c（_mode_order 給 ["A","C"]）且 90° < tilt <= 150°；tilt <= 90° 的平放法蘭不拉平。
    runB1:FB3-AC（Lin Q5）：取消——筒身外露時 A 一律優先，C 不再與 A 同序位。保留函式只為相容呼叫端，一律回 False。"""
    return False


def _meas(e, k):
    v = (e or {}).get("meas", {}).get(k); return None if v is None else float(v[0])


def _standing_mid(cls, e):
    """ISSUE-003e C1（Lin D3／D6）：側立 bracket_mid＝估計 ok 且管軸 |z| ≥ 0.7（半圓筒直立）。平躺／一般斜躺回 False，行為不變。"""
    return cls == "bracket_mid" and bool(e and e.get("ok")) and e.get("tube_axis") is not None and abs(float(_n(e["tube_axis"])[2])) >= 0.7


MID_PLATE_CLR = 0.005    # runB1:FB1：c_perp 指墊最低角離底板面（管側那面）的淨空（夾法參數，不是零件尺寸）


def _mid_perp_on(cls, e):
    """runB1:FB1（Lin Q1=B）：bracket_mid 且板不在上（plate_on_top False，管朝上／斜上露出）→ 加 c_perp 候選；不再要求 |tube_axis.z| ≥ 0.7。
    側立（_standing_mid）沿用 ISSUE-003g 的候選；其他斜躺／平躺走 _mid_perp_cands（沿板法向進場、深度避開底板）。"""
    return cls == "bracket_mid" and bool(e and e.get("ok")) and e.get("plate_on_top") is False and e.get("R") is not None


def _mid_plate_level(e, pts, r):
    """runB1:FB1：底板管側那面離管心多遠（沿 prim z＝板→管，回正值 m）。只用這件的點：沿板長軸離管心 > 1.2 倍量到的管半徑的點＝板翼，
    取它們 prim z 座標的中位數。板翼點不夠（<20）→ 用量到的管半徑（管底貼板）。"""
    R = np.array(e["R"]); g = np.array(e["tube_center"]); P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]
    zl = (P - g) @ R[:, 2]; wing = (np.abs((P - g) @ R[:, 0]) > 1.2 * r) & (zl < 0)
    return float(-np.median(zl[wing])) if wing.sum() >= 20 else float(r)


def _mid_perp_cands(e, pts, c_mid):
    """runB1:FB1：斜躺／平躺 bracket_mid（板在下）的 c_perp 候選：閉合軸＝c_mid 轉 90°（水平，跨夾圓管兩側外壁），
    參考接近軸＝朝下的板法向（−prim z）投影到 ⟂c 平面；每個手斜下，TCP 沿 a 伸到「指墊最低角離底板面 MID_PLATE_CLR」為止（不吃底板），
    伸不到管心那一層（s < 0）就不出這個候選。開口＝量到的管外徑＋open_margin。管徑量不到 → 不出候選。"""
    r = _meas(e, "tube_r_out")
    if r is None:
        return []
    down = np.array([0.0, 0.0, -1.0]); R = np.array(e["R"]); pz = _n(R[:, 2]); g = np.array(e["tube_center"])
    c_p = _n(np.cross([0.0, 0.0, 1.0], c_mid)); w_p = 2 * r; om = min(HAND["open_max"], w_p + HAND["open_margin"])
    hp = _mid_plate_level(e, pts, r)
    a_ref = _n(-pz - c_p * float(-pz @ c_p)); side = np.cross(c_p, down)
    t_rp = math.degrees(math.atan2(float(a_ref @ side), float(a_ref @ down))) if np.linalg.norm(a_ref) > 1e-6 else 0.0
    t_rp = max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_rp)); out = []
    # 沿管軸平移：指墊（寬 fw）在量到的管長內滑到兩端（指墊仍整片在管上），避開管上某一段的雜點／貼著的別件（交 _rank_key 的自身點／鄰件點比）
    ax = _n(R[:, 1]); lt = _meas(e, "tube_len") or _meas(e, "plate_wid"); sl = 0.0 if lt is None else max(0.0, lt / 2 - HAND["fw"] / 2)
    for fan in sorted({float(f) for f in FAN_A} | {round(t_rp + f, 1) for f in (-15.0, 0.0, 15.0)}):
        a = np.array(tilt_about(list(c_p), fan)); wv = _n(np.cross(a, c_p)); an = float(a @ pz)
        m = HAND["fw"] / 2 * abs(float(wv @ pz)) + (om / 2 + HAND["ft"]) * abs(float(c_p @ pz))
        s = r if an > -1e-3 else min(r, (hp - MID_PLATE_CLR - m) / (-an))
        if s < 0:
            continue
        for k in ((0.0, sl, -sl) if sl > 1e-3 else (0.0,)):
            out.append((dict(c="plate_perp", fan=fan, t_ref=round(t_rp, 1), depth_mm=round(1000 * s, 1), ax_mm=round(1000 * k, 1)), c_p.copy(), a,
                        g + ax * k + a * (s - HAND["tip_below_tcp"]), w_p))
    return out


def _mid_perp_pref(r):
    """runB1:FB1 排序鍵元素（一個 tuple；只在 plan_part 件內排序起作用：跨件的 plan 記錄沒有 rank 欄 → (0, 0)，不影響跨件排序）。
    bracket_mid 的 A（plate_perp／plate_short）候選：無碰撞（自身點 ≤ 3＝沒吃底板、鄰件點 0、手掌鄰件點 0）的 c_perp → (0, 0)；
    無碰撞的 c_mid → (1, 0)；有碰撞 → (2, 鄰件點＋手掌鄰件點)（撞鄰件少的先，之後照原鍵比自身點…）。
    ＝「c_perp 優先；只有 c_perp 撞底板或鄰件才退回 c_mid」。M（與側立 A 同序位）一律 (2, 鄰件點)：排在無碰撞 A 之後、和有碰撞 A 比鄰件點，
    M 之間的順序不變（同鄰件點時照原鍵 align_dev…）。其他夾法／類別 → (1, 0)（件內不變）。"""
    if "rank" not in r:
        return (0, 0)
    kw = r.get("kw") or {}; nb = int(r.get("nb_hits", 0)) + int(r.get("palm_nb_hits", 0))
    if r.get("mode") == "M":
        return (2, nb)
    if kw.get("c") not in ("plate_perp", "plate_short"):
        return (1, 0)
    if r.get("own_hits", 0) <= 3 and nb == 0:
        return (0 if kw.get("c") == "plate_perp" else 1, 0)
    return (2, nb)


def mid_short_c(e):
    """ISSUE-001b：bracket_mid 的閉合軸＝板長軸（估計 R[:, 0]）水平投影轉 90°（窄邊）。板長軸近垂直（投影太短）或沒估計時回 None。
    取代 sort_parts 舊的「先沿板長軸規劃、再整體 +90°」二次覆寫：候選直接在這個方向產生，張開寬也從同方向的點雲量。"""
    if not e or not e.get("ok") or e.get("R") is None:
        return None
    R = np.array(e["R"]); L = np.array([R[0, 0], R[1, 0]])
    if np.linalg.norm(L) < 0.2:
        return None
    L = L / np.linalg.norm(L)
    return np.array([-L[1], L[0], 0.0])


def _extent_along(pts, c, lo=2, hi=98):
    """點雲沿水平方向 c 的寬（p2–p98）；點太少回 None"""
    if pts is None:
        return None
    P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]
    if len(P) < 10:
        return None
    pr = P[:, :2] @ np.asarray(c, float)[:2]
    return float(np.percentile(pr, hi) - np.percentile(pr, lo))


C_ON_CLOUD_M = 0.005      # M2c（DECISIONS #24(l) ①）：C 夾點（TCP xy 與兩指墊中點 xy）離這件自己最近的點雲點要 ≤ 5 mm；7 場 smoke／S3-final 重播 C 選中且夾住的件都 ≤ 1.1 mm，盤外的 4 筆是 31.5–32.3 mm


def on_own_cloud(pts, tcp, a, thr=None):
    """M2c（只用點雲）：夾點有沒有落在這件自己的點上。回 (ok, tcp xy 離最近自身點 m, 兩指墊中點 xy 離最近自身點 m)；沒有點回 (True, None, None)（量不到就不擋）。
    兩指墊中點＝TCP 沿接近軸 a 前進（指尖前 tip_below_tcp、往回半個指墊長 fl/2）。"""
    thr = C_ON_CLOUD_M if thr is None else float(thr)
    if pts is None:
        return True, None, None
    P = np.asarray(pts, float).reshape(-1, 3); P = P[np.isfinite(P).all(1)]
    if len(P) == 0:
        return True, None, None
    tcp = np.asarray(tcp, float); a = _n(np.asarray(a, float)); pm = tcp + a * (HAND["tip_below_tcp"] - HAND["fl"] / 2)
    d_t = float(np.sqrt(((P[:, :2] - tcp[:2]) ** 2).sum(1)).min()); d_p = float(np.sqrt(((P[:, :2] - pm[:2]) ** 2).sum(1)).min())
    return bool(max(d_t, d_p) <= thr + 1e-12), d_t, d_p


def _cands(cls, e, mode, pts=None, floor_z=None, inner=None, wslide=False):
    """估計結果 → 這個夾法的候選 [(kw, c, a, tcp, width or None)]，以及沒候選時的原因（帶規則代碼或「量不到」）
    M2b：inner＝來源籃內框（只給 T／W 滑動選「離牆側」用，None＝兩側都出）；wslide＝True 時 W 只產生「滑動＋對齊板法向」的新候選（原 W 候選由 wslide=False 產生，不變）。"""
    down = np.array([0.0, 0.0, -1.0]); out = []
    c_mid = mid_short_c(e) if cls == "bracket_mid" else None           # ISSUE-001b：mid 只產生垂直板長軸的閉合軸
    if mode == "D":                                             # 退路：直下夾點雲中心（不用姿態、不用 CAD）
        P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)]
        if len(P) < 10:
            return [], "D：點太少"
        top = float(np.percentile(P[:, 2], 99.5)); xy = P[:, :2].mean(0)
        z = max((top + float(floor_z)) / 2.0, float(floor_z) + HAND["tip_below_tcp"] + 0.001)
        ys = [round(math.degrees(math.atan2(c_mid[1], c_mid[0])) % 180.0, 1)] if c_mid is not None else YAWS
        for y in ys:
            c = np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0.0])
            pr = P[:, :2] @ c[:2]; w = float(np.percentile(pr, 98) - np.percentile(pr, 2))
            out.append((dict(yaw=y), c, down.copy(), np.array([xy[0], xy[1], z]), w))
        return out, None
    R = np.array(e["R"]); d = _n(e["tube_axis"]); g = np.array(e["tube_center"])
    if mode == "A":
        w = _meas(e, "tube_r_out"); w = None if w is None else 2 * w
        if c_mid is not None:                                   # ISSUE-001b：mid 閉合軸＝板短軸方向；手斜繞 c（參考＝朝下的板法向，同 B 的 t_ref）
            # 審查 R1 F1：寬＝已量到的板短軸寬（plate_wid）與管外徑取大（兩指要同時跨過）；整片點雲沿 c 的寬含板長方向延伸與雜點（G1 量到 4/7 > 65 mm → too_wide），只在兩者都量不到時才用
            ws = [v for v in (_meas(e, "plate_wid"), w) if v is not None]
            w = max(ws) if ws else _extent_along(pts, c_mid)
            pz = R[:, 2]; a_ref = pz if float(pz @ down) >= 0 else -pz; a_ref = _n(a_ref - c_mid * float(a_ref @ c_mid)); side = np.cross(c_mid, down)
            t_ref = math.degrees(math.atan2(float(a_ref @ side), float(a_ref @ down))) if np.linalg.norm(a_ref) > 1e-6 else 0.0
            t_ref = max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_ref))
            for fan in sorted({float(f) for f in FAN_A} | {round(t_ref + f, 1) for f in (-15.0, 0.0, 15.0)}):
                out.append((dict(c="plate_short", fan=fan, t_ref=round(t_ref, 1)), c_mid.copy(), np.array(tilt_about(list(c_mid), fan)), g, w))
            if _mid_perp_on(cls, e) and not _standing_mid(cls, e):      # runB1:FB1：斜躺／平躺（板在下）也出 c_perp
                out += _mid_perp_cands(e, pts, c_mid)
            if _standing_mid(cls, e):                           # ISSUE-003e C1（Lin D6）：側立 mid 加轉 90° 的水平閉合軸（夾直立半圓筒兩側外壁），只加候選交 _rank_key
                c_p = _n(np.cross([0.0, 0.0, 1.0], c_mid)); w_p = _meas(e, "tube_r_out")
                w_p = 2 * w_p if w_p is not None else _extent_along(pts, c_p)
                a_ref = -d if d[2] > 0 else d                   # ISSUE-003g ③：參考＝朝下的垂直管軸（不再照抄板法向 pz，修前 t_rp≈±60°）
                a_ref = _n(a_ref - c_p * float(a_ref @ c_p)); side = np.cross(c_p, down)
                t_rp = math.degrees(math.atan2(float(a_ref @ side), float(a_ref @ down))) if np.linalg.norm(a_ref) > 1e-6 else 0.0
                t_rp = max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_rp))
                g_p = np.array([g[0], g[1], g[2]])               # TCP 水平位置＝tube_center
                for fan in sorted({float(f) for f in FAN_A} | {round(t_rp + f, 1) for f in (-15.0, 0.0, 15.0)}):
                    out.append((dict(c="plate_perp", fan=fan, t_ref=round(t_rp, 1)), c_p.copy(), np.array(tilt_about(list(c_p), fan)), g_p, w_p))
        elif abs(d[2]) > 0.985:
            cs = [(f"yaw{y}", np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0.0])) for y in YAWS]
            for tag, c in cs:
                for fan in FAN_A:
                    out.append((dict(c=tag, fan=fan), c, np.array(tilt_about(list(c), float(fan))), g, w))
        else:
            c = _n(np.cross(d, [0.0, 0.0, 1.0])); rad = _n(down - d * float(down @ d)); side = np.cross(c, down)
            t_r = math.degrees(math.atan2(float(rad @ side), float(rad @ down)))
            fans = sorted({int(f) for f in FAN_A} | {int(round(max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_r)) - t_r))})   # 更正 2：壓到 ±60（表的範圍）
            # runB1:FB3-AC：管段中點之外，再給「沿管軸滑向管端、指墊邊緣到管端」的 TCP（板在上斜躺時近直下的手才不會撞到懸在上方的盤）
            H = (_meas(e, "total_h") or _meas(e, "tube_len_from_face") or _meas(e, "tube_len")) if cls == "flange_round" else None   # 只給 flange
            sl = 0.0 if H is None else max(0.0, H / 2 - HAND["fw"] / 2)
            # 滑過的位置另加直下（手斜 0，永遠是正方向）；管段中點的候選與修前相同。排序：沒滑的優先（_rank_key 的 ax_mm 鍵）
            for k in ((0.0, sl, H / 2 - HAND["fw"] / 4) if sl > 1e-3 else (0.0,)):
                for fan in (fans if k == 0.0 else sorted(set(fans) | {int(round(-t_r))})):
                    kw = dict(fan=fan, t_r=round(t_r, 1)) if k == 0.0 else dict(fan=fan, t_r=round(t_r, 1), ax_mm=round(1000 * k, 1))
                    out.append((kw, c, np.array(tilt_about(list(c), t_r + fan)), g + d * k, w))
    elif mode == "B":
        if abs(d[2]) > 0.05:                                    # 閉合軸＝管軸，要水平才合 L1
            return [], "L1：夾法 B 的管軸不水平（d_z %.2f）" % d[2]
        c = _n([d[0], d[1], 0.0]); w = _meas(e, "tube_len")
        if w is None and cls == "bracket_mid":                  # ISSUE-001b：倒置 mid 量不到管長時，張開寬取點雲板短軸寬（plate_wid），不再退到 open_max
            w = _meas(e, "plate_wid")
        # W12-a（Lin：「為什麼第一次會判斷錯誤」）：手斜跟著零件傾角——參考接近軸＝垂直於板面、從上方（prim z 或 −prim z，取朝下的那個），
        # 投影到 ⟂c 的平面，算它繞 c 的角度 t_ref（同 A 的 t_r 做法，只繞閉合軸＝管軸，L1）。候選＝原本的 −45…45 加上 t_ref ±0／±15
        pz = R[:, 2]; a_ref = pz if float(pz @ down) >= 0 else -pz; a_ref = _n(a_ref - c * float(a_ref @ c)); side = np.cross(c, down)
        t_ref = math.degrees(math.atan2(float(a_ref @ side), float(a_ref @ down)))
        ts = sorted({float(f) for f in FAN_B} | {round(t_ref + f, 1) for f in (-15.0, 0.0, 15.0)})
        for t in ts:
            out.append((dict(fan=t, t_ref=round(t_ref, 1), align_dev=round(abs(t - t_ref), 1)), c, np.array(tilt_about(list(c), float(t))), g, w))
    elif mode == "W":
        c = _n([R[0, 0], R[1, 0], 0.0]); w = _meas(e, "plate_wid")
        if w is None and _meas(e, "tube_r_out") is not None:
            w = 2 * _meas(e, "tube_r_out")
        if not wslide:
            for t in TILT_W:
                out.append((dict(tilt_offset=t), c, np.array(tilt_about(list(c), float(t))), g, w))
        else:
            # M2b：①手斜對齊板法向 t_ref（仿 B：參考接近軸＝垂直板面、朝下的那個，投影到 ⟂c 的平面）；②TCP 沿板長軸 y_p（從管指向板＝沒有管的開闊側）滑 +30／+45 mm（仿 A 的 ax_mm）
            a_ref = d if float(d @ down) >= 0 else -d; a_ref = _n(a_ref - c * float(a_ref @ c)); side = np.cross(c, down)
            t_ref = math.degrees(math.atan2(float(a_ref @ side), float(a_ref @ down))) if np.linalg.norm(a_ref) > 1e-6 else 0.0
            t_ref = max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_ref)); yp = _n(R[:, 1])
            ts = sorted({float(t) for t in TILT_W} | {round(max(-TILT_TABLE_RANGE, min(TILT_TABLE_RANGE, t_ref + f)), 1) for f in (-15.0, 0.0, 15.0)})
            for sl in (0.0,) + tuple(x / 1000.0 for x in W_SLIDE_MM):
                for t in ts:
                    if sl == 0.0 and float(t) in {float(x) for x in TILT_W}:
                        continue                                  # 沒滑、手斜在原格裡的＝原 W 候選，不重複
                    kw = dict(tilt_offset=t, t_ref=round(t_ref, 1))
                    if sl:
                        kw["slide_mm"] = round(1000 * sl, 1)
                    out.append((kw, c, np.array(tilt_about(list(c), float(t))), g + yp * sl, w))
    elif mode == "T":
        pe = (e or {}).get("plate_end")
        dh = np.array([d[0], d[1], 0.0])
        if not pe:
            return [], "T：點雲量不到板厚／板尾頂高"
        if abs(d[2]) > T_DZ_MAX or np.linalg.norm(dh) < 1e-6:
            return [], "T：管軸不水平（d_z %.2f）" % d[2]
        ttop = pe.get("tube_top_z")
        if ttop is None:
            r_t = _meas(e, "tube_r_out") or _meas(e, "bore_r")
            if r_t is None:
                return [], "T：量不到管頂高"
            ttop = float(g[2]) + float(r_t)
        top = float(pe["top_z"])
        depths = [dp for dp in T_TIP_DEPTHS_M if top - dp >= float(ttop) + T_TIP_ABOVE_TUBE_M]
        if not depths:
            return [], "T：板尾頂高不足（板頂 %.0f mm、管頂 %.0f mm，指尖要高於管頂 %.0f mm）" % (1000 * top, 1000 * float(ttop), 1000 * T_TIP_ABOVE_TUBE_M)
        c = _n(dh); wv = np.array([-c[1], c[0], 0.0]); phi = math.asin(min(1.0, abs(float(d[2]))))
        t_eff = float(pe["t"]) / max(1e-6, math.cos(phi)) + T_TIP_BELOW_TOP_M * math.tan(phi)     # 板斜時，指墊吃進深度內的水平厚度
        half_w = 0.5 * float(pe["wid"]) - HAND["fw"] / 2 - 0.002
        sl_max = max(0.0, min(T_SLIDE_M, half_w))
        base = np.array([pe["c_xy"][0], pe["c_xy"][1]])
        reach = 0.5 * (t_eff + HAND["open_margin"]) + HAND["ft"]
        def _clr(xy):                                          # 兩指外緣四角離來源籃牆的最小水平距離（只用來選滑動方向／記錄）
            if inner is None:
                return None
            cs = [xy + sc_ * reach * c[:2] + sw_ * HAND["fw"] / 2 * wv[:2] for sc_ in (1, -1) for sw_ in (1, -1)]
            return min(min(q_[0] - inner[0][0], inner[1][0] - q_[0], q_[1] - inner[0][1], inner[1][1] - q_[1]) for q_ in cs)
        slides = [0.0]
        if sl_max > 1e-4:
            if inner is None:
                slides += [sl_max, -sl_max]
            else:
                cp, cm = _clr(base + wv[:2] * sl_max), _clr(base - wv[:2] * sl_max)
                slides.append(sl_max if cp >= cm else -sl_max)      # 往離牆側滑
        for dp in depths:                                       # 深的先（同分時先出的優先；排序鍵沒有深度項）
            tip_z = top - dp
            for sl in slides:
                xy = base + wv[:2] * sl; clr = _clr(xy)
                for fan in T_FANS:
                    kw = dict(fan=fan, slide_mm=round(1000 * sl, 1), t_mm=round(1000 * float(pe["t"]), 1), tip_below_top_mm=round(1000 * dp, 1), tip_above_tube_mm=round(1000 * (tip_z - float(ttop)), 1))
                    if clr is not None:
                        kw["wall_mm"] = round(1000 * clr, 1)
                    out.append((kw, c.copy(), np.array(tilt_about(list(c), fan)), np.array([xy[0], xy[1], tip_z + HAND["tip_below_tcp"]]), t_eff))
    elif mode == "C":
        o = e.get("origin_face"); rb = _meas(e, "bore_r"); rp = _meas(e, "plate_r")
        if o is None or rb is None or rp is None:
            return [], "C：板外面中心／孔徑／盤徑量不到（改用後面的夾法）"
        o = np.array(o); strip = 0.5 * (rb + rp); width = rp - rb
        # R08 D①（記錄）：內指在孔裡的角落餘裕＝孔半徑 −（內指中心離孔心＋指厚/2，指寬/2）的對角距離。開口照 plan_part 的算法（width＋margin，上限 open_max）。
        # 同一件所有 C 候選都一樣（對孔心對稱），所以只記錄、不進排序；021409 r1 k12＝2.5 mm，孔心估計 p90 橫向誤差 3.1 mm（R08 §2）
        open_c = min(HAND["open_max"], width + HAND["open_margin"]); off_c = abs(strip - open_c / 2 - HAND["ft"] / 2)
        corner_mm = round(1000 * (rb - math.hypot(off_c + HAND["ft"] / 2, HAND["fw"] / 2)), 1)
        c0 = None if abs(d[2]) > 0.985 else _n(np.cross(d, [0.0, 0.0, 1.0]))
        up = None if c0 is None else _n(np.array([0.0, 0.0, 1.0]) - d * float(d[2]))       # runB1:FB4-contour：盤面上的上坡方向 u
        cen = e.get("centroid"); off_cloud = []                                              # runB1:FB4-depth：點雲估的整件型心
        for sd in (1, -1):
            for y in YAWS:
                if c0 is None:
                    c = np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0.0])
                else:                                           # ISSUE-003e A1（Lin D1／D5）：c0 繞管軸 d 轉 y 度（Rodrigues）→ 投影回水平再單位化（L1）；y=0＝改前候選
                    yr = math.radians(y)
                    cr = c0 * math.cos(yr) + np.cross(d, c0) * math.sin(yr) + d * float(d @ c0) * (1 - math.cos(yr))
                    cr = np.array([cr[0], cr[1], 0.0])
                    if np.linalg.norm(cr) < 1e-3:
                        continue
                    c = _n(cr)
                c = c * sd; side = np.cross(c, down)
                t_d = math.degrees(math.atan2(float(d @ side), float(d @ down))); a = np.array(tilt_about(list(c), t_d))
                # runB1:FB4-depth：每個方向一個深度——指尖沿 a 伸到型心再深 C_PAST_CEN，但不超過指墊長、也不超過 L2（指墊最低角離籃底）
                # 解析算出的最深值；L2 上限比型心還淺時仍給「剛好過型心 1 mm」，交 L2 拒絕（不偷偷變淺）。量不到型心退回指墊長一半。
                if cen is not None:
                    dc = float((np.asarray(cen, float) - o) @ a); dep = min(HAND["fl"], max(0.0, dc) + C_PAST_CEN)
                    if floor_z is not None and a[2] < -1e-6:
                        om = HAND["open_max"] if (width is None or width + HAND["open_margin"] > HAND["open_max"]) else width + HAND["open_margin"]
                        z0 = float(_corners(_boxes(o + c * strip - a * HAND["tip_below_tcp"], c, a, om, 0.0))[:, 2].min())
                        dep = min(dep, (z0 - float(floor_z)) / (-float(a[2])))
                    dep = round(max(dep, max(0.0, dc) + 0.001), 4)
                else:
                    dc = None; dep = HAND["fl"] / 2
                tcp = o + c * strip + a * (dep - HAND["tip_below_tcp"])
                kw = dict(side=sd, yaw=y, corner_clear_mm=corner_mm, depth_mm=round(1000 * dep, 1), cen_depth_mm=None if dc is None else round(1000 * dc, 1))
                if c0 is not None:                                                           # runB1:FB4-contour：離等高線幾度、TCP 沿上坡比盤心高多少
                    kw["contour_dev"] = round(math.degrees(math.acos(min(1.0, abs(float(c @ c0))))), 1)
                    kw["uphill_mm"] = round(1000 * float((tcp - o) @ up), 1)
                if pts is not None:                                                          # M2c（#24(l) ①）：夾點要在自己的點雲上（傾斜法蘭 yaw=90 時 c 水平投影只剩殘量，夾點會落盤外 26–32 mm）
                    on_, d_t, d_p = on_own_cloud(pts, tcp, a)
                    if not on_:
                        off_cloud.append((kw.get("side"), kw.get("yaw"), round(1000 * max(d_t, d_p), 1))); continue
                out.append((kw, c, a, tcp, width))
        if not out and off_cloud:
            return [], "C：夾點不在自己的點雲上（%d 個候選，離自身點最近 %.1f mm 起，上限 %.0f mm）" % (len(off_cloud), min(x[2] for x in off_cloud), 1000 * C_ON_CLOUD_M)
    return out, None


FINGER_LAYER_MIN_PTS = 15
FINGER_LAYER_EDGE_M = 0.0045    # M2c：p2–p98 兩側各砍 2% 的點，加上輪廓邊緣點被深度／遮罩吃掉，量到的寬系統性偏窄；4 場 smoke 111 次夾住（夾爪回報閉合寬對照）平均偏窄 4.5 mm → 補回 4.5 mm


def finger_layer_width(pts, tcp, c, a, extra=None, open_m=None):
    """W7（Lin 11/16「措施夾取的機會不可原諒」「善用點雲的資訊」）：手指要夾的寬，只用這件的點（不用 CAD）。
    手指層＝指墊會掃過的那一層：沿接近軸 a，從指尖（TCP 前 13 mm）往回一個指墊長（60 mm）；側向在指墊寬（27 mm）＋5 mm 內。
    寬＝這層點沿閉合軸 c 的 p2–p98，再補 FINGER_LAYER_EDGE_M（M2c：p2–p98 截掉外緣、平均偏窄 4.5 mm；補完不超過手指開口）。點太少（<15）→ 先放寬那一層（側向 ±30 mm、沿 a −80～+30 mm）；再不夠 → 整件點沿 c 的 p2–p98（遮罩輪廓）。
    extra：反向檢查用（混進鄰件點）。回傳 (寬 m 或 None, 紀錄 dict)。"""
    P = np.asarray(pts, float); P = P[np.isfinite(P).all(1)] if len(P) else P
    if extra is not None and len(extra):
        P = np.vstack([P, np.asarray(extra, float)])
    if len(P) < 3:
        return None, dict(how="沒有點", n=int(len(P)))
    tcp = np.asarray(tcp, float); c = _n(c); a = _n(a); w = _n(np.cross(a, c)); d = P - tcp
    sa, sc, sw = d @ a, d @ c, d @ w
    tip = HAND["tip_below_tcp"]
    # 手指從張開往內合：只有兩個指墊內側之間（|沿 c| ≤ 開口／2）的點會被夾到；指墊外側的點不算（W7 診斷圖 fig_w7_diag.png）
    cap = open_m if open_m else HAND["open_max"]
    inside = np.abs(sc) <= cap / 2.0
    def _w(lo, hi):                                                        # M2c：p2–p98 的寬補回外緣；兩指墊開口之外不會夾到，不超過開口
        return float(min(hi - lo + FINGER_LAYER_EDGE_M, cap))
    for how, (a_lo, a_hi), lat in (("手指層", (tip - HAND["fl"], tip), HAND["fw"] / 2 + 0.005), ("手指層（放寬）", (-0.08, 0.03), 0.03)):
        m = (sa >= a_lo) & (sa <= a_hi) & (np.abs(sw) <= lat) & inside
        if m.sum() >= FINGER_LAYER_MIN_PTS:
            lo, hi = np.percentile(sc[m], [2, 98])
            return _w(lo, hi), dict(how=how, n=int(m.sum()), lo_mm=round(1000 * lo, 1), hi_mm=round(1000 * hi, 1), raw_mm=round(1000 * (hi - lo), 1))
    sci = sc[inside] if inside.sum() >= 3 else sc
    lo, hi = np.percentile(sci, [2, 98])
    return _w(lo, hi), dict(how="整件沿閉合軸（遮罩輪廓）", n=int(len(sci)), lo_mm=round(1000 * lo, 1), hi_mm=round(1000 * hi, 1), raw_mm=round(1000 * (hi - lo), 1))


ENABLE_M = True                                                 # W12-b 新夾法 M：Lin 11/17 10:1x「M 夾法：打開。」（只在選到的夾法有障礙、而且點雲找到管口環時才試，見 OBSTACLE）


def _cands_m(e, pts, inner=None):
    """W12-b（Lin 畫圖指定）：側躺 mid、管口朝上（W10 的管口環）時，一指伸進管內、一指在管外側（板外或管壁外），手直下（L1：閉合軸水平）。
    全部從點雲量：環心、管內徑（頂層點離環心的 p5）、外側面（沿閉合方向、指墊寬度內、頂面往下 60 mm 內的點的 p98）。
    閉合方向每 30°，只取外指離籃牆比反方向遠的那一半（Reviewer：「只取離籃牆遠的那一側」）。伸進深度沿用 C 的 30 mm（夾法參數）。"""
    ring = (e.get("diag") or {}).get("top_ring") or {}
    if not ring.get("found"):
        return [], "M：沒有管口環（管口被蓋住或不是管口朝上）"
    P = np.asarray(pts, float); cc = np.array(ring["center"]); top = float(np.percentile(P[:, 2], 99.5))
    T = P[P[:, 2] >= top - 0.008]; r_in = float(np.percentile(np.hypot(*(T[:, :2] - cc).T), 5))
    down = np.array([0.0, 0.0, -1.0]); out = []
    pz = np.array(e["R"])[:, 2]; od = -np.array([pz[0], pz[1]]); od = od / np.linalg.norm(od) if np.linalg.norm(od) > 1e-6 else None   # 板的外法向（板→管的反向，水平）：Lin 的圖外指在這側
    def wall_d(xy):
        if inner is None:
            return 0.0
        return min(xy[0] - inner[0][0], inner[1][0] - xy[0], xy[1] - inner[0][1], inner[1][1] - xy[1])
    c_mid = mid_short_c(e)                                      # ISSUE-001b：M 只沿板短軸的兩個方向（±），估不出板長軸時才回到每 30°
    ys = range(0, 360, 30) if c_mid is None else [round(math.degrees(math.atan2(s * c_mid[1], s * c_mid[0])) % 360.0, 1) for s in (1, -1)]
    standing = _standing_mid("bracket_mid", e)
    if standing and c_mid is not None:                          # ISSUE-003g ④：側立再加 ±c_perp（板長軸水平方向）兩個閉合方向
        c_p = np.cross([0.0, 0.0, 1.0], c_mid)
        ys = list(ys) + [round(math.degrees(math.atan2(s * c_p[1], s * c_p[0])) % 360.0, 1) for s in (1, -1)]
    for y in ys:
        c = np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0.0]); w = np.cross(down, c)
        d = P - np.array([cc[0], cc[1], top]); sc, sw = d @ c, d @ w
        band = (np.abs(sw) <= HAND["fw"] / 2 + 0.005) & (P[:, 2] >= top - HAND["fl"]) & (sc > r_in)
        if band.sum() < 10:
            continue
        outer = float(np.percentile(sc[band], 98)); width = outer - r_in
        if width <= 0.002:
            continue
        o_out = cc + c[:2] * (outer + HAND["ft"] / 2); o_opp = cc - c[:2] * (outer + HAND["ft"] / 2)
        # 外指要在離籃牆遠的那一側（W12c 障礙路徑）。ISSUE-003g ④：側立 mid 不砍半——籃中央兩側都離牆遠時會誤砍 align_dev=0° 候選；
        # 牆碰撞由 L3／finger_wall_clear 擋，牆偏好交 _rank_key 的 wall_mm
        if not standing and wall_d(o_out) < wall_d(o_opp):
            continue
        strip = 0.5 * (r_in + outer)
        tcp = np.array([cc[0], cc[1], top]) + c * strip + down * (C_DEPTH - HAND["tip_below_tcp"])
        adev = 0.0 if od is None else math.degrees(math.acos(max(-1.0, min(1.0, float(c[:2] @ od)))))      # 閉合方向和板外法向差幾度（Lin 的圖＝0）
        out.append((dict(yaw=y, r_in_mm=round(1000 * r_in, 1), outer_mm=round(1000 * outer, 1), wall_mm=round(1000 * wall_d(o_out), 1), align_dev=round(adev, 1)),
                    c, down.copy(), tcp, width))
    return out, (None if out else "M：每個方向的外側都靠籃牆或量不到外側面")


def _boxes(tcp, c, a, open_m, shift):
    w = _n(np.cross(a, c)); half = open_m / 2 + HAND["ft"] / 2
    tip = tcp + a * HAND["tip_below_tcp"] - a * shift; mid = tip - a * HAND["fl"] / 2
    return [(mid + sg * half * c, np.array([c, w, a]), np.array([HAND["ft"] / 2, HAND["fw"] / 2, HAND["fl"] / 2])) for sg in (1, -1)]


def finger_corners(tcp, c, a, open_m):
    """ISSUE-001d：接近終點（shift 0）兩指墊的角點 (2, 8, 3)，給快照／三平面圖。"""
    return _corners(_boxes(np.asarray(tcp, float), np.asarray(c, float), np.asarray(a, float), float(open_m), 0.0)).reshape(2, 8, 3)


def _corners(bxs):
    return np.array([cc + sx * h[0] * A[0] + sy * h[1] * A[1] + sz * h[2] * A[2] for cc, A, h in bxs for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])


def _n_in(P, bxs):
    if P is None or len(P) == 0:
        return 0
    n = 0
    for cc, A, h in bxs:
        n += int(np.all(np.abs((P - cc) @ A.T) <= h, axis=1).sum())
    return n


def pinch_wall(P, tcp, c, a, open_m, inner, rim, wall_m=None, own_near_wall=False):
    """spec03-003b L5（純）：P（鄰件點）落在兩指墊之間的閉合區（夾取終點：沿 c ±open_m/2、沿指寬 ±fw/2、指墊長 fl）且離來源籃內牆
    < wall_m（牆頂以下）→ True；own_near_wall（目標自己貼近牆）時閉合區內有任何鄰件點就 True。閉合區沿指寬各加寬 NB_SLAB_W_M。
    這種鄰件會跟目標一起被夾住，上提時貼牆（run 20261207-125923 k11／k15／k39、132834 k3／k23／k30）。"""
    if P is None or not len(P):
        return False
    wall_m = NB_WALL_M if wall_m is None else wall_m
    c = np.asarray(c, float); a = np.asarray(a, float); tcp = np.asarray(tcp, float)
    w = _n(np.cross(a, c)); mid = tcp + a * HAND["tip_below_tcp"] - a * HAND["fl"] / 2
    A = np.array([c, w, a]); h = np.array([open_m / 2, HAND["fw"] / 2, HAND["fl"] / 2])
    h = h + np.array([0.0, NB_SLAB_W_M, 0.0])
    Q = P[np.all(np.abs((P - mid) @ A.T) <= h, axis=1)]
    Q = Q[Q[:, 2] < rim]
    if not len(Q):
        return False
    if own_near_wall:
        return True
    d = np.minimum.reduce([Q[:, 0] - inner[0][0], inner[1][0] - Q[:, 0], Q[:, 1] - inner[0][1], inner[1][1] - Q[:, 1]])
    return bool((d < wall_m).any())


def wall_gap(P, inner, rim):
    """spec03-003b（純）：點（牆頂以下）到來源籃四面內牆的最小水平距離 m；沒有點回 9.9"""
    if P is None or not len(P):
        return 9.9
    Q = np.asarray(P, float); Q = Q[Q[:, 2] < rim]
    if not len(Q):
        return 9.9
    return float(np.minimum.reduce([Q[:, 0] - inner[0][0], inner[1][0] - Q[:, 0], Q[:, 1] - inner[0][1], inner[1][1] - Q[:, 1]]).min())


def _swept_hits(P, bx_all, K):
    """方塊掃過的範圍內有幾個點（每個掃描位置分開數，取最大；同一點不重複算在一個位置裡）"""
    if P is None or len(P) == 0:
        return 0
    lo, hi = K.min(0) - 0.002, K.max(0) + 0.002; Q = P[np.all((P >= lo) & (P <= hi), axis=1)]
    return max((_n_in(Q, b) for b in bx_all), default=0) if len(Q) else 0


_PALM = {}


def _palm_model():
    """runB1:FB3-yaw：手掌／指節的體積模型（TCP 座標；z＝接近軸 a、y＝閉合軸 c）。只用機器人網格（arm_fk.HAND_TCP，2F-85＋link_6），
    取指墊以上（z ≤ tip_below_tcp − fl；指墊本身由 nb_hits 數）的點，每個 PALM_VOX 的 (x, y) 柱記最高／最低 z，柱向外膨脹一格。
    手只沿 a 移動，所以柱內最高到最低之間都會被掃到（等於把柱填實）。arm_fk 資料檔不可用回 None（palm_nb_hits 一律 0）。"""
    if "m" not in _PALM:
        H = AF.get("HAND_TCP") if AF.get("AVAILABLE") else None
        if H is None or not len(H):
            _PALM["m"] = None
        else:
            H = np.asarray(H, float); H = H[H[:, 2] <= HAND["tip_below_tcp"] - HAND["fl"]]
            ij = np.floor(H[:, :2] / PALM_VOX).astype(int); lo = ij.min(0) - 1; shp = ij.max(0) - lo + 2
            zlo = np.full(shp, np.inf); zhi = np.full(shp, -np.inf)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    k = ij - lo + [di, dj]; np.minimum.at(zlo, (k[:, 0], k[:, 1]), H[:, 2]); np.maximum.at(zhi, (k[:, 0], k[:, 1]), H[:, 2])
            _PALM["m"] = (lo, zlo, zhi)
    return _PALM["m"]


def palm_hits(P, tcp, Rm, pre_m=None):
    """runB1:FB3-yaw（純）：鄰件點 P 沿接近全線（TCP 從 tcp − a·pre_m 走到 tcp）落進手掌／指節體積的點數（每點只算一次）。"""
    M = _palm_model()
    if M is None or P is None or not len(P):
        return 0
    lo, zlo, zhi = M; pre = HAND["pre_m"] if pre_m is None else float(pre_m)
    L = (np.asarray(P, float) - np.asarray(tcp, float)) @ np.asarray(Rm, float)          # 世界 → TCP 座標；手退 s 時點在 z + s
    k = np.floor(L[:, :2] / PALM_VOX).astype(int) - lo
    inb = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < zlo.shape[0]) & (k[:, 1] < zlo.shape[1])
    if not inb.any():
        return 0
    k = k[inb]; z = L[inb, 2]; a_, b_ = zlo[k[:, 0], k[:, 1]], zhi[k[:, 0], k[:, 1]]
    return int(((z <= b_ + PALM_VOX / 2) & (z + pre >= a_ - PALM_VOX / 2)).sum())


def nb_sides(P, tcp, c, a, open_m):
    """runB1:FB3-rank（純）：指墊外側（沿 c 在 open_m/2 到 open_m/2 + ft + SIDE_CLR_M、指寬 ±(fw/2 + SIDE_CLR_M)、指墊長範圍內）
    有 ≥ SIDE_MIN_PTS 個鄰件點的側數（0／1／2）。2＝左右都被鄰件夾住（張開就推到）。"""
    if P is None or not len(P):
        return 0
    c = _n(c); a = _n(a); w = _n(np.cross(a, c)); d = np.asarray(P, float) - (np.asarray(tcp, float) + a * (HAND["tip_below_tcp"] - HAND["fl"] / 2))
    sc, sw, sa = d @ c, d @ w, d @ a
    band = (np.abs(sw) <= HAND["fw"] / 2 + SIDE_CLR_M) & (np.abs(sa) <= HAND["fl"] / 2)
    lo, hi = open_m / 2, open_m / 2 + HAND["ft"] + SIDE_CLR_M
    return int(((band & (sc > lo) & (sc <= hi)).sum() >= SIDE_MIN_PTS) + ((band & (sc < -lo) & (sc >= -hi)).sum() >= SIDE_MIN_PTS))


def _yaw_ok(kw):
    """runB1:FB3-yaw：拿來轉的基準候選＝手斜離參考 ±15° 內的（t_r 系的 fan 是相對值；t_ref 系的 fan 是絕對值）"""
    if "t_r" in kw:
        return abs(float(kw.get("fan", 0.0))) <= 15.0 + 1e-6
    if "t_ref" in kw:
        return abs(float(kw.get("fan", 0.0)) - float(kw["t_ref"])) <= 15.0 + 1e-6
    return True


def _yaw_turns(cands, deltas=YAW_AVOID):
    """runB1:FB3-yaw（Lin Q3／Q4=A）：整手（c、a）繞過 TCP 的鉛直軸轉 δ（手斜不變、閉合軸仍水平＝L1）。kw 加 yaw_rot＝δ（排序：沒轉的優先）。
    夾的寬：圓管（斜躺管的單一閉合軸 t_r 系、bracket_mid 跨夾圓管的 plate_perp）截面是圓，轉 δ 後兩指夾緊時的閉合寬仍＝點雲量到的管外徑 w
    （不變）；但接近時指墊（寬 fw）要繞過管身，張開前須讓出的跨距 clear＝(w + fw·|sin δ|) / cos δ 記在 kw["clear_mm"]，由 _eval 決定開口與
    too_wide。板（plate_short，長方塊）沿 c 的寬本來就隨 δ 變長：w2＝(w + fw·|sin δ|) / cos δ。w 一律是點雲量到的值（不是零件尺寸）。"""
    out = []
    for kw, c, a, tcp, w in cands:
        if kw.get("yaw_rot") or not _yaw_ok(kw):
            continue
        tube = "t_r" in kw or kw.get("c") == "plate_perp"                 # runB1:FB3-yaw：圓管截面
        for dl in deltas:
            t = math.radians(dl); Rz = np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
            span = None if w is None else (float(w) + HAND["fw"] * abs(math.sin(t))) / math.cos(t)
            k2 = dict(kw, yaw_rot=float(dl))
            if tube and span is not None:
                k2["clear_mm"] = round(1000 * span, 1); w2 = float(w)
            else:
                w2 = span
            out.append((k2, Rz @ np.asarray(c, float), Rz @ np.asarray(a, float), np.asarray(tcp, float), w2))
    return out


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_from_ref(yaw, ref_yaw):
    """W13：兩指夾轉 180° 是同一個夾法（同 live_pick.fold_yaw），所以 yaw 和參考 yaw（view A 的手 yaw）的差取 [0, 90]。ref_yaw None → 0（不影響排序）"""
    if ref_yaw is None:
        return 0.0
    d = (float(yaw) - float(ref_yaw)) % 180.0
    return min(d, 180.0 - d)


OBSTACLE = dict(own_hits=151, nb_hits=None, wall_clear_mm=None)    # W12c：「夾取方向有障礙」的門檻（None＝這個量不用）。自身點 ≥151＝R08 提案
                                                                  # （fig_c_obstacle_dist.png：≥151 的 8 個 cycle 夾住 3 個），Lin 11/17「M 夾法：打開」時一起採用（監察官 R09 §1）；
                                                                  # 鄰件點、牆淨空分不開，不用。「沒有任何可行候選」也算障礙


def obstructed(best, th=None):
    """W12c（純函式）：選到的候選有沒有障礙，回傳原因清單（空＝沒有）。best None（沒有可行候選）＝障礙。"""
    th = OBSTACLE if th is None else th
    if best is None:
        return ["沒有可行候選"]
    out = []
    if th.get("own_hits") is not None and best["own_hits"] >= th["own_hits"]:
        out.append(f"自身點 {best['own_hits']} ≥ {th['own_hits']}")
    if th.get("nb_hits") is not None and best["nb_hits"] >= th["nb_hits"]:
        out.append(f"鄰件點 {best['nb_hits']} ≥ {th['nb_hits']}")
    if th.get("wall_clear_mm") is not None and best.get("wall_clear_mm") is not None and best["wall_clear_mm"] < th["wall_clear_mm"]:
        out.append(f"離籃牆 {best['wall_clear_mm']} mm < {th['wall_clear_mm']}")
    return out


def _tilt_align_err(r):
    """ISSUE-003a D2：傾斜對齊誤差 |手斜 − t_ref|。手斜＝hand_quat 的帶號手斜 tsg（tilt_deg；與 kw 的 t_ref／t_r 同框架，
    記錄欄 tilt_signed 是帶號表的「正方向恆正」框架，不能直接減）。t_ref＝候選已算好的管壁垂面角（B／mid A 的 t_ref、傾斜管 A 的 t_r）；
    沒有的夾法（平放 A、C、D、W、M）取 0，即 |tilt|（＝改前末鍵）。"""
    kw = r.get("kw") or {}
    t_ref = kw.get("t_ref", kw.get("t_r", 0.0))
    return abs(float(r.get("tilt_deg", 0.0)) - float(t_ref))


def _rank_key(r):
    # W12-a：B 先比「和板面垂直的參考手斜差多少」（每 5° 一格），再比自身點、鄰件點；其他夾法沒有 align_dev（＝0），排序照舊
    # W12-b：M 再比「外指離籃牆」（遠的優先，每 5 mm 一格）；W13：同一夾法、同樣自身點／鄰件點時，yaw 離 view A 近的優先
    # GRP-06b-2：同一夾法裡，pos_pref（+Ry／Rx −145：直下做不到的格，帶號表說做得到的手斜優先）排在其他比較之前；中央的件沒有這欄（＝0），排序照舊
    # ISSUE-003a：末鍵由「|手斜|（0° 垂直偏好）」改為傾斜對齊誤差 _tilt_align_err。plan 記錄（跨件比較）沒有 rank，改看 mode_rank。
    # ISSUE-003g ④：wall_mm 只有 M 有（其他夾法＝0），排在 own／nb 前會讓任何 M 跨夾法壓過碰撞更少的 A（105430_k3：M nb 224 勝 A nb 2）。
    # 改為 own／nb（碰撞量）先於 wall_mm（牆偏好）；align_dev 仍在 own 前（W12-a：外指在板外側／手斜貼板法向是物理正確性，不是偏好）
    # runB1:FB3-yaw／FB3-rank：碰到鄰件（指墊＋手掌／指節）先於自身點比（修前 own 在 nb 前，k4 own 0／nb 148 勝出）；
    # 不碰鄰件、指墊沒吃進自己（自身點 ≤ 3，同 _mid_perp_pref 的無碰撞口徑）時，沒轉 yaw、沒沿管軸滑的優先（＝修前候選）
    # runB1:FB4-contour：夾法 C 沒碰鄰件時等高線兩側（_c_contour 0）優先，兩側都碰才退到偏上坡
    # runB1:FB4-contour：夾法 C 夾下坡低處一律排最後（極大懲罰，先於一切）；runB1:FB3-AC／FB3-yaw：flange 的候選若指墊吃進自己（自身點 > 3）
    # 或手掌／指節沿接近全線碰到鄰件，排在乾淨候選之後（先於夾法順位）
    # M1b-r3（DECISIONS #24(b)(g)，Lin 2026-12-17）：推翻 R6 B2=1——direction=="reverse" 不再第 0 順位。先分「無碰撞層」（_c_downhill／_flange_dirty／too_wide／
    # 鄰件碰撞 nbt>0／自身點>3 或手掌自身點>3），層內先比夾法順位（管外壁 > 盤環 > 盲夾），direction（forward 先於 reverse，仍不拒絕）只在同夾法順位內作次序，
    # 其後照 HEAD 原順序（nbt、own、palm_own、wall_mm…）。（r2 把正反面放在夾法順位前，乾淨的背面管外壁輸給乾淨的正面盤環；r3 改夾法順位先。）
    # R2a（B1=1）：too_wide 排在夾法順位前；R2b：palm_own_hits 排在 nbt 後、wall_mm 前
    kw = r.get("kw") or {}; nbt = _nb_total(r)
    return (_c_downhill(r), _flange_dirty(r), int(bool(r.get("too_wide"))), int(nbt > 0),                                              # M1b-r3：乾淨層（鄰件碰撞先於自身／手掌，維持 R2a／R2b 先後）
            int(int(r.get("own_hits") or 0) > 3 or int(r.get("palm_own_hits") or 0) > 3),                                             # M1b-r3：自身／手掌碰撞
            r.get("rank", r.get("mode_rank", 0)),                                                                                     # M1b-r3：層內夾法順位先於正反面
            int(r.get("direction") == "reverse"),                                                                                     # M1b-r3：同夾法順位內 forward 先於 reverse
            _mid_perp_pref(r), r.get("pos_pref", 0), round(float(kw.get("align_dev", 0.0)) / 5.0),   # runB1:FB1
            int(nbt > 0), _c_contour(r), int(r.get("own_hits", 0) > 3), round(abs(float(kw.get("yaw_rot", 0.0))) / 15.0),
            int(r.get("mode") == "A" and "t_r" in kw and bool(kw.get("ax_mm"))),                                                  # runB1:FB3-AC：沒沿管軸滑的優先
            r.get("own_hits", 0), nbt, int(r.get("palm_own_hits") or 0), -round(float(kw.get("wall_mm", 0.0)) / 5.0),
            round(float(r.get("yaw_from_view_a", 0.0)) / 5.0), _tilt_align_err(r))


def _flange_dirty(r):
    """runB1:FB3-AC（Lin Q5「筒身明顯外露且 IK 可到」才 A 優先）／FB3-yaw（鎖定卡 C5(c) 手掌碰鄰件的候選不得勝過不碰的）：
    flange_round 的候選指墊吃進自己（自身點 > 3＝夾 A 會切到盤、不是真的能對稱夾外壁）或手掌／指節碰到鄰件 → 1，其他 → 0。
    flange 以外（bracket_end／bracket_mid）只看手掌／指節：palm_nb_hits > 0 → 1（runB1:FB3-yaw：C5(c) 反例條款不分類別；
    自身點不進這個鍵，bracket 的夾法順位與 c_perp 優先不變）。"""
    if r.get("cls") != "flange_round":
        return int(int(r.get("palm_nb_hits") or 0) > 0)                 # runB1:FB3-yaw
    return int(int(r.get("own_hits") or 0) > 3 or int(r.get("palm_nb_hits") or 0) > 0)


def _nb_total(r):
    """runB1:FB3-yaw：鄰件碰撞點＝指墊掃過（nb_hits）＋手掌／指節掃過（palm_nb_hits）"""
    return int(r.get("nb_hits") or 0) + int(r.get("palm_nb_hits") or 0)


def _c_downhill(r):
    """runB1:FB4-contour：夾法 C 的 TCP 比盤心低（沿上坡）超過 C_DOWNHILL_MM → 1"""
    kw = r.get("kw") or {}
    return int(r.get("mode") == "C" and kw.get("uphill_mm") is not None and float(kw["uphill_mm"]) < -C_DOWNHILL_MM)


def _c_contour(r):
    """runB1:FB4-contour：夾法 C 的閉合軸在水平等高線 ±C_CONTOUR_DEG 內 → 0，否則（偏上坡）1；其他夾法 0"""
    kw = r.get("kw") or {}
    return int(r.get("mode") == "C" and kw.get("contour_dev") is not None and float(kw["contour_dev"]) > C_CONTOUR_DEG)


def _rank_best(ok_):
    if not ok_:
        return None
    return min(ok_, key=_rank_key)


METHOD_KW = ("c", "fan", "side", "yaw", "tilt_offset", "yaw_rot", "slide_mm", "tip_below_top_mm")   # runB1:FB3-yaw：yaw_rot（整手轉角）也是夾法的一部分   # ISSUE-003c：夾法（method）的識別鍵；量測欄（t_ref、align_dev、wall_mm…）不進鍵


def method_key(r):
    """ISSUE-003c：一個候選／計畫的夾法字串＝mode + METHOD_KW 裡有的 kw（浮點取 1 位）。fail_ledger 存的就是這個字串。"""
    kw = r.get("kw") or {}
    f = lambda v: round(float(v), 1) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else v
    return "%s|%s" % (r.get("mode"), ",".join("%s=%s" % (k, f(kw[k])) for k in sorted(kw) if k in METHOD_KW))


def plan_part(cls, pts, cam, floor_z, nbs=(), inner=None, rim=None, est=None, base_xy=None, table=None, enable_m=None, ref_yaw=None, allow_reverse=None,
              exclude_methods=(), mid_ratio=None, ok_out=None):
    """一件：估姿態（或用給的 est）→ 依夾法順位產生候選 → 只用 L1／L2／L3／T45 拒絕 → 排序挑最好的；全被拒時回 ok False 與原因（只會是這四種）。
    ISSUE-003c：exclude_methods＝這件 fail_ledger 裡已失敗的夾法（method_key），這些候選跳過（why_counts["LEDGER"]）。"""
    t0 = time.perf_counter(); excl_m = set(exclude_methods or ())
    own = np.asarray(pts, float); own = own[np.isfinite(own).all(1)]
    e = est if est is not None else (PFC["estimate"](cls, own, cam, floor_z=floor_z) if mid_ratio is None else
                                     PFC["estimate"](cls, own, cam, floor_z=floor_z, mid_ratio=mid_ratio))   # runB1:FB2-2：同籃比例
    rec = dict(ok=False, cls=cls, est_ok=bool(e.get("ok")), why_counts={}, n_cand=0, notes={})
    if e.get("ok"):
        rec.update(tilt_est=e["tilt_deg"], plate_on_top=e["plate_on_top"], frame=e.get("frame"), flags=e.get("flags", []), meas=e.get("meas"))
        order = _mode_order(cls, e["tilt_deg"], e["plate_on_top"], e)   # W12c：M 不再無條件排第一；只在「選到的夾法有障礙」時才試（見下）
    else:
        rec["notes"]["estimate"] = "姿態估不出（%s）：無候選，待就地抬高重看" % ",".join(e.get("flags", []))
        order = []
    rec["order"] = order
    NB = [np.asarray(p, float) for p in nbs if p is not None and len(p)]
    NBall = np.vstack(NB) if NB else np.zeros((0, 3))
    own_gap = wall_gap(own, inner, rim) if (inner is not None and rim is not None) else 9.9   # spec03-003b L5
    ok_ = []

    def _eval(modes, rank0, e_, tie=False, yaw_only=False, wslide=False):
      for rank, mode in enumerate(modes, rank0):
        if tie and mode == "C":
            rank = 0                                                       # ISSUE-003f（Lin D2）：斜躺法蘭 C 與 A 同序位
        if mode == "M":
            cands, why0 = _cands_m(e_, own, inner)
        elif mode == "T" or wslide:                                        # M2b：T／W 滑動才要牆（inner）；其他夾法照舊呼叫（測試會 spy 這個簽名）
            cands, why0 = _cands(cls, e_ if e_.get("ok") else None, mode, own, floor_z, inner=inner, wslide=wslide)
        else:
            cands, why0 = _cands(cls, e_ if e_.get("ok") else None, mode, own, floor_z)
        if yaw_only:                                                       # runB1:FB3-yaw：第二輪只評估整手轉 yaw 的候選
            cands, why0 = _yaw_turns(cands), None
        if why0:
            key = why0.split("：")[0] if why0.startswith("L1") else "note:" + why0
            rec["why_counts"][key] = rec["why_counts"].get(key, 0) + 1
        for kw, c, a, tcp, width in cands:
            mc = None
            if mode == "M":                                                    # ISSUE-003g ④：M 候選全數記錄（含被拒原因），供 .npz 快照查
                mc = dict(kw=kw, c=[float(v) for v in c], tcp=[float(v) for v in tcp], width=None if width is None else float(width), why=None)
                rec.setdefault("m_cands", []).append(mc)
            if excl_m and method_key(dict(mode=mode, kw=kw)) in excl_m:        # ISSUE-003c：失敗過的夾法不再規劃
                if mc is not None:
                    mc["why"] = "LEDGER"
                rec["why_counts"]["LEDGER"] = rec["why_counts"].get("LEDGER", 0) + 1; continue
            rec["n_cand"] += 1; c = np.asarray(c, float); a = np.asarray(a, float); tcp = np.asarray(tcp, float)
            q, yaw, tsg = hand_quat(list(c), list(a))
            tcode, trec = tilt_rule(tcp, c, tsg, floor_z, base_xy, table, allow_reverse=allow_reverse)          # R6：只計算帶號手斜與方向，不拒絕
            if tcode:
                if mc is not None:
                    mc["why"] = tcode
                rec["why_counts"][tcode] = rec["why_counts"].get(tcode, 0) + 1; continue
            clr = None if kw.get("clear_mm") is None else float(kw["clear_mm"]) / 1000 + HAND["open_margin"] / 2   # runB1:FB3-yaw：轉 yaw 的管要讓出的開口
            too_wide = width is not None and (width + HAND["open_margin"] > HAND["open_max"] or (clr is not None and clr > HAND["open_max"]))
            open_m = HAND["open_max"] if (width is None or too_wide) else max(width + HAND["open_margin"], clr or 0.0)
            bx_all = [_boxes(tcp, c, a, open_m, s) for s in SWEEP]; K = np.vstack([_corners(b) for b in bx_all])
            why = None
            if K[:, 2].min() < floor_z - 0.001:
                why = "L2"
            elif inner is not None and rim is not None:
                low = K[:, 2] < rim
                ins = (K[:, 0] >= inner[0][0]) & (K[:, 0] <= inner[1][0]) & (K[:, 1] >= inner[0][1]) & (K[:, 1] <= inner[1][1])
                if np.any(low & ~ins):
                    why = "L3"
            wc = None; hw = None
            if why is None and inner is not None and rim is not None:
                wc = finger_wall_clear(list(tcp), yaw, tsg, open_m, inner, rim, float(tcp[2] - a[2] * HAND["pre_m"]))
                if wc < 0:
                    why = "L3"
            if why is None and inner is not None and rim is not None and ENABLE_L4:
                hw = AF["hand_wall_mm"](tcp, _qmat(q), a, HAND["pre_m"], z_top=float(rim) + HAND_SWEEP_ABOVE_RIM_M)            # spec03-003b L4：剛性手（指、指節、手掌）＋link_6 對四面牆，接近／撤出全線
                if hw is not None and hw < M_HAND_WALL_MM:
                    why = "L4"
            if why is None and ENABLE_L5 and inner is not None and rim is not None and len(NBall) and pinch_wall(NBall, tcp, c, a, open_m, inner, rim, own_near_wall=OWN_NEAR_WALL_M is not None and own_gap < OWN_NEAR_WALL_M):
                why = "L5"                                                         # spec03-003b L5：會被一起夾住的鄰件貼牆
            if why:
                if mc is not None:
                    mc["why"] = why
                rec["why_counts"][why] = rec["why_counts"].get(why, 0) + 1
                rf = rec.setdefault("rejected_fingers", [])
                if len(rf) < REJECTED_FINGERS_MAX:
                    rf.append(dict(why=why, mode=mode, tcp=[float(v) for v in tcp], c=[float(v) for v in c], a=[float(v) for v in a], open_m=float(open_m)))
                continue
            pp, pp_rec = pos_pref(tcp, yaw, trec["tilt_signed"], floor_z, table)      # GRP-06b-2（只排序）
            own_n = _swept_hits(own, bx_all, K); nb_n = _swept_hits(NBall, bx_all, K)
            pn = palm_hits(NBall, tcp, _qmat(q)) if len(NBall) else 0     # runB1:FB3-yaw：手掌／指節沿接近全線碰到的鄰件點
            po = palm_hits(own, tcp, _qmat(q), pre_m=0)                   # R2b：手掌／指節在夾點壓到目標自己的點數（只排序、不拒絕）
            if mc is not None:
                mc.update(ok=True, own_hits=int(own_n), nb_hits=int(nb_n))
            wf, wf_rec = finger_layer_width(own, tcp, c, a, open_m=open_m)        # W7：每個候選都量手指層的寬（兩指墊之間）
            if own_n > 3:
                wf_rec["uncertain"] = f"指墊吃進自己的點 {own_n}：實際接觸位置可能和規劃不同"
            ok_.append(dict(rank=rank, cls=cls, mode=mode, kw=kw, tcp=[float(v) for v in tcp], c=[float(v) for v in c], a=[float(v) for v in a],
                            quat=[float(v) for v in q], yaw_deg=round(yaw, 2), tilt_deg=round(tsg, 2), open_m=round(open_m, 4),
                            width_m=None if width is None else round(width, 4), width_unmeasured=width is None, too_wide=bool(too_wide),
                            own_hits=int(own_n), nb_hits=int(nb_n), palm_nb_hits=int(pn), palm_own_hits=int(po), pre=[float(v) for v in tcp - a * HAND["pre_m"]],
                            wall_clear_mm=None if wc is None else round(1000 * wc, 1), hand_wall_mm=hw, tilt_signed=trec["tilt_signed"], direction=trec["direction"],
                            yaw_from_view_a=round(yaw_from_ref(yaw, ref_yaw), 1),
                            tilt_table=trec.get("table"), tilt_table_ok=trec.get("table_ok"),
                            width_finger_m=None if wf is None else round(wf, 4), width_finger=wf_rec,
                            **({} if pp_rec is None else dict(pos_pref=pp, pos_pref_rec=pp_rec))))

    tie = bool(e.get("ok")) and _ac_same_rank(cls, e["tilt_deg"], order)
    if tie:
        rec["ac_same_rank"] = True
    _eval(order, 0, e, tie)
    if e.get("ok") and len(NBall) and not any(_nb_total(r) == 0 and r["mode"] != "D" for r in ok_):
        # runB1:FB3-yaw（Lin Q3／Q4=A）＋R2a：原本的候選全碰鄰件 → 整手轉 yaw 再評估一輪（轉後仍碰的候選也留著參加排序，不丟棄）。
        # 有不碰鄰件的候選時不跑（沒鄰件時行為同修前；bracket_mid 的 c_perp 無碰撞時也不跑，不改 FB1 結果）
        n0 = len(ok_); _eval([m_ for m_ in order if m_ != "D"], 0, e, yaw_only=True); rec["yaw_pass"] = len(ok_) - n0
    if cls == "bracket_end" and e.get("ok") and "W" in order and not any(r["mode"] in ("A", "W") for r in ok_):
        # M2b：A／W 的候選全被 L1–L5（貼牆卡角時多半 L3）拒絕 → 再評 W 的「滑向開闊側＋手斜對齊板法向」新候選（原 W 候選不變；A／W 有任何可行候選時不跑，行為同修前）
        n0 = len(ok_); _eval(["W"], order.index("W"), e, wslide=True)
        keep_ = [r for r in ok_[n0:] if not (int(r["own_hits"]) > 3 or int(r["palm_own_hits"]) > 3 or r["too_wide"] or _nb_total(r) > 0)]    # 新候選只收乾淨的（不因為「有東西可夾」就收進吃進自己／碰鄰件的）
        rec["w_slide"] = dict(n_new=len(ok_) - n0, n_clean=len(keep_)); del ok_[n0:]; ok_.extend(keep_)
    if cls == "flange_round" and e.get("ok") and not ok_ and not rec["why_counts"].get("LEDGER"):
        # ISSUE-003e B1（Lin D7）：flange 的 A／C 可行候選合計 0（且不是 fail_ledger／exclude_methods 排空）才用 D 當最後 Liveness 保底
        rec["d_fallback"] = True; rec["order"] = list(order) + ["D（保底）"]
        _eval(["D"], len(order), e)
    # W12c（Lin 11/17「測躺的mid用斜45度去夾本身沒有問題，問題是夾取的方向如果有障礙物…就應該要改成判斷能不能從孔內夾」）：
    # 照原本順位選出的夾法「有障礙」（OBSTACLE 的量超過門檻，或沒有任何可行候選）時，才找管口環（W10 top_ring，用這件自己的點）；
    # 找到就評估 M，M 有可行候選就改選 M（排第一）。不擋 A：沒障礙、沒環、M 不可行時照舊。M 仍受 ENABLE_M 管（Lin 看圖後才開）。
    m_on = (ENABLE_M if enable_m is None else enable_m) and cls == "bracket_mid" and e.get("ok")
    if m_on and _standing_mid(cls, e):
        # ISSUE-003e C1（Lin D3／D6）：側立 mid 不受 obstructed(b0) 前提限制，找到管口環就評估 M，與 A 同序位（rank 0），交 _rank_key 選
        ring = (e.get("diag") or {}).get("top_ring") or PFC["top_ring"](own)
        rec["m_try"] = dict(why=["側立"], ring={k_: ring.get(k_) for k_ in ("found", "r_mm", "ring_frac", "hollow_frac", "cover_deg")})
        if ring.get("found"):
            n0 = len(ok_); _eval(["M"], 0, dict(e, diag=dict(e.get("diag") or {}, top_ring=ring)))
            rec["m_try"]["m_ok"] = len(ok_) - n0
            rec["order"] = list(order) + ["M（側立）"]
    elif m_on:
        b0 = _rank_best(ok_); why_o = obstructed(b0)
        if why_o:
            ring = (e.get("diag") or {}).get("top_ring") or PFC["top_ring"](own)
            rec["m_try"] = dict(why=why_o, ring={k_: ring.get(k_) for k_ in ("found", "r_mm", "ring_frac", "hollow_frac", "cover_deg")},
                                before=None if b0 is None else dict(mode=b0["mode"], kw=b0["kw"], own_hits=b0["own_hits"], nb_hits=b0["nb_hits"], wall_clear_mm=b0["wall_clear_mm"]))
            if ring.get("found"):
                n0 = len(ok_); _eval(["M"], -1, dict(e, diag=dict(e.get("diag") or {}, top_ring=ring)))
                rec["m_try"]["m_ok"] = len(ok_) - n0
                rec["order"] = ["M（有障礙）"] + list(order)
    rec["n_ok"] = len(ok_)
    if ok_out is not None:
        ok_out.extend(ok_)                                                 # 供測試讀全部可行候選（預設 None＝行為不變）
    if ok_:
        # W12-a：B 先比「和板面垂直的參考手斜差多少」（每 5° 一格），再比自身點、鄰件點、|手斜|；其他夾法沒有 align_dev（＝0），排序照舊
        # W12-b：M 再比「外指離籃牆」（遠的優先，每 5 mm 一格；Reviewer「只取離籃牆遠的那一側」），其他夾法沒有 wall_mm（＝0），排序照舊
        # W13（Lin 11/16「『怎麼轉都能夾』的零件，不能再有不必要的旋轉」）：同一夾法、同樣自身點／鄰件點時，yaw 離 view A 近的優先（每 5° 一格，180° 對稱）；
        # 只排序、不擋。管軸水平的 A／B／W 同一夾法的候選 yaw 都一樣，這一級不起作用；起作用的是任意 yaw 的 A（yawNN）、C、D
        best = _rank_best(ok_)
        ranked = sorted(ok_, key=_rank_key)
        rec.update(ok=True, mode_rank=best["rank"], **{k: v for k, v in best.items() if k != "rank"})   # ISSUE-003a：mode_rank 給跨件挑選用
        # R1a：去重相同的 (method_key, tcp@1mm, tilt@0.1deg)，保留排序供 S2 逐候選預檢
        _seen_c, _cand_list = set(), []
        for _cd in ranked:
            _ck = (method_key(_cd), tuple(round(float(v), 3) for v in _cd["tcp"]), round(float(_cd.get("tilt_deg", 0.0)), 1))
            if _ck not in _seen_c:
                _seen_c.add(_ck); _cand_list.append(_cd)
        rec["cands"] = _cand_list
        rec["nb_sides"] = nb_sides(NBall, best["tcp"], best["c"], best["a"], best["open_m"])        # runB1:FB3-rank：左右被鄰件夾住（跨件排序用）
        same = [r for r in ok_ if r["rank"] == best["rank"]]
        rec["own_hits_range_same_mode"] = [min(r["own_hits"] for r in same), max(r["own_hits"] for r in same)]   # 記錄：同夾法候選的自身點範圍
    else:
        rec["not_this_round"] = sorted(k for k in rec["why_counts"] if k in BLOCKING)
    rec["ms"] = round(1000 * (time.perf_counter() - t0), 1)
    return rec


TOP_N = 8   # ISSUE-003a：每輪最多評估的可見件數（時間預算內）

RESTRICTED_MODES = ("M", "W", "T")   # ISSUE-003b（Lin D1）：受限夾法 → T2。runB1:FB3-rank：C 移出（Lin Q4=A「Mode C 鎖死 T2」）
TIER_THRESHOLDS = {}   # ISSUE-003b（Lin D1、D6）：分層數值門檻，只准放 tools/tier_separation.py 判定 ADOPT 的特徵（目前無）；OBSTACLE 的 151 是避障規則，不是分層門檻


def tier_of(r, fails=0):
    """ISSUE-003b（Lin D1）：T1–T4 信心分層，純類別條件（全由點雲／手指遮罩得出，不用 CAD、真值或任何點數門檻）。
    1=T1 乾淨；2=T2 受限夾法 M／W；3=T3 困難／被遮（量不到寬度、寬度超過開口＝被圓盤遮住、只剩 Mode D、反方向退路）；
    4=T4 失敗過（每件失敗次數 >= 1）。T4 仍可被選，只排在 T1–T3 之後（Lin D5）。"""
    if int(fails or 0) >= 1:
        return 4
    # runB1:FB3-rank（Lin Q4=A）：取消「反方向規則擋掉斜角只剩直下 → T3」（k4 乾淨的 id 1／3 被誤降）與「夾法 C 鎖死 T2」；
    # 層級仍是純類別條件（Lin D1／D6，不看點數）——碰鄰件、左右被夾、大傾角改由 crowd_of 在跨件排序中降級
    if r.get("width_unmeasured") or r.get("too_wide") or r.get("mode") == "D":
        return 3
    if r.get("mode") in RESTRICTED_MODES:
        return 2
    return 1


def crowd_of(r):
    """runB1:FB3-rank（Lin Q4=A）：環境難易度。0＝開闊易夾（不碰鄰件、左右沒被夾、|手斜| < S2_TILT_DEG）；
    1＝開闊但大傾角（|手斜| ≥ S2_TILT_DEG）；2＝壅擠（指墊或手掌／指節碰到鄰件，或沿 c 左右都有鄰件）。"""
    if _nb_total(r) > 0 or int(r.get("nb_sides") or 0) >= 2:
        return 2
    return 1 if abs(float(r.get("tilt_deg") or 0.0)) >= S2_TILT_DEG else 0


def _cross_key(r):
    """ISSUE-003b：跨件比較鍵——先比層級，同層才用單件排序鍵 _rank_key。"""
    return (r.get("tier", 4),) + tuple(_rank_key(r))


def _pick_key(r, i):
    """ISSUE-003b（Lin D8）：plan_round 選件鍵＝(層級, deferred, 同層單件排序鍵, 原順序)；deferred 不得先於層級。
    runB1:FB3-rank（Lin Q4=A）：層級組＝(失敗過 T4, 重度壅擠或盲夾 D, 層級, 壅擠度 crowd_of)——重度壅擠（鄰件點多／左右被夾）的件
    排在所有不壅擠、非盲夾的件之後；同組內層級先比（T1 先於 T3，輕碰鄰件的 T1 不輸給 T3），同層再比壅擠度（開闊 → 大傾角 → 輕碰）；
    T4 仍排最後（Lin D5）；同組再比鄰件碰撞點數，才是單件排序鍵。"""
    ck = tuple(_cross_key(r)); cw = crowd_of(r)
    return ((int(ck[0] >= 4), int(_heavy_or_blind(r)), ck[0], cw), bool(r.get("deferred")), (_nb_total(r),) + ck[1:], i)


CROWD_HEAVY_PTS = 20     # runB1:FB3-rank：指墊＋手掌掃到這麼多鄰件點以上＝重度壅擠（跨件排序參數，不是分層門檻；點數口徑同 SIDE_MIN_PTS 濾雜點的量級）


PRESS_NEAR_M = 0.07       # M2c（DECISIONS #24(l) ③）：另一偵測中心離目標水平 ≤ 7 cm 且 ...
PRESS_DZ_M = 0.04         # ... 中心高 ≥ 4 cm ＝ 目標上面壓著一件（先夾上面那件、下面那件延後；只改順序）


def press_map(items, near_m=None, dz_m=None):
    """M2c（純；只用偵測中心）：items = [(id, (x, y, z) 偵測中心)]。回 {id: [壓在它上面的 id…]}：另一件中心離它水平 ≤ near_m 且中心高 ≥ dz_m。沒有被壓的件不進字典。"""
    near_m = PRESS_NEAR_M if near_m is None else float(near_m); dz_m = PRESS_DZ_M if dz_m is None else float(dz_m)
    out = {}
    for i, ci in items:
        ci = np.asarray(ci, float)
        ab = [j for j, cj in items if j != i and np.hypot(cj[0] - ci[0], cj[1] - ci[1]) <= near_m + 1e-12 and float(cj[2]) - float(ci[2]) >= dz_m - 1e-12]
        if ab:
            out[i] = ab
    return out


def _track_center(t):
    """偵測中心：track 自帶 center（live_pick 的追蹤器中心）；沒有就用自身點雲的平均。"""
    if t.get("center") is not None:
        return np.asarray(t["center"], float)[:3]
    return np.asarray(t["pts"], float).reshape(-1, 3).mean(0)


def press_redirect(tried, ok_i, bi, s2_on=True):
    """M2c（DECISIONS #24(l) ③，純算＋S2）：選定的件 tried[bi] 若有「壓在它上面、這輪可行、沒延後」的件（tried[bi]["pressed_by"]）→ 改選上面那件；上面那件還被更上面的壓著就再往上（最多到沒有為止）。
    上面那件要過 S2（_s2_pick 逐候選 IK）才採用；過不了就維持原選（不卡住）。只改順序：不新增排除或放棄。回 (新 bi, 記錄 list[dict(from, to, via)], 多出來的 S2 紀錄)。"""
    log = []; extra = []; cur = bi; seen = {bi}
    while tried[cur].get("pressed_by"):
        ups = [i for i in ok_i if tried[i]["id"] in tried[cur]["pressed_by"] and i not in seen]
        if not ups:
            break
        ups.sort(key=lambda i: _pick_key(tried[i], i)); new = None
        sel = _s2_pick(tried, ups) if s2_on else None
        if sel is None:                                                    # S2 關閉／資料檔不可用：直接取鍵最小的
            new = ups[0]
        elif sel[0] is not None:
            new = sel[0]; extra.extend(sel[1])
        else:
            extra.extend(sel[1])
        if new is None:
            break
        log.append(dict(frm=tried[cur]["id"], to=tried[new]["id"]))
        seen.add(new); cur = new
    return cur, log, extra


def _heavy_or_blind(r):
    """runB1:FB3-rank（Lin Q4=A）：跨件排序的第一道組別（T4 之後）。1＝重度壅擠（鄰件點 ≥ CROWD_HEAVY_PTS，或沿 c 左右都被鄰件夾住）
    或盲夾 Mode D；0＝其他。0 組內才比層級（T1 先於 T3）→ 輕碰鄰件的 T1 不會輸給盲夾 T3；重度壅擠件排在所有不壅擠、非盲夾的件之後。"""
    return r.get("mode") == "D" or _nb_total(r) >= CROWD_HEAVY_PTS or int(r.get("nb_sides") or 0) >= 2


ENABLE_PRE_MOVE = True             # M2c：移動前合格檢查總開關（測試用假 plan_part 的 tcp 與假點雲沒有幾何關係，tests/fakes/world_seam.load_cloud_grasp 載入時關掉；真實規劃一律開）
PRE_MOVE_RADIUS_M = 0.030          # M2c（DECISIONS #24(l) ②）：移動前合格檢查的確認圓半徑，同 live_pick.PRE_CONFIRM_RADIUS_M（預備高度確認圓）
PRE_MOVE_BAND_M = (0.020, 0.020)   # 規劃 top_z − 0.020 .. top_z + 0.020，同 live_pick.PRE_CONFIRM_BAND_M


def pre_move_pts(pts, tcp, top_z, radius_m=None, band=None):
    """M2c（純）：規劃點雲在「夾點 xy 為圓心、半徑 30 mm」且「高度 top_z ±20 mm」帶內的點數（預備高度確認圓會看的那一塊；live_pick.plan_circle_z 同一個圓與帶）。"""
    radius_m = PRE_MOVE_RADIUS_M if radius_m is None else float(radius_m); band = PRE_MOVE_BAND_M if band is None else band
    if pts is None or top_z is None:
        return None
    a = np.asarray(pts, float).reshape(-1, 3)
    if len(a) == 0:
        return 0
    a = a[np.isfinite(a).all(1)]
    m = ((a[:, 0] - float(tcp[0])) ** 2 + (a[:, 1] - float(tcp[1])) ** 2 <= radius_m ** 2) & (a[:, 2] >= float(top_z) - band[0]) & (a[:, 2] <= float(top_z) + band[1])
    return int(m.sum())


def pre_move_filter(r, pts, top_z, enable=None):
    """M2c（DECISIONS #24(l) ②；只用規劃點雲與 top_z）：規劃好、移動前，逐候選看預備高度確認圓（半徑 30 mm × top_z ±20 mm 帶）裡的規劃點雲有沒有點；0 點的候選不合格（到了預備高度
    一定「圓內有點、都不在目標高度」而白飛一趟）→ 換 r["cands"] 排序裡下一個合格的（提升為該件的計畫，同 _s2_pick）；都不合格 → r["ok"]=False（沒有候選，
    交給既有的排隊末／就地重看路徑；不寫 PartFails、不算放棄）。r 不 ok、沒有 top_z／點雲時不動。回 r（原地修改）。只在有候選被擋時才加欄位 pre_move。"""
    if not (ENABLE_PRE_MOVE if enable is None else enable) or not r.get("ok") or pts is None or top_z is None:
        return r
    cl = list(r.get("cands") or [r])
    if not all("tcp" in cd for cd in cl):
        return r
    n_of = [pre_move_pts(pts, cd["tcp"], top_z) for cd in cl]
    good = [i for i, n in enumerate(n_of) if n is None or n > 0]
    if len(good) == len(cl):
        return r
    dropped = [dict(method=method_key(cd) if "kw" in cd else cd.get("mode"), mode=cd.get("mode"), tcp=[round(float(v), 4) for v in cd["tcp"]]) for i, cd in enumerate(cl) if i not in good]
    info = dict(n_cand=len(cl), n_dropped=len(dropped), dropped=dropped[:5], radius_m=PRE_MOVE_RADIUS_M, band_m=list(PRE_MOVE_BAND_M), top_z=round(float(top_z), 4))
    if not good:
        r["ok"] = False; r["pre_move"] = dict(info, none_left=True); r["not_this_round"] = ["PRE_MOVE"]
        r["why_counts"] = dict(r.get("why_counts") or {}, PRE_MOVE=len(cl))
        return r
    keep = [cl[i] for i in good]
    if good[0] != 0:                                                       # 當前計畫（排序第一）被擋 → 提升第一個合格的（同 _s2_pick）
        cd = keep[0]
        r.update(mode_rank=cd.get("rank", r.get("mode_rank")), **{k: v for k, v in cd.items() if k != "rank"})
        r["method"] = method_key(r); r["tier"] = tier_of(r, r.get("fails", 0))
    r["cands"] = keep; r["pre_move"] = info
    return r


def _plan_led(t, nbs, cam, floor_z, inner, rim, base_xy, ref_yaw, fail_ledger, allow_reverse=None, extra=None, mid_ratio=None, planner=None):
    """ISSUE-003c：一件照 fail_ledger 規劃（排除失敗夾法）；排除後不可行而不排除可行 → 用不排除的，標 ledger_fallback（Lin D1）。
    補 fails（max(track、ledger)）、可行時補 tier 與 method。"""
    led = set((fail_ledger or {}).get(t["id"]) or ())
    kw = dict(base_xy=base_xy, ref_yaw=ref_yaw) if allow_reverse is None else dict(base_xy=base_xy, ref_yaw=ref_yaw, allow_reverse=allow_reverse)
    if mid_ratio is not None:
        kw["mid_ratio"] = mid_ratio                                         # runB1:FB2-2
    plan_part_ = planner or plan_part                                       # planner＝測試注入點（預設 plan_part）
    r = plan_part_(t["cls"], t["pts"], cam, floor_z, nbs, inner, rim, exclude_methods=tuple(sorted(led)), **kw) if led else \
        plan_part_(t["cls"], t["pts"], cam, floor_z, nbs, inner, rim, **kw)
    if led and not r["ok"]:
        r0 = plan_part_(t["cls"], t["pts"], cam, floor_z, nbs, inner, rim, **kw)
        if r0["ok"]:
            r0["ledger_fallback"] = True; r0["ledger_blocked"] = r.get("why_counts"); r = r0
    if extra:
        r.update(extra)
    r["fails"] = max(int(t.get("fails", 0) or 0), len(led))
    if led:
        r["fail_ledger"] = sorted(led)
    if r["ok"]:
        tz_ = t.get("top_z") if t.get("top_z") is not None else (float(np.percentile(np.asarray(t["pts"], float)[:, 2], 99)) if len(t["pts"]) else None)
        pre_move_filter(r, t["pts"], tz_)                                   # M2c（#24(l) ②）：確認圓內規劃點雲 0 點的候選不合格；都不合格 → ok False（無候選）
    if r["ok"]:
        r["tier"] = tier_of(r, r["fails"]); r["method"] = method_key(r)
    return r


def _s2_check(r):
    """S2 預檢（一個候選／計畫 r，要有 tcp／quat／a）：下降段 IK 殘差 ≤1 mm／0.5°、手網格不侵入籃牆、link_4/5/6 離 −Y 牆 ≥ s2_link_margin。
    M5a：另量 l3＝肘（link_3_u 網格）離 −Y 牆最短距 mm；l3 ≥ M_ELBOW_WALL_MM 才算通過（現為 0.0＝不多擋，只把 l3 記進 S2 紀錄）。
    回 (通過, dict(min_link_mm, l3, l4, l5, l6, ik_mm, thr_mm, l3_thr_mm, ok))。"""
    s = AF["stage2"](np.asarray(r["tcp"], float), _qmat(r["quat"]), np.asarray(r["a"], float), HAND["pre_m"])
    thr = s2_link_margin(r)                                                         # spec03-003b：斜夾用較大的連桿離牆門檻
    m = min(s["l4"], s["l5"], s["l6"]); l3 = s.get("l3", 9e9)                         # 舊版／假 stage2 沒有 l3 → 視為離牆很遠
    good = bool(s["pos_mm"] <= 1.0 and s["rot_deg"] <= 0.5 and s["hand_intr_mm"] <= 0 and m >= thr and l3 >= M_ELBOW_WALL_MM)
    return good, dict(min_link_mm=m, l3=l3, l4=s["l4"], l5=s["l5"], l6=s["l6"], ik_mm=s["pos_mm"], thr_mm=thr, l3_thr_mm=M_ELBOW_WALL_MM, ok=good)


def _s2_pick(tried, ok_i):
    """ISSUE-003h S2 ＋ R1a ＋ M1b-r4（DECISIONS #24(g)(i)）：可行件依 _pick_key 排序逐一檢查（最多 S2_SCAN_MAX 件），每件依序驗 cands 裡各候選的下降段 IK
    （arm_fk.stage2），取第一個通過的候選。某件首選被 S2 擋掉、退到同件較差候選（例如盲夾 D）時，該件的選件鍵（層級、壅擠、單件排序鍵）要以「實際通過的候選」重算，
    再與別件比：已通過件的有效鍵 <= 下一件「未降級的原鍵」就停（後面的件不可能更好，不多做 IK）；否則繼續檢查下一件，最後取有效鍵最小的件，
    升級為該件計畫並當選件。每輪評估件數、時間預算不變；不新增排除或放棄件。
    回 (tried 索引或 None＝全不過, log)；arm_fk 資料檔不可用回 None（略過 S2）。"""
    if not AF["AVAILABLE"]:
        return None
    cand = [i for i in ok_i if all(k in tried[i] for k in ("tcp", "quat", "a"))]   # 記錄缺夾取幾何（如假 plan_part）→ 不入 S2
    if not cand:
        return None
    log = []
    order = sorted(cand, key=lambda i: _pick_key(tried[i], i))[:S2_SCAN_MAX]        # 逐件逐候選檢查；上限見 S2_SCAN_MAX
    best = None                                                                      # (有效鍵, 件索引, 通過的候選 cd, 候選 index)
    for n, i in enumerate(order):
        r0 = tried[i]
        if best is not None and best[0] <= _pick_key(r0, i):
            break                                                                    # 已有通過件的有效鍵不輸給這件（及之後各件）的原鍵 → 不必再驗
        clist = list(r0.get("cands") or [r0])
        for ci, cd in enumerate(clist):
            if not all(k in cd for k in ("tcp", "quat", "a")):
                continue
            r = r0 if cd is r0 else {**r0, **{k: v for k, v in cd.items() if k != "rank"}}
            good, ent = _s2_check(r)
            log.append(dict(id=r0["id"], mode=r.get("mode"), method=method_key(r), cand_idx=ci, **ent))
            if good:
                if cd is not r0:
                    r = dict(r, mode_rank=cd.get("rank", r0.get("mode_rank")), method=method_key(r))
                    r["tier"] = tier_of(r, r.get("fails", 0))
                key = _pick_key(r, i)
                if best is None or key < best[0]:
                    best = (key, i, cd, ci)
                break                                                                # 同件第一個通過的候選即為該件的 S2 後夾法
    if best is None:
        return None, log
    _, i, cd, ci = best
    r0 = tried[i]
    if cd is not r0:
        r0.update(mode_rank=cd.get("rank", r0.get("mode_rank")), **{k: v for k, v in cd.items() if k != "rank"})
        r0["method"] = method_key(r0)
        r0["tier"] = tier_of(r0, r0.get("fails", 0))
    return i, log


def s2_link_margin(r):
    """spec03-003b（純）：S2 連桿 link_4/5/6 離 −Y 牆門檻 mm。|手斜| < S2_TILT_DEG：M_WALL_MM（原量測值）；斜夾：M_LINK_WALL_TILT_MM。
    量到（run 20261207-125923／132834 seed=3 k1，斜 60°、手頂朝基座）：stage2 在實際停住姿態算 l4＝17.7 mm，實機 link_4 卻貼 yn 牆 81 幀 →
    斜夾時 stage2 連桿幾何至少低估 18 mm。"""
    return M_LINK_WALL_TILT_MM if abs(float(r.get("tilt_deg") or 0.0)) >= S2_TILT_DEG else M_WALL_MM


def _s2_mark(tried, log):
    """R1a：S2 全部候選都判不過的件在 tried 該筆標 s2_deferred（同件有任一候選通過則不標）；回不重複 id 清單。"""
    passed = {e["id"] for e in log if e["ok"]}
    ids = list(dict.fromkeys(e["id"] for e in log if not e["ok"] and e["id"] not in passed))
    id_set = set(ids)
    for r in tried:
        if r["id"] in id_set:
            r["s2_deferred"] = True
    return ids


def _peer_mq(t, tracks, cam, floor_z, top):
    """runB1:FB2-2：bracket_mid 的同籃比例（無參數函式，要用才算）；其他類別 None。正向與反向退路兩條路徑共用同一份。"""
    if t.get("cls") != "bracket_mid":
        return None
    return lambda: PFC["_mid_peer_ratio"]([u["pts"] for u in sorted(tracks, key=lambda u: -top(u)) if u.get("cls") == "bracket_mid" and u["id"] != t["id"]], cam, floor_z)


def _swept(out, n_swept):
    """S2e：有續評（前 max_evals 件全不可行後又評了後面的件）時，plan 回傳記 swept_unseen＝續評件數；沒續評不加欄位。"""
    if n_swept:
        out["swept_unseen"] = n_swept
    return out


def plan_round(tracks, cam, floor_z, inner=None, rim=None, k_max=5, time_budget_s=3.0, exclude=(), first=(), base_xy=None, ref_yaw=None,
               top_n=None, clock=None, fail_ledger=None, planner=None, enable_s2=None, max_evals=None, sweep_unseen=False):
    """tracks = [dict(id, cls, pts, top_z, defer=False, fails=0)]。
    ISSUE-003c：fail_ledger＝{id: 已失敗的 method_key 集合}，規劃時排除；排除後該件沒有候選 → 不排除重算（ledger_fallback，Lin D1：
    退回 T4 排序中最高者重試，3 次上限是唯一停止規則）。fails＝max(track 的 fails, ledger 筆數) → tier_of 的 T4。排序：沒延後的 → first（上一輪沒估到的）→ 頂面高的。
    ISSUE-003a：不再「第一件可行就停」——時間預算內依序評估前 top_n（預設 TOP_N＝8）件，可行件用 _rank_key 跨件挑最好的
    （沒延後的優先；同分保持原順序）。前 top_n 件都不可行就繼續往下估，直到有可行件、估完或 time_budget_s 用完。
    k_max 只是「一批」的大小（記錄用）。clock＝計時函式（測試注入假時鐘；預設 time.perf_counter）。
    max_evals（P-det）：None＝照舊只看 time_budget_s；設了整數＝評估件數達 max_evals 即停（與時間無關，決定性；time_budget_s 傳 inf 就完全不看牆上時鐘）。
    被件數上限截掉的件照樣放進 not_evaluated，並回 eval_capped=True（live_pick 用它啟動「沒估到的下一輪先估」輪轉）。
    sweep_unseen（S2e 清空底線，Lin 2026-12-15 第 9 點 (a)）：True＝前 max_evals 件都不可行時不在上限截斷，接著評估還沒評過的件，直到找到第一個可行件、估完或
    time_budget_s 用完（找到後照原規則在下一件以 eval_capped 截斷；每輪固定評估 max_evals 件的規則不變，只在「前 max_evals 件全不可行」時才續評）。
    續評的件在 tried 逐件標 swept_unseen=True，plan 回傳多一欄 swept_unseen＝續評件數（沒續評就沒有這欄）。False（預設）＝照舊。
    回傳 dict(choice, plan, tried, n_tried, not_evaluated, ms)。"""
    clock = clock or time.perf_counter
    s2_on = ENABLE_S2 if enable_s2 is None else bool(enable_s2)             # 測試注入點（預設沿用模組 ENABLE_S2）
    top_n = TOP_N if top_n is None else max(1, int(top_n))
    t0 = clock(); first = set(first)
    T = [t for t in tracks if t["id"] not in exclude and t.get("pts") is not None and len(t["pts"])]
    top = lambda t: float(t.get("top_z") if t.get("top_z") is not None else np.percentile(np.asarray(t["pts"])[:, 2], 99))
    T.sort(key=lambda t: (bool(t.get("defer")), t["id"] not in first, -top(t)))
    tried = []; batch = 0; budget_used = False; eval_capped = False; n_swept = 0
    max_evals = None if max_evals is None else max(1, int(max_evals))
    for i, t in enumerate(T):
        if i >= top_n and any(r["ok"] and crowd_of(r) == 0 and r.get("tier", 4) == 1 for r in tried):
            break                                                          # runB1:FB3-rank：前 top_n 件沒有開闊易夾的 T1 可行件（後面的件不可能排得更前）→ 時間預算內繼續往下估
        sweeping = False
        if max_evals is not None and i >= max_evals:
            if sweep_unseen and not any(r["ok"] for r in tried):
                sweeping = True                                            # S2e：前 max_evals 件全不可行 → 不判無可夾，續評還沒評過的件（找到第一個可行件即停）
            else:
                eval_capped = True; break                                  # P-det：每輪固定評估 max_evals 件（不看時鐘）；沒估到的在 not_evaluated
        if i and clock() - t0 > time_budget_s:
            budget_used = True; break
        batch = i // max(1, int(k_max))
        nbs = [u["pts"] for u in tracks if u["id"] != t["id"] and np.linalg.norm(np.mean(u["pts"], 0)[:2] - np.mean(t["pts"], 0)[:2]) < 0.25]
        mq = _peer_mq(t, tracks, cam, floor_z, top)                         # runB1:FB2-2：同籃比例，本輪 tracks 無狀態算（要用才算）
        r = _plan_led(t, nbs, cam, floor_z, inner, rim, base_xy, ref_yaw, fail_ledger, mid_ratio=mq, planner=planner); r.update(id=t["id"], batch=batch, deferred=bool(t.get("defer")))
        if sweeping:
            r["swept_unseen"] = True; n_swept += 1
        tried.append(r)
    n_tried = len(tried); not_eval = [u["id"] for u in T[n_tried:]]
    ok_i = [i for i, r in enumerate(tried) if r["ok"]]
    if len(ok_i) > 1:                                                      # M2c（#24(l) ③）：記錄「上面壓著一件這輪可行、沒延後的件」（選完之後才改順序，見下面 press_redirect）
        pm_ = press_map([(u["id"], _track_center(u)) for u in T])
        elig_ = {tried[i]["id"] for i in ok_i if not tried[i].get("deferred")}                # 已延後（累計失敗 3 次排隊末、追蹤不足 3 幀、S2 延後；GOAL §3）的上面那件不再壓著下面那件，不原地重夾；失敗 1–2 次（T4）的仍先夾（s1 k34：法蘭 fails=1）
        for i in ok_i:
            ab_ = [j for j in pm_.get(tried[i]["id"], []) if j in elig_]
            if ab_:
                tried[i]["pressed_by"] = ab_
    if ok_i:
        bi = min(ok_i, key=lambda i: _pick_key(tried[i], i))               # ISSUE-003b（Lin D8）：先比層級，同層才比 deferred
        s2 = _s2_pick(tried, ok_i) if s2_on else None                  # ISSUE-003h S2：Top-K 件跑手臂預檢，第一個過的當選件
        s2_def = []
        if s2 is not None and s2[0] is not None:
            bi = s2[0]
            s2_def = _s2_mark(tried, s2[1])                                  # 排在選件前面、S2 判不過的件也記 s2_deferred
        elif s2 is not None:
            # 逐件檢查（最多 S2_SCAN_MAX 件）全不過：不得改選未檢查的件（c03 漏洞 a）→ 這一輪不夾（choice=None）。
            # S2 判不過的件標 s2_deferred（只在本輪 out／tried 標記，不寫 DEFER_ROUNDS：那本帳只記「反方向不選」）
            s2_def = _s2_mark(tried, s2[1])
            out = dict(choice=None, plan=None, tried=tried, n_tried=n_tried, not_evaluated=not_eval,
                       ms=round(1000 * (clock() - t0), 1), s2=s2[1], s2_deferred=s2_def)
            if budget_used:
                out["budget_used"] = True
            if eval_capped:
                out["eval_capped"] = True
            return _swept(out, n_swept)
        press_log = []
        bi, press_log, s2_extra = press_redirect(tried, ok_i, bi, s2_on)       # M2c（#24(l) ③）：選到的件上面壓著一件可行件 → 改選上面那件（也要過 S2；過不了就維持原選）
        out = dict(choice=tried[bi]["id"], plan=tried[bi], tried=tried, n_tried=n_tried, not_evaluated=not_eval, ms=round(1000 * (clock() - t0), 1))
        if press_log:
            out["press_first"] = press_log
        if s2 is not None:
            s2 = (s2[0], list(s2[1]) + s2_extra)
            out["s2"] = s2[1]
            if s2_def:
                out["s2_deferred"] = s2_def
        if budget_used:
            out["budget_used"] = True
        if eval_capped:
            out["eval_capped"] = True
        return _swept(out, n_swept)
    if budget_used or eval_capped:
        out = dict(choice=None, plan=None, tried=tried, n_tried=n_tried, not_evaluated=not_eval, ms=round(1000 * (clock() - t0), 1))
        out["budget_used" if budget_used else "eval_capped"] = True
        return _swept(out, n_swept)
    return _swept(dict(choice=None, plan=None, tried=tried, n_tried=n_tried, not_evaluated=[], ms=round(1000 * (clock() - t0), 1)), n_swept)


def _tup(v):
    return None if v is None else tuple(float(x) for x in np.asarray(v, float).ravel())


def _flt(v):
    return None if v is None else float(v)


@dataclasses.dataclass(frozen=True)
class GraspPlan:
    """select_grasp() 選出的那一件、那一種夾法（ISSUE-001a）。數值欄是 float／float tuple，可逐欄位比對；raw＝原 plan dict（不參與比較）。"""
    choice: object = None
    ok: bool = False
    cls: object = None
    mode: object = None
    direction: object = None
    tcp: tuple = None
    c: tuple = None
    a: tuple = None
    quat: tuple = None
    yaw_deg: float = None
    tilt_deg: float = None
    tilt_signed: float = None
    open_m: float = None
    width_m: float = None
    method: object = None                                                   # ISSUE-003c：method_key（fail_ledger 用）
    raw: dict = dataclasses.field(default=None, compare=False, repr=False)

    @classmethod
    def from_round(cls, res):
        pl = res.get("plan")
        if res.get("choice") is None or not pl:
            return cls(choice=res.get("choice"), raw=pl)
        return cls(choice=res["choice"], ok=bool(pl.get("ok")), cls=pl.get("cls"), mode=pl.get("mode"), direction=pl.get("direction"),
                   tcp=_tup(pl.get("tcp")), c=_tup(pl.get("c")), a=_tup(pl.get("a")), quat=_tup(pl.get("quat")),
                   yaw_deg=_flt(pl.get("yaw_deg")), tilt_deg=_flt(pl.get("tilt_deg")), tilt_signed=_flt(pl.get("tilt_signed")),
                   open_m=_flt(pl.get("open_m")), width_m=_flt(pl.get("width_m")), method=pl.get("method") or method_key(pl), raw=pl)


def select_grasp(tracks, cam, floor_z, inner=None, rim=None, k_max=5, time_budget_s=3.0, exclude=(), first=(), base_xy=None, ref_yaw=None, background=False,
                 snapshot=None, top_n=None, clock=None, fail_ledger=None, max_evals=None, sweep_unseen=True):
    """唯一選件入口（ISSUE-001a；AGENTS.md §4 Selector）：一般夾取、連鎖 pre_q、離線重播都經這裡。
    回傳 plan_round 的 dict 再加 grasp=GraspPlan；background=True 時回傳已啟動的 PlanWorker（result() 是同一個 dict），不卡 Kit 主執行緒。
    snapshot=dict(dir=, n=None, writer=None, clock=None)（ISSUE-001d）：選完後另開背景執行緒寫 k{n}_select.npz，res["snapshot"]＝SnapshotJob；
    寫檔不延後回傳、超時或失敗只記 job.info["snapshot_dropped"]，不影響選擇結果。None＝不寫（預設，行為照舊）。
    sweep_unseen（S2e，預設 True）：前 max_evals 件全不可行時續評後面還沒評過的件（見 plan_round）；max_evals=None 時沒有作用。"""
    if background:
        return PlanWorker().start(tracks, cam, floor_z, inner, rim, k_max=k_max, time_budget_s=time_budget_s, exclude=exclude, first=first,
                                  base_xy=base_xy, ref_yaw=ref_yaw, snapshot=snapshot, top_n=top_n, clock=clock, fail_ledger=fail_ledger, max_evals=max_evals,
                                  sweep_unseen=sweep_unseen)
    res = plan_round(tracks, cam, floor_z, inner, rim, k_max=k_max, time_budget_s=time_budget_s, exclude=exclude, first=first, base_xy=base_xy, ref_yaw=ref_yaw,
                     top_n=top_n, clock=clock, fail_ledger=fail_ledger, max_evals=max_evals, sweep_unseen=sweep_unseen)
    res["grasp"] = GraspPlan.from_round(res)
    if snapshot is not None:
        sn = dict(snapshot)
        res["snapshot"] = SS["start_snapshot"](res, tracks, finger_corners, sn.pop("dir"), **sn)
    return res


class PlanWorker:
    """背景執行緒跑 select_grasp（不卡 Kit 主執行緒）。start() 立刻回來；done()／result() 由主執行緒每格畫面去看。例外寫進 result["error"]。
    外部請用 select_grasp(..., background=True)，不要直接建 PlanWorker。"""

    def __init__(self):
        self._t = None; self._res = None

    def start(self, *args, **kw):
        self._res = None
        def run():
            try:
                self._res = select_grasp(*args, **kw)
            except Exception as ex:                             # noqa: BLE001
                self._res = dict(choice=None, plan=None, tried=[], not_evaluated=[], grasp=None, error=f"{type(ex).__name__}: {ex}")
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self

    def done(self):
        return self._t is not None and not self._t.is_alive()

    def result(self):
        return self._res if self.done() else None


# ---------------------------------------------------------------- 已知答案與反向檢查（合成點雲；尺寸只在這裡用來造點雲）
def selftest():
    global ENABLE_PRE_MOVE
    ENABLE_PRE_MOVE = False                                    # M2c：自測的假規劃（plan_part 換成假函式）tcp 與假點雲沒有幾何關係；移動前合格檢查由 tests/test_m2c_pile_press.py 測
    ok = True; cam = np.array([0.49, -0.04, 1.153]); floor = 0.60; inner = ((0.1785, -0.2391), (0.8013, 0.3694)); rim = 0.7398
    PFD = _load(os.path.join(_CG_DIR, "pose_from_depth.py"), "pose_from_depth_cg")
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); print(("selftest ok : " if cond else "selftest FAIL: ") + name)
    def place(cls, R, xy):
        parts = PFD["_shape_parts"](cls); PL = np.vstack([p for p, _ in parts]); zmin = (PL @ R.T)[:, 2].min()
        o = np.array([xy[0], xy[1], floor - zmin]); return o, PFD["_synth"](cls, R, o, cam)
    TC = dict(flange_round=(0, 0, 0.0303), bracket_mid=(0, 0, 0.030), bracket_end=(0, -0.0225, 0.023))
    R0 = PFD["_axis_angle_R"]((1, 0, 0), 0)
    for cls, tilt, ax, exp in (("flange_round", 0, (1, 0, 0), "A"), ("flange_round", 120, (1, 0, 0), "A"), ("flange_round", 180, (1, 0, 0), "C"),
                               ("bracket_mid", 0, (1, 0, 0), "A"), ("bracket_mid", 180, (1, 0, 0), "B"), ("bracket_end", 0, (1, 0, 0), "A"), ("bracket_end", 180, (1, 0, 0), "W")):
        R = PFD["_axis_angle_R"](ax, tilt) @ PFD["_axis_angle_R"]((0, 0, 1), 25); o, P = place(cls, R, (0.45, 0.05))
        r = plan_part(cls, P, cam, floor - 0.003, (), inner, rim)
        if not r["ok"]:
            chk(f"{cls} tilt {tilt}: ok（why {r.get('why_counts')}）", False); continue
        g = o + R @ np.array(TC[cls]); dtcp = 1000 * np.linalg.norm(np.array(r["tcp"]) - g) if r["mode"] != "C" else None
        chk(f"{cls} tilt {tilt}: 夾法 {r['mode']}（應 {exp}）手斜 {r['tilt_deg']}、開口 {1000 * r['open_m']:.0f} mm" + ("" if dtcp is None else f"、TCP 離管心 {dtcp:.1f} mm（<8）"),
            r["mode"] == exp and (dtcp is None or dtcp < 8))
    o, P = place("bracket_end", R0, (0.45, 0.05)); r0 = plan_part("bracket_end", P, cam, floor - 0.003, (), inner, rim)
    # 處置 8（鄰件只記錄＋排序）：鄰件點塞滿夾點周圍 → 仍 ok，nb_hits 記下來
    ring = np.array(r0["tcp"]) + np.random.default_rng(0).normal(0, 0.03, (3000, 3)) * [1, 1, 0.3]
    r1 = plan_part("bracket_end", P, cam, floor - 0.003, [ring], inner, rim)
    chk(f"處置 8 反向：鄰件點塞滿周圍仍 ok（{r1['ok']}），鄰件點 {r1.get('nb_hits')} 只記錄", r1["ok"] and r1.get("nb_hits", 0) > 0)
    # 處置 9（自身點只排序）：把自己的點塞進每個方向的指墊位置 → 仍 ok、own_hits > 3（S0 會拒）
    fill = np.vstack([np.array(r0["tcp"]) + np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0]) * r_ + [0, 0, dz]
                      for y in range(0, 360, 5) for r_ in np.arange(0.035, 0.075, 0.004) for dz in (0.0, 0.02, 0.04)])
    r2 = plan_part("bracket_end", np.vstack([P, fill]), cam, floor - 0.003, (), inner, rim, est=PFC["estimate"]("bracket_end", P, cam, floor_z=floor - 0.003))
    chk(f"處置 9 反向：自身點塞進每個指墊位置仍 ok（{r2['ok']}），自身點 {r2.get('own_hits')}（>3，只排序）", r2["ok"] and r2.get("own_hits", 0) > 3)
    # 處置 9 排序：同一件，自身點少的候選排前面
    chk(f"處置 9 排序：選到的候選自身點數 {r2.get('own_hits')} ＝同夾法可行候選裡最少的（範圍 {r2.get('own_hits_range_same_mode')}）",
        r2["ok"] and r2["own_hits"] == r2["own_hits_range_same_mode"][0])
    # R6（原處置 12）：姿態估不出時不盲夾 Mode D → ok False、order []（待就地抬高重看）
    few = P[np.random.default_rng(1).choice(len(P), 120, replace=False)]
    r3 = plan_part("bracket_end", few, cam, floor - 0.003, (), inner, rim)
    chk(f"R6 反向：姿態估不出（{not r3['est_ok']}）→ 不盲夾 D（ok {r3['ok']}，order {r3.get('order')}）", (not r3["est_ok"]) and (not r3["ok"]) and r3.get("order") == [])
    # 處置 5（不擋太寬）＋R2a B1=1：量到的開口比夾爪最大還寬 → 該候選不被拒（too_wide True、開口＝最大），若有不超寬夾法則優先選不超寬者
    e_w = PFC["estimate"]("bracket_end", P, cam, floor_z=floor - 0.003); e_w = dict(e_w, meas=dict(e_w["meas"], tube_r_out=(0.06, "反向：寬 120 mm")))
    ok_w = []
    r4 = plan_part("bracket_end", P, cam, floor - 0.003, (), inner, rim, est=e_w, ok_out=ok_w)
    tw_c = [c for c in ok_w if c.get("too_wide") and c.get("open_m") == HAND["open_max"]]
    chk(f"處置 5 反向：量到寬 120 mm 候選仍留（{len(tw_c)} 個 too_wide、開口＝最大），且 ok（{r4['ok']}）", r4["ok"] and len(tw_c) >= 1)
    # L3 仍擋：籃外的件 → 所有候選被 L3 拒，not_this_round 只有 L1–L3／T45
    o, P5 = place("bracket_end", R0, (0.12, 0.05)); r5 = plan_part("bracket_end", P5, cam, floor - 0.003, (), inner, rim)
    chk(f"L3 仍可擋：籃牆外的件不可行（ok {r5['ok']}），這輪不夾的原因 {r5.get('not_this_round')}", (not r5["ok"]) and set(r5.get("not_this_round", [])) <= set(BLOCKING) and "L3" in r5.get("not_this_round", []))
    # L2 仍擋：把籃底抬到管心上方 20 mm（假的籃底）→ 夾在管心的 A／W 候選指尖一定低於籃底，全部被 L2 拒；退路 D 的高度跟著籃底走，所以落到 D
    e6 = PFC["estimate"]("bracket_end", P, cam, floor_z=floor - 0.003); fake_floor = float(e6["tube_center"][2]) + 0.02
    r6 = plan_part("bracket_end", P, cam, fake_floor, (), None, None, est=e6)
    chk(f"L2 仍可擋：A／W 被 L2 拒 {r6['why_counts'].get('L2', 0)} 次、選到 {r6.get('mode')}（應落到退路 D）", r6["why_counts"].get("L2", 0) > 0 and r6.get("mode") == "D")
    # 處置 13（批次）：前 6 件都放在籃外（L3 不可行），第 7 件在籃內 → 一輪估到第 7 件並選它
    tr = [dict(id=i, cls="bracket_end", pts=P5 + [0, 0.02 * i, 0], top_z=0.8 - 0.001 * i) for i in range(6)] + [dict(id=99, cls="bracket_end", pts=P, top_z=0.5)]
    pr = plan_round(tr, cam, floor - 0.003, inner, rim, k_max=5, time_budget_s=30.0)
    chk(f"處置 13 反向：前 6 件不可行時繼續估，選到第 7 件（{pr['choice']}），估了 {len(pr['tried'])} 件", pr["choice"] == 99 and len(pr["tried"]) == 7)
    # 處置 11（延後不跳過）：唯一的件被延後 → 仍被選；有別件時別件先
    pr2 = plan_round([dict(id=1, cls="bracket_end", pts=P, top_z=0.7, defer=True)], cam, floor - 0.003, inner, rim)
    o2, P2 = place("bracket_end", R0, (0.55, 0.15))
    pr3 = plan_round([dict(id=1, cls="bracket_end", pts=P, top_z=0.9, defer=True), dict(id=2, cls="bracket_end", pts=P2, top_z=0.5)], cam, floor - 0.003, inner, rim)
    chk(f"處置 11 反向：延後的唯一件仍被選（{pr2['choice']}）；有別件時先夾別件（{pr3['choice']}）", pr2["choice"] == 1 and pr3["choice"] == 2)
    # 預算用完：回傳沒估到的件；下一輪 first 先估它們
    pr4 = plan_round(tr, cam, floor - 0.003, inner, rim, time_budget_s=0.0)
    pr5 = plan_round(tr, cam, floor - 0.003, inner, rim, time_budget_s=30.0, first=pr4["not_evaluated"])
    chk(f"處置 13：預算用完回傳沒估到的 {len(pr4['not_evaluated'])} 件；下一輪先估它們（第一件 {pr5['tried'][0]['id']} ∈ 沒估到）",
        len(pr4["not_evaluated"]) > 0 and pr5["tried"][0]["id"] in pr4["not_evaluated"])
    # ---- 更正 2：手斜規則（帶號表）
    import copy as _cp, hashlib as _hl
    chk(f"帶號表從原檔載入、sha256 相符（{_TT_PATH}；錯誤 {TT_ERR}）", TT is not None and TT_ERR is None)
    chk("反向：表的內容改 1 個位元組，sha256 就對不上（載入會拒絕）", _hl.sha256(open(_TT_PATH, "rb").read()[:-1] + b" ").hexdigest() != TT_SHA256)
    g0 = np.array([0.30, -0.12, 0.6047 + 0.02]); c0 = np.array([1.0, 0.0, 0.0])      # yaw 0：tsg>0 → 手頂朝基座 (0, −0.7)（正方向）
    kp, rp_ = tilt_rule(g0, c0, 45.0, 0.6047); kn, rn_ = tilt_rule(g0, c0, -45.0, 0.6047)
    chk(f"R6 手斜方向：+45° → {rp_['direction']} 不擋（{kp}）；−45° → {rn_['direction']} 不擋（{kn}）",
        kp is None and rp_["direction"] == "forward" and kn is None and rn_["direction"] == "reverse")
    # ---- M1b（DECISIONS #24(b)）：pos_pref 不再用舊粗表降級直下（原 GRP-06b-2 已知答案：遠側格 (0.6826, 0.2478) 高 20 mm yaw 0 直下 → key 1；改後一律 0、不記錄）
    gf = [0.6826, 0.2478, 0.6047 + 0.020]
    p0, r0 = pos_pref(gf, 0.0, 0.0, 0.6047); p30, r30 = pos_pref(gf, 0.0, 30.0, 0.6047); pc, rc = pos_pref([0.49, 0.06, 0.6247], 0.0, 0.0, 0.6047)
    chk(f"M1b pos_pref 不降級直下：遠側格直下 key {p0}（{r0}）；+30° key {p30}（{r30}）；中央直下 key {pc}（{rc}）——全 0、不記錄",
        p0 == 0 and r0 is None and p30 == 0 and r30 is None and pc == 0 and rc is None)
    rk = [dict(rank=0, kw={}, own_hits=0, nb_hits=0, yaw_from_view_a=0.0, tilt_deg=0.0, pos_pref=1, direction="forward", tag="down"),
          dict(rank=0, kw={}, own_hits=0, nb_hits=0, yaw_from_view_a=40.0, tilt_deg=30.0, pos_pref=0, direction="forward", tag="fwd30"),
          dict(rank=1, kw={}, own_hits=0, nb_hits=0, yaw_from_view_a=0.0, tilt_deg=0.0, direction="forward", tag="D")]
    chk(f"排序鍵仍有 pos_pref 欄：同夾法裡 pos_pref 0 先於 1（選 {_rank_best(rk)['tag']}）；不跨夾法（只剩 down 和 D 時選 {_rank_best([rk[0], rk[2]])['tag']}）"
        f"（欄位保留給舊紀錄；M1b 後 pos_pref() 不再產生 1）", _rank_best(rk)["tag"] == "fwd30" and _rank_best([rk[0], rk[2]])["tag"] == "down")
    rk_dir = [dict(rank=0, kw={}, own_hits=0, nb_hits=0, yaw_from_view_a=0.0, tilt_deg=-20.0, direction="reverse", tag="rev"),
              dict(rank=0, kw={}, own_hits=0, nb_hits=0, yaw_from_view_a=0.0, tilt_deg=20.0, direction="forward", tag="fwd")]
    chk(f"M1b：碰撞全同時 forward 仍先於 reverse（選 {_rank_best(rk_dir)['tag']}）", _rank_best(rk_dir)["tag"] == "fwd")
    rk_col = [dict(rank=0, kw={}, own_hits=0, nb_hits=0, palm_own_hits=253, yaw_from_view_a=0.0, tilt_deg=0.0, direction="forward", tag="fwd_palm253"),
              dict(rank=0, kw={}, own_hits=0, nb_hits=0, palm_own_hits=0, yaw_from_view_a=0.0, tilt_deg=-28.0, direction="reverse", tag="rev_clean")]
    chk(f"M1b 無碰撞優先於正面：手掌壓自身 253 的 forward 輸給乾淨的 reverse（選 {_rank_best(rk_col)['tag']}）", _rank_best(rk_col)["tag"] == "rev_clean")
    k55, r55 = tilt_rule(g0, c0, 55.0, 0.6047)
    chk(f"R6 正方向 +55° 不被擋（{k55}，{r55['direction']}）", k55 is None and r55["direction"] == "forward")
    k65, _ = tilt_rule(g0, c0, 65.0, 0.6047)
    chk(f"R6 刪 T60：+65° 不再回 T60（{k65}）", k65 is None)
    print("SELFTEST", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(0 if selftest() else 1)
