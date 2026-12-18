"""lab/grasp_catalog.py -- task-04（執行官 afa75dea，2026-11-14）：零件姿態 × 夾法 → 手的目標姿態。純函式，不讀 Kit、不讀真值檔；
輸入的零件姿態由呼叫端給（Stage 1–3 用擺放真值當「測試夾具」，不是線上決策）。測試中，sort() 不呼叫本檔。
夾法代號（Reviewer 圖 13／14，Lin 的 ppt）：
  "A"  夾管壁：閉合軸 c 水平且 ⟂ 管軸 d；手在 ⟂c 的平面裡繞 c 傾斜（L1），tilt 從「正對管軸的徑向」算起的扇形偏移。
  "C"  一指伸進管、一指在盤外（flange 倒放／躺姿）：閉合軸 c 水平且在盤面內；內指沿管軸進孔，外指在盤緣外；夾住盤的一條徑向帶
       （孔壁 r=23.5 → 盤緣 r=57，寬 33.5 mm）。TCP 在帶的中點 ＝ 孔軸＋c·40.25 mm；指尖伸進盤面 depth（預設 15 mm）。
  "A"  也適用 bracket_mid（管軸 prim +y）與 bracket_end（管軸 prim +z）。
  "B"  mid 夾管口兩端：閉合軸 = 管軸（水平才行），兩指墊壓在管的兩個端口（開口 80），手繞管軸轉扇形 fan。
  "Cm" mid 管軸垂直、管口朝上：一指直下伸進管（depth）、一指在管外，夾管壁；close_dir="perp_plate"（外指背離板）或 "along_plate"。
  "W"  end 夾板寬（整件）：閉合軸沿板寬（prim x），TCP 在管心，從上方；板在上時用（監察官 11/14 22:23 要試的第二順位，採用與否由 Lin 定）。
  plan(..., clamp45=True)：A 的扇形偏移自動把手斜壓到 ±45°（回傳多一欄 fan_clamped）。
  select_modes(cls, tilt_deg) → 依 1_task.md 更正 4 的規則給依序嘗試的夾法；plan() 回傳 tilt_ok（|手傾角| ≤ 45°）。
  "E"  夾盤緣弦（備案）：兩指都在盤緣，閉合軸 c 水平且在盤面內，弦離盤心 |s| = 54 mm（指墊內緣處弦長 80.2 mm ≤ 開口 85）；rim="upper"（高的那側）/"lower"。
手的座標（kin.py／pose_math）：hand +z ＝ 接近軸 a（指向零件）、hand +y ＝ 閉合軸 c；四元數照 live_pick.tilt_quat：quat_down_with_yaw(yaw) 再繞世界
c 軸轉 tilt_signed（a = down·cos t + (c×down)·sin t）。TCP ≈ 閉合後的指尖往上 13 mm（planner.FINGER_DESCENT_M；指墊從指尖往上 60 mm）。
單位：公尺。尺寸：Reviewer §2.1（真實網格）：flange 盤 Ø114×5.6、孔 Ø47、管外徑 60、總高 55；prim 座標：盤在 z 0–5.6、管軸 +z、原點在盤外面的中心。
    python3 lab/grasp_catalog.py --selftest
"""
import math, os, sys

PART = dict(flange_round=dict(plate_r=0.057, plate_t=0.0056, bore_r=0.0235, tube_r=0.030, tube_in_r=0.025, height=0.055,
                              tube_axis=(0.0, 0.0, 1.0), tube_c=(0.0, 0.0, 0.0303), tube_half=0.0247, bbox=((-0.057, -0.057, 0.0), (0.057, 0.057, 0.055))),
            # bracket_mid（網格 prim 座標：板 170×60×6 在 z 0–6、管軸 +y、管心 z 30、管長 60）
            bracket_mid=dict(tube_r=0.0307, tube_in_r=0.025, tube_len=0.060, tube_axis=(0.0, 1.0, 0.0), tube_c=(0.0, 0.0, 0.030), tube_half=0.030, c_pref_axis=(1.0, 0.0, 0.0),
                             bbox=((-0.085, -0.030, 0.0), (0.085, 0.030, 0.060))),
            # bracket_end（網格：板 60×105×6.5 在 z 0–6.5；管軸 +z、管心 (0, −22.5)、外徑 60 內徑 50、z 6.5–40；板往 +y 多伸出 45 mm）
            bracket_end=dict(tube_r=0.030, tube_len=0.0335, tube_axis=(0.0, 0.0, 1.0), tube_c=(0.0, -0.0225, 0.023), tube_half=0.01675, bbox=((-0.030, -0.0525, 0.0), (0.030, 0.0525, 0.040))))
HAND = dict(ft=0.031, fw=0.027, fl=0.060, open_max=0.085, open_margin=0.020, tip_below_tcp=0.013, pre_m=0.10, lift_m=0.03)
_PM_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "features", "motion", "pose_math.py")


def _pm():
    g = {"__name__": "gc_pose_math", "__file__": _PM_PATH}
    exec(compile(open(_PM_PATH, encoding="utf-8").read(), _PM_PATH, "exec"), g); return g


PM = _pm()


# ---------------------------------------------------------------- 向量小工具（不用 numpy，Kit 內外都能跑）
def _n(v):
    l = math.sqrt(sum(x * x for x in v)); return [x / l for x in v] if l > 1e-12 else [0.0, 0.0, 0.0]


def _x(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _d(a, b):
    return sum(x * y for x, y in zip(a, b))


def _add(*vs):
    return [sum(v[i] for v in vs) for i in range(3)]


def _s(v, k):
    return [x * k for x in v]


def quat_mat(q):
    """wxyz -> 3x3（列）"""
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def _mv(R, v):
    return [_d(R[i], v) for i in range(3)]


def hand_quat(c, a):
    """閉合軸 c（水平單位向量）與接近軸 a（單位向量，a ⟂ c）→ 手的四元數 wxyz（照 live_pick.tilt_quat 的寫法）。"""
    yaw = math.degrees(math.atan2(c[1], c[0]))
    down = [0.0, 0.0, -1.0]; side = _x(c, down)                           # (-cy, cx, 0)
    t = math.degrees(math.atan2(_d(a, side), _d(a, down)))                 # a = down cos t + side sin t
    h = math.radians(t) / 2.0
    q = PM["quat_multiply"]((math.cos(h), c[0] * math.sin(h), c[1] * math.sin(h), 0.0), PM["quat_down_with_yaw"](yaw))
    return [float(v) for v in q], yaw, t


def tilt_about(c, t_deg):
    """從正下方繞 c 轉 t_deg 的接近軸（live_pick.tilt_motion_plan 的 a）。"""
    down = [0.0, 0.0, -1.0]; side = _x(c, down); t = math.radians(t_deg)
    return _n(_add(_s(down, math.cos(t)), _s(side, math.sin(t))))


def part_frame(cls, pose):
    """pose = [x, y, z, qw, qx, qy, qz]（原點＝prim 原點）→ dict(origin, R, d=管軸(+z), tilt_deg=管軸與 +z 的夾角)"""
    o = [float(v) for v in pose[:3]]; R = quat_mat([float(v) for v in pose[3:7]])
    ax = PART.get(cls, PART["flange_round"]).get("tube_axis", (0.0, 0.0, 1.0))
    d = _n(_mv(R, list(ax))); dz = _n(_mv(R, [0.0, 0.0, 1.0]))
    return dict(origin=o, R=R, d=d, tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, dz[2])))),     # tilt_deg = prim +z 與世界 +z 的夾角（和擺放真值 tilt_deg 同定義）
                tube_tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, d[2])))))


def flange_lowest_z(pose, n=72):
    """flange 的最低點 z（盤緣外圈、管端外圈取樣；純幾何，吊掛長度估計用）"""
    f = part_frame("flange_round", pose); P = PART["flange_round"]; zs = []
    for i in range(n):
        th = 2 * math.pi * i / n
        for r, z in ((P["plate_r"], 0.0), (P["plate_r"], P["plate_t"]), (P["tube_r"], P["height"])):
            zs.append(_add(f["origin"], _mv(f["R"], [r * math.cos(th), r * math.sin(th), z]))[2])
    return min(zs)


def lowest_z(cls, pose):
    """任一類的最低點 z（flange 用圓圈取樣；mid／end 用外框 8 角，粗估）"""
    if cls == "flange_round":
        return flange_lowest_z(pose)
    f = part_frame(cls, pose); lo, hi = PART[cls]["bbox"]
    return min(_add(f["origin"], _mv(f["R"], [x, y, z]))[2] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2]))


def _rot_axis(v, axis, ang):
    """v 繞單位軸 axis 轉 ang（Rodrigues）"""
    c_, s_ = math.cos(ang), math.sin(ang); k = _n(axis)
    return _add(_s(v, c_), _s(_x(k, v), s_), _s(k, _d(k, v) * (1 - c_)))


def pendulum_hang(cls, pose, tcp, c, n=36):
    """最壞吊掛（估計）：零件被夾住後繞閉合軸 c（過 TCP）在指間轉任意角度，取最低點離 TCP 最遠的情況（公尺）。
    B5 mid 90° 實測 57 mm、剛體估 30 mm：零件在第一次舉起時繞閉合軸擺下來；這個估計涵蓋那種情況。"""
    f = part_frame(cls, pose); pts = []
    if cls == "flange_round":
        P = PART[cls]
        for i in range(24):
            th = 2 * math.pi * i / 24
            for r, z in ((P["plate_r"], 0.0), (P["plate_r"], P["plate_t"]), (P["tube_r"], P["height"])):
                pts.append(_add(f["origin"], _mv(f["R"], [r * math.cos(th), r * math.sin(th), z])))
    else:
        lo, hi = PART[cls]["bbox"]; pts = [_add(f["origin"], _mv(f["R"], [x, y, z])) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    worst = 0.0
    for i in range(n):
        ang = 2 * math.pi * i / n
        zmin = min(_add(tcp, _rot_axis(_add(p, _s(tcp, -1)), c, ang))[2] for p in pts)
        worst = max(worst, tcp[2] - zmin)
    return worst


# ---------------------------------------------------------------- 選夾法規則（1_task.md 更正 4，Lin 11/14；傾角帶邊界依實測調整）
RULES = dict(flange_round=((0.0, 60.0, ["A"]), (60.0, 150.0, ["A"]), (150.0, 180.01, ["C", "E"])),      # 11/14 22:23 裁決：躺姿的 C 從第二順位拿掉
             bracket_mid=((0.0, 180.01, ["A", "B"]),), bracket_end=((0.0, 180.01, ["A", "W"]),))        # end 的 W（夾板寬）試用中，採用與否由 Lin 定
TILT_MAX_DEG = 45.0                                                          # 手偏離垂直不超過 45°（Lin 的扇形）


def select_modes(cls, tilt_deg):
    """零件傾角（prim +z 與世界 +z 的夾角，0 = 正立、180 = 倒放）→ 依序嘗試的夾法代號清單。邊界值歸上一帶（60 → 0–60 帶、150 → 60–150 帶）。
    sort() 不呼叫本函式；只給 task-04 的測試驅動用。"""
    t = float(tilt_deg)
    for lo, hi, modes in RULES.get(cls, ()):
        if lo <= t <= hi:
            return list(modes)
    return []


def _horizontal_in_plane(d, prefer_yaw=None):
    """盤面（⟂ d）裡的水平方向；d 接近垂直時盤面本身水平，任何 yaw 都行（用 prefer_yaw，預設 0）。"""
    if abs(d[2]) > 0.985:
        y = math.radians(prefer_yaw or 0.0); return [math.cos(y), math.sin(y), 0.0], True
    return _n(_x(d, [0.0, 0.0, 1.0])), False


def plan(cls, pose, mode, tilt_offset=0.0, dc=0.0, dw=0.0, side=1, yaw=None, rim="upper", depth=0.015, fan=0.0, flip=False, clamp45=False, close_dir="perp_plate"):
    """→ dict(ok, mode, tcp, c, a, quat, yaw_deg, tilt_deg(signed, 繞 c 從正下方), open_m, width_m, pre, lift, hang_est_m, note)
    tilt_offset：繞 c 的額外傾角偏移（P1 的 ±3／±6°）；dc：沿閉合軸 c 的位置偏移；dw：沿 w = a×c 的位置偏移（P1 的橫向 ±1…5 mm）；
    side：C 的外指在 +c（1）或 −c（−1）側；yaw：盤面水平時的閉合軸方向；rim：E 的上緣／下緣；fan：A 的扇形偏移（從徑向算）；
    flip：閉合軸反向（只對 A／E 這種兩側對稱的夾法有意義；C 的外指會換邊）。"""
    if cls not in PART:
        return dict(ok=False, note=f"{cls}: 未定義")
    if mode in ("C", "E") and cls != "flange_round":
        return dict(ok=False, note=f"{cls}: 夾法 {mode} 只有 flange")
    if mode == "A" and clamp45:                                             # 扇形偏移把手斜壓到 ±45° 以內（監察官 11/14 22:23 (c)）
        pl0 = plan(cls, pose, "A", tilt_offset=tilt_offset, dc=dc, dw=dw, yaw=yaw, fan=fan, flip=False)      # 扇形角定義在未翻轉的 c 上：先用 flip=False 算符號（11/15 s2b2 修：flip 後 tilt_deg 變號，扇形推錯邊 → 61°）
        if pl0.get("ok") and abs(pl0["tilt_deg"]) > TILT_MAX_DEG:
            fan = fan + (TILT_MAX_DEG if pl0["tilt_deg"] > 0 else -TILT_MAX_DEG) - pl0["tilt_deg"]
            pl1 = plan(cls, pose, "A", tilt_offset=tilt_offset, dc=dc, dw=dw, yaw=yaw, fan=fan, flip=flip); pl1["fan_clamped"] = round(fan, 2); return pl1
    P = PART[cls]; f = part_frame(cls, pose); o, d = f["origin"], f["d"]
    if mode == "C":
        c, flat = _horizontal_in_plane(d, yaw); c = _s(c, float(side))
        # 接近軸：扇形裡最接近管軸 d 的方向（在 ⟂c 平面內繞 c 轉）
        down = [0.0, 0.0, -1.0]; side_v = _x(c, down)
        t_d = math.degrees(math.atan2(_d(d, side_v), _d(d, down)))        # 管軸在這個平面裡的角度（從正下方起算）
        t = t_d + float(tilt_offset)
        a = tilt_about(c, t)
        strip = 0.5 * (P["bore_r"] + P["plate_r"])                        # 帶的中點離孔軸 40.25 mm
        width = P["plate_r"] - P["bore_r"]                                  # 33.5 mm
        tcp = _add(o, _s(c, strip), _s(a, depth - HAND["tip_below_tcp"]))
        note = f"內指進孔、外指在 {'+' if side > 0 else '-'}c 側盤緣外；管軸在 ⟂c 面裡 {t_d:.1f}°，手 {t:.1f}°"
    elif mode == "E":
        c, flat = _horizontal_in_plane(d, yaw)
        up_in_plane = _n(_add([0.0, 0.0, 1.0], _s(d, -d[2])))              # 盤面裡最陡的上坡方向（盤水平時為 0 向量）
        s_abs = 0.054                                                       # 弦離盤心 54 mm：指墊 27 mm 寬，墊的內緣（離盤心 40.5）處弦長 80.2 mm ≤ 85；
                                                                            # 再靠近盤心指身就會壓到盤（網格檢查 catalog_check.py）
        if flat:
            u = _n(_x(c, [0.0, 0.0, 1.0]))                                  # 盤水平：弦的偏移方向任取 ⟂c 的水平方向；rim 只決定 ±
            s = s_abs if rim == "upper" else -s_abs
        else:
            u = up_in_plane; s = s_abs if rim == "upper" else -s_abs
        pc = _add(o, _mv(f["R"], [0.0, 0.0, P["plate_t"] / 2]))             # 盤厚中點的盤心
        half = math.sqrt(P["plate_r"] ** 2 - (s_abs - HAND["fw"] / 2) ** 2); width = 2 * half   # 先接觸的是指墊內緣那條弦
        t = float(tilt_offset); a = tilt_about(c, t)
        # 指墊中心（TCP 往上 13 mm 的指尖平面）要落在盤厚；指尖伸過盤厚中面 depth_e
        depth_e = 0.012
        tcp = _add(pc, _s(u, s), _s(a, depth_e - HAND["tip_below_tcp"]))
        note = f"弦離盤心 {1000 * s:+.0f} mm（{rim}），弦長 {1000 * width:.1f} mm"
    elif mode == "A":
        down = [0.0, 0.0, -1.0]
        if abs(d[2]) > 0.985:                                                # 管軸垂直：閉合軸方向任選；有板的件（mid）沿板的長軸（prim x）才不會夾到板
            if yaw is None and P.get("c_pref_axis") is not None:
                px = _mv(f["R"], list(P["c_pref_axis"])); c = _n([px[0], px[1], 0.0])
            else:
                c = [math.cos(math.radians(yaw or 0.0)), math.sin(math.radians(yaw or 0.0)), 0.0]
            rad = down                                                      # 徑向退化：從正上方
        else:
            c = _n(_x(d, [0.0, 0.0, 1.0]))
            rad = _n(_add(down, _s(d, -_d(down, d))))                        # 徑向：在 ⟂c 平面裡 ⟂ d 且朝下
        side_v = _x(c, down)
        t_r = math.degrees(math.atan2(_d(rad, side_v), _d(rad, down))); t = t_r + float(fan) + float(tilt_offset)
        a = tilt_about(c, t)
        g = _add(o, _mv(f["R"], list(P["tube_c"]))); width = 2 * P["tube_r"]   # 管段中點（prim 座標 tube_c）
        tcp = _add(g, _s(a, 0.0))                                           # TCP 在管軸上（指墊 60 mm 包住 Ø60 管）
        note = f"夾管壁，徑向 {t_r:.1f}° + 扇形 {fan:+.0f}°"
    elif mode == "B":                                                       # mid 夾管口兩端（Lin 目錄 B）：閉合軸 = 管軸（水平才行，L1），兩指跨過板寬在管的兩個端口
        if cls != "bracket_mid":
            return dict(ok=False, note=f"{cls}: 夾法 B 只有 bracket_mid")
        if abs(d[2]) > 0.05:
            return dict(ok=False, note=f"B：管軸不水平（d_z {d[2]:.2f}），閉合軸無法水平（L1）")
        c = _n([d[0], d[1], 0.0]); down = [0.0, 0.0, -1.0]
        if flip:
            c = _s(c, -1.0)
        t = float(fan) + float(tilt_offset); a = tilt_about(c, t)              # 扇形繞管軸
        g = _add(o, _mv(f["R"], list(P["tube_c"]))); width = P["tube_len"]       # 管長 60：兩指墊壓在管口兩端
        tcp = _add(g, _s(a, 0.0))
        note = f"夾管口兩端：閉合軸沿管軸、開口 {1000 * (width + HAND['open_margin']):.0f} mm；手繞管軸 {t:.0f}°"
    elif mode == "Cm":                                                      # mid 管軸垂直、管口朝上：一指直下伸進管、一指在管外，夾管壁（更正 5 (g)）
        if cls != "bracket_mid":
            return dict(ok=False, note=f"{cls}: 夾法 Cm 只有 bracket_mid")
        if abs(d[2]) < 0.985:
            return dict(ok=False, note=f"Cm：管軸不垂直（d_z {d[2]:.2f}）")
        up = d if d[2] > 0 else _s(d, -1.0)                                     # 管口朝上那端
        n_plate = _mv(f["R"], [0.0, 0.0, 1.0]); n_h = _n([n_plate[0], n_plate[1], 0.0])  # 板的法向（prim z；板在管的 −z 側）
        px = _mv(f["R"], [1.0, 0.0, 0.0]); x_h = _n([px[0], px[1], 0.0])          # 沿板（prim x）
        c = n_h if close_dir == "perp_plate" else x_h                             # 外指在 +c 側：垂直板時 +n = 背離板那側
        if flip:
            c = _s(c, -1.0)
        a = [0.0, 0.0, -1.0]; t = 0.0
        top = _add(o, _mv(f["R"], list(P["tube_c"])), _s(up, P["tube_half"]))    # 管口中心
        ri = P.get("tube_in_r", 0.0257); strip = 0.5 * (ri + P["tube_r"]); width = P["tube_r"] - ri
        tcp = _add(top, _s(c, strip), _s(a, depth - HAND["tip_below_tcp"]))
        note = f"一指直下伸進管 {1000 * depth:.0f} mm、外指在 {'背離板' if close_dir == 'perp_plate' else '沿板'}側；夾管壁 {1000 * width:.1f} mm"
    elif mode == "W":                                                       # end 夾板寬（監察官 11/14 22:23 要試的第二順位）：閉合軸 = 板寬方向（prim x）、TCP 在管心、從上方
        if cls != "bracket_end":
            return dict(ok=False, note=f"{cls}: 夾法 W 只有 bracket_end")
        px = _mv(f["R"], [1.0, 0.0, 0.0]); c = _n([px[0], px[1], 0.0]); down = [0.0, 0.0, -1.0]
        if flip:
            c = _s(c, -1.0)
        t = float(tilt_offset); a = tilt_about(c, t)
        g = _add(o, _mv(f["R"], list(P["tube_c"]))); width = 2 * P["tube_r"]  # 板寬 60 = 管外徑 60，整件一起夾
        tcp = _add(g, _s(a, 0.0))
        note = f"夾板寬（整件）：閉合軸沿板寬、TCP 在管心；手繞閉合軸 {t:.0f}°"
    else:
        return dict(ok=False, note=f"mode {mode!r} 未定義")
    if flip:                                                                # 閉合軸反向（180° 等價；管夾兩側對稱）：讓手腕 yaw 落在 ±90° 內，避免 j6 走到極限
        c = _s(c, -1.0)
    w = _n(_x(a, c))
    tcp = _add(tcp, _s(c, float(dc)), _s(w, float(dw)))
    q, yaw_deg, t_signed = hand_quat(c, a)
    open_m = min(HAND["open_max"], width + HAND["open_margin"])
    pre = _add(tcp, _s(a, -HAND["pre_m"])); lift = _add(tcp, [0.0, 0.0, HAND["lift_m"]])
    hang = tcp[2] - lowest_z(cls, pose)                                     # 夾住不滑時，搬運中零件最低點在 TCP 下方多少（剛體估計）
    hang_pend = pendulum_hang(cls, pose, tcp, c)                            # 零件繞閉合軸在指間擺到最低（B5 mid 量到 57 對剛體估 30）
    return dict(ok=True, cls=cls, mode=mode, tcp=[round(v, 5) for v in tcp], c=[round(v, 5) for v in c], a=[round(v, 5) for v in a],
                quat=[round(v, 6) for v in q], yaw_deg=round(yaw_deg, 2), tilt_deg=round(t_signed, 2), tilt_ok=abs(t_signed) <= TILT_MAX_DEG + 1e-9,
                open_m=round(open_m, 4), width_m=round(width, 4),
                pre=[round(v, 5) for v in pre], lift=[round(v, 5) for v in lift], hang_est_m=round(hang, 4), hang_pendulum_m=round(hang_pend, 4), part_tilt_deg=round(f["tilt_deg"], 2),
                dc=dc, dw=dw, tilt_offset=tilt_offset, side=side, rim=rim, note=note)


def finger_boxes(pl):
    """兩指的方塊（世界座標；中心、三軸、半長），給反向檢查／畫圖用。指墊從指尖（TCP 沿 a 往前 13 mm）往回 60 mm；厚 31（沿 c）、寬 27（沿 w）。"""
    tcp, c, a = pl["tcp"], pl["c"], pl["a"]; w = _n(_x(a, c)); half = pl["open_m"] / 2 + HAND["ft"] / 2
    tip = _add(tcp, _s(a, HAND["tip_below_tcp"])); mid = _add(tip, _s(a, -HAND["fl"] / 2))
    return [dict(center=_add(mid, _s(c, sg * half)), axes=[c, w, a], half=[HAND["ft"] / 2, HAND["fw"] / 2, HAND["fl"] / 2]) for sg in (1, -1)]


def _quat_from_axis(axis, deg):
    h = math.radians(deg) / 2; ax = _n(axis); return [math.cos(h), ax[0] * math.sin(h), ax[1] * math.sin(h), ax[2] * math.sin(h)]


FLOOR_TEST = 0.6047


def selftest():
    ok = True
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); print(("selftest ok : " if cond else "selftest FAIL: ") + name)
    # 1. hand_quat：R(q)·ez == a、R(q)·ey == c（和 tilt_quat 同一套約定）
    for yaw, t in ((0, 0), (30, 25), (120, -50), (75, 62)):
        c = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0]; a = tilt_about(c, t)
        q, y2, t2 = hand_quat(c, a); R = quat_mat(q)
        ez = [R[i][2] for i in range(3)]; ey = [R[i][1] for i in range(3)]
        chk(f"hand_quat yaw {yaw} tilt {t}: hand z == a, hand y == c, 角度回推 {t2:.1f}", max(abs(ez[i] - a[i]) for i in range(3)) < 1e-4 and max(abs(ey[i] - c[i]) for i in range(3)) < 1e-4 and abs(t2 - t) < 1e-3)
    # 2. 倒放 flange（繞 x 轉 180°，盤在上）：C 的 a 朝下、tilt 0；TCP 高度 = 盤外面 + depth − 13 mm；寬 33.5
    q180 = _quat_from_axis([1, 0, 0], 180.0); pose = [0.30, -0.12, 0.6047 + 0.055] + q180
    f = part_frame("flange_round", pose); chk(f"倒放：管軸朝下 tilt {f['tilt_deg']:.1f}", abs(f["tilt_deg"] - 180) < 1e-6)
    pl = plan("flange_round", pose, "C")
    chk(f"倒放 C：a=(0,0,-1) tilt {pl['tilt_deg']}, tcp z {pl['tcp'][2]:.4f} == 盤外面 0.6597 + (15 − 13) mm 沿 a（朝下）= 0.6577, width {pl['width_m']}",
        abs(pl["a"][2] + 1) < 1e-4 and abs(pl["tilt_deg"]) < 1e-3 and abs(pl["tcp"][2] - 0.6577) < 1e-4 and abs(pl["width_m"] - 0.0335) < 1e-6)
    chk(f"倒放 C：TCP 離孔軸 40.25 mm（{1000 * math.hypot(pl['tcp'][0] - 0.30, pl['tcp'][1] + 0.12):.2f}）", abs(math.hypot(pl["tcp"][0] - 0.30, pl["tcp"][1] + 0.12) - 0.04025) < 1e-6)
    chk(f"倒放：吊掛估計 {1000 * pl['hang_est_m']:.1f} mm（TCP 0.6577 到管端 0.6047 = 53 mm）", abs(pl["hang_est_m"] - 0.053) < 1e-4)
    pl2 = plan("flange_round", pose, "C", dc=0.003, dw=-0.002, tilt_offset=6)
    chk(f"偏移：dc 3 mm 沿 c、dw −2 mm 沿 w、tilt 6°（{pl2['tilt_deg']}）", abs(pl2["tilt_deg"] - 6) < 1e-6 and abs(_d(_add(pl2["tcp"], _s(pl["tcp"], -1)), pl["c"]) - 0.003) < 1e-5)
    plE = plan("flange_round", pose, "E", rim="upper"); plEl = plan("flange_round", pose, "E", rim="lower")
    chk(f"倒放 E：弦長 {1000 * plE['width_m']:.1f} ≤ 85，open {1000 * plE['open_m']:.1f} ≤ 85；上下緣在盤心兩側（相距 108 mm）", plE["width_m"] <= 0.085 and plE["open_m"] <= 0.085
        and abs(math.dist(plE["tcp"][:2], plEl["tcp"][:2]) - 0.108) < 1e-4)
    # 3. 躺姿 118°（繞 x 轉 118°）：C 的接近軸應接近管軸（偏移 0 時 a == d）
    q118 = _quat_from_axis([1, 0, 0], 118.0); pose2 = [0.30, -0.12, 0.65] + q118
    f2 = part_frame("flange_round", pose2); plC = plan("flange_round", pose2, "C")
    chk(f"躺姿 118：part tilt {f2['tilt_deg']:.1f}；C 的 a·d = {_d(plC['a'], f2['d']):.4f}（應 1）；手傾角 {plC['tilt_deg']}（應 ±62）", abs(_d(plC["a"], f2["d"]) - 1) < 1e-4 and abs(abs(plC["tilt_deg"]) - 62) < 1e-2)
    chk("躺姿 118：閉合軸水平（L1）", abs(plC["c"][2]) < 1e-9 and abs(plan("flange_round", pose2, "A")["c"][2]) < 1e-9 and abs(plE["c"][2]) < 1e-9)
    plA = plan("flange_round", pose2, "A"); chk(f"躺姿 118 A：a ⟂ d（{_d(plA['a'], f2['d']):.4f}），寬 60", abs(_d(plA["a"], f2["d"])) < 1e-4 and abs(plA["width_m"] - 0.060) < 1e-6)
    plEu = plan("flange_round", pose2, "E", rim="upper"); plEd = plan("flange_round", pose2, "E", rim="lower")
    chk(f"躺姿 118 E：上緣 TCP z {plEu['tcp'][2]:.4f} > 下緣 {plEd['tcp'][2]:.4f}", plEu["tcp"][2] > plEd["tcp"][2])
    # 4. 反向：未知夾法／類別要回 ok False；C/E 只有 flange
    chk("未知夾法 → ok False；mid 的 C → ok False", not plan("flange_round", pose, "Z")["ok"] and not plan("bracket_mid", pose, "C")["ok"])
    # 5. 選夾法規則：每個邊界兩側各一例
    for cls_, t_, exp in (("flange_round", 0, ["A"]), ("flange_round", 59.9, ["A"]), ("flange_round", 60.0, ["A"]), ("flange_round", 60.1, ["A"]),
                          ("flange_round", 118, ["A"]), ("flange_round", 149.9, ["A"]), ("flange_round", 150.0, ["A"]), ("flange_round", 150.1, ["C", "E"]),
                          ("flange_round", 180, ["C", "E"]), ("bracket_mid", 90, ["A", "B"]), ("bracket_end", 135, ["A", "W"]), ("bracket_end", 0, ["A", "W"]), ("unknown", 10, [])):
        chk(f"select_modes({cls_}, {t_}) == {exp}", select_modes(cls_, t_) == exp)
    # 6. 手斜上限旗標：躺姿 C 沿管軸 62° → tilt_ok False；A → True
    chk(f"躺姿 C 62° tilt_ok False、A {plA['tilt_deg']}° tilt_ok True", (not plC["tilt_ok"]) and plA["tilt_ok"])
    # 7. mid／end 的 A：正立 end（管軸 +z）→ a 朝下、TCP 在管心 z 23 mm；側躺 mid（管軸水平）→ c 水平且 ⟂ 管軸、a ⟂ 管軸
    pe = [0.30, -0.12, FLOOR_TEST] + [1.0, 0.0, 0.0, 0.0]; plAe = plan("bracket_end", pe, "A")
    chk(f"end 正立 A：a=(0,0,-1)、TCP z = 籃底+23 mm（{1000 * (plAe['tcp'][2] - FLOOR_TEST):.1f}）、TCP y = 管心 −22.5 mm、寬 60",
        abs(plAe["a"][2] + 1) < 1e-4 and abs(plAe["tcp"][2] - FLOOR_TEST - 0.023) < 1e-6 and abs(plAe["tcp"][1] + 0.12 + 0.0225) < 1e-6 and abs(plAe["width_m"] - 0.060) < 1e-6)
    pm_ = [0.30, -0.12, 0.65] + _quat_from_axis([0, 1, 0], 90.0); fm = part_frame("bracket_mid", pm_); plAm = plan("bracket_mid", pm_, "A")
    chk(f"mid 繞 y 轉 90°：管軸仍水平 ({[round(v, 2) for v in fm['d']]})，A 的 c ⟂ d、c 水平、a ⟂ d，寬 61.4", abs(fm["d"][2]) < 1e-6 and abs(_d(plAm["c"], fm["d"])) < 1e-6
        and abs(plAm["c"][2]) < 1e-9 and abs(_d(plAm["a"], fm["d"])) < 1e-6 and abs(plAm["width_m"] - 0.0614) < 1e-6)
    chk("lowest_z：end 正立 = 籃底", abs(lowest_z("bracket_end", pe) - FLOOR_TEST) < 1e-9)
    # 8. B（mid 管口兩端）：板在上（繞 x 轉 180°）→ 管軸仍 ±y 水平、c 沿管軸、TCP 在管心（籃底+30）、開口 80；管軸垂直時 ok False
    pm180 = [0.30, -0.12, FLOOR_TEST + 0.060] + _quat_from_axis([1, 0, 0], 180.0); plB = plan("bracket_mid", pm180, "B"); fB = part_frame("bracket_mid", pm180)
    chk(f"mid 板在上 B：c∥管軸 ({abs(_d(plB['c'], fB['d'])):.3f})、TCP z 籃底+{1000 * (plB['tcp'][2] - FLOOR_TEST):.0f} mm、開口 {1000 * plB['open_m']:.0f}、a 朝下",
        plB["ok"] and abs(abs(_d(plB["c"], fB["d"])) - 1) < 1e-6 and abs(plB["tcp"][2] - FLOOR_TEST - 0.030) < 1e-6 and abs(plB["open_m"] - 0.080) < 1e-9 and abs(plB["a"][2] + 1) < 1e-6)
    pm_v = [0.30, -0.12, 0.65] + _quat_from_axis([1, 0, 0], 90.0)             # 繞 x 轉 90°：prim y（管軸）→ 世界 ±z
    chk(f"mid 管軸垂直（d_z {part_frame('bracket_mid', pm_v)['d'][2]:.2f}）B → ok False（L1）", not plan("bracket_mid", pm_v, "B")["ok"])
    # 9. W（end 夾板寬）：板在上（繞 x 轉 180°）→ c 水平沿 prim x、TCP 在管心（籃底+40−23=17 mm）、寬 60
    pe180 = [0.30, -0.12, FLOOR_TEST + 0.040] + _quat_from_axis([1, 0, 0], 180.0); plW = plan("bracket_end", pe180, "W"); fW = part_frame("bracket_end", pe180)
    chk(f"end 板在上 W：c 水平、TCP z 籃底+{1000 * (plW['tcp'][2] - FLOOR_TEST):.0f} mm、寬 60", plW["ok"] and abs(plW["c"][2]) < 1e-9 and abs(plW["tcp"][2] - FLOOR_TEST - 0.017) < 1e-6 and abs(plW["width_m"] - 0.060) < 1e-9)
    # 9b. Cm：mid 管軸垂直（繞 x 轉 +90° 讓 prim y → 世界 +z，管口朝上）：a 朝下、TCP 離管軸 28.2 mm、指尖伸進 25 mm → TCP z = 管口 − 12 mm；板那側不放外指
    pm_u = [0.30, -0.12, 0.65] + _quat_from_axis([1, 0, 0], 90.0); fu = part_frame("bracket_mid", pm_u); plCm = plan("bracket_mid", pm_u, "Cm", depth=0.025)
    axis_pt = _add(fu["origin"], _mv(fu["R"], [0.0, 0.0, 0.030])); top_z = _add(axis_pt, _s(fu["d"], 0.030))[2]
    r_ax = math.hypot(plCm["tcp"][0] - axis_pt[0], plCm["tcp"][1] - axis_pt[1])
    chk(f"mid Cm：管軸朝上 d_z {fu['d'][2]:.2f}、TCP z 管口−12 mm（{1000 * (plCm['tcp'][2] - top_z):.1f}）、離管軸 {1000 * r_ax:.1f} mm（應 27.85）、寬 5.7",
        plCm["ok"] and fu["d"][2] > 0.985 and abs(plCm["tcp"][2] - (top_z - 0.012)) < 1e-6 and abs(r_ax - 0.02785) < 1e-4 and abs(plCm["width_m"] - 0.0057) < 1e-6)
    nh = _mv(fu["R"], [0.0, 0.0, 1.0]); chk("mid Cm perp_plate：外指在背離板那側（c·板法向 > 0）", _d(plCm["c"], nh) > 0.99)
    chk("mid Cm 管軸水平 → ok False", not plan("bracket_mid", pm_, "Cm")["ok"])
    # 10. clamp45：躺姿 end 143° 的 A 手斜 >45 → 扇形偏移後剛好 45
    pe143 = [0.30, -0.12, 0.66] + _quat_from_axis([1, 0, 0], 143.0); plA0 = plan("bracket_end", pe143, "A"); plA1 = plan("bracket_end", pe143, "A", clamp45=True)
    chk(f"clamp45：A 手斜 {plA0['tilt_deg']} → {plA1['tilt_deg']}（fan {plA1.get('fan_clamped')}）", abs(plA0["tilt_deg"]) > 45 and abs(abs(plA1["tilt_deg"]) - 45) < 1e-6)
    plA2 = plan("bracket_end", pe143, "A", clamp45=True, flip=True)
    chk(f"clamp45＋flip：A 手斜 → {plA2['tilt_deg']}（fan {plA2.get('fan_clamped')}）；反向：flip 不壓到 45 必 FAIL", abs(abs(plA2["tilt_deg"]) - 45) < 1e-6 and abs(plan("bracket_end", pe143, "A", flip=True, fan=-8.13)["tilt_deg"]) > 45)
    print("SELFTEST", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(0 if selftest() else 1)
