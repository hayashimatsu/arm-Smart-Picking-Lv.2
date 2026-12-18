"""0b-B03 手臂位姿服務 arm_pose：由 6 軸關節角用 FK 算 TCP、手掌、相機的世界位姿與 TCP Jacobian（純 numpy、離線可測）。

GOAL §4.1 第 3 點：手掌位置與相機世界座標一律由即時關節角 FK 推算；僅允許啟動時從 USD 讀一次基座與手→TCP／手→相機的固定安裝偏移。
  * 啟動讀 USD 的程式碼只放在 load_static_from_stage()（Kit 內只呼叫一次）；其餘函式不碰 USD。
  * 本檔是全專案唯一允許讀「手臂前 6 軸關節角（與關節速度）」的地方：read_q()／read_qd_for_record()。

公開介面
  load_static(mats)         mats＝dict(base=基座 4x4, hand_to_tcp=手→TCP 4x4, hand_to_cam=手→相機光學中心 4x4, [link6_to_hand=link_6→手 4x4])，純資料
  load_static_from_stage(s) 在 Kit 內從 USD 讀一次（世界變換）→ load_static
  read_q()                  articulation 前 6 個自由度（rad）；Articulation 取自 builtins._arm310d_ik_follow_controller_registry["instance"]._art
  read_qd_for_record()      關節速度（rad/s）；只供紀錄峰值與監看平滑度，不得拿來做決策
  base_xy()                 基座世界 xy（靜態量）→ [x, y]
  tcp(q) / hand(q)          → (xyz list, wxyz list)
  camera(q)                 → dict(position_m, right, up, forward)（格式同 features/camera/live_perception.py 的 cam）
  jacobian(q)               → 6x6，前三列線速度、後三列世界座標角速度，對 TCP 點（慣例同 ik_controller.py 的 j_tcp）

預設值（沒呼叫 load_static 時）＝lab/arm_fk.py 現行寫死值：基座 BASE、link_6→TCP＝T6TCP；「手」＝link_6 座標系（link6_to_hand＝單位）。
相機偏移沒有寫死值，沒載入就呼叫 camera() 直接丟 RuntimeError（不靜默用錯的值）。
相機位姿＝手掌位姿 × 手→相機偏移（相機掛在手掌 base_link 底下，偏移在手掌座標系內，相機看向本地 -Z）。
"""
import builtins
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "features/motion/arm_pose.py")))
_REGISTRY_ATTR = "_arm310d_ik_follow_controller_registry"
ARTICULATION_PATH = "/World/ArmWithHandOnly"
HAND_LINK_PATH = "/World/ArmWithHandOnly/Robotiq_2F_85/Robotiq_2F_85/base_link"
TCP_PRIM_PATH = HAND_LINK_PATH + "/tcp"
CAMERA_PRIM_PATH = HAND_LINK_PATH + "/d455_camera/RSD455/Camera_OmniVision_OV9782_Left"
N_ARM = 6


def _load_fk_constants():
    p = os.path.join(_HERE, "..", "..", "lab", "arm_fk.py")
    ns = {"__name__": "arm_fk_for_arm_pose", "__file__": p}
    exec(compile(open(p, encoding="utf-8").read(), p, "exec"), ns)
    return ns["fk_constants"]()


_C = _load_fk_constants()
JT = _C["JT"]
_DEFAULT = dict(base=_C["BASE"], link6_to_hand=np.eye(4), hand_to_tcp=_C["T6TCP"], hand_to_cam=None)
_S = dict(_DEFAULT)
_stage_loaded = False


def _mat4(m, name):
    a = np.array(m, dtype=float)
    if a.shape != (4, 4) or not np.all(np.isfinite(a)):
        raise ValueError("%s 必須是有限數值的 4x4" % name)
    return a


def reset_static():
    """回到預設值（測試用）。"""
    global _stage_loaded
    _S.clear(); _S.update({k: (None if v is None else v.copy()) for k, v in _DEFAULT.items()}); _stage_loaded = False


def load_static(mats):
    """載入靜態量（純資料）。沒給的鍵維持目前值。"""
    new = dict(_S)
    for k, v in mats.items():
        if k not in ("base", "hand_to_tcp", "hand_to_cam", "link6_to_hand"):
            raise KeyError("未知的靜態量 %r" % k)
        new[k] = _mat4(v, k)
    _S.update(new)


def load_static_from_stage(stage, pxr=None):
    """Kit 內只呼叫一次：從 USD 讀基座、手→TCP、手→相機光學中心（皆為世界變換，轉成固定相對變換）。
    啟動讀 USD 的程式碼全部只放這裡（B01 靜態檢查器的唯一白名單）。第二次呼叫直接略過。
    pxr：可注入的 pxr 模組（或有 Usd、UsdGeom 屬性的物件）；預設 None 才在這裡 import pxr（離線測試傳假模組）。"""
    global _stage_loaded
    if _stage_loaded:
        return
    if pxr is None:
        import pxr
    Usd, UsdGeom = pxr.Usd, pxr.UsdGeom

    def world(path):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("USD prim 不存在：%s" % path)
        g = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array([[g[r][c] for c in range(4)] for r in range(4)], dtype=float).T   # USD 為列向量慣例（平移在第 4 列）→ 轉成行向量 4x4

    link6 = None
    for pr in Usd.PrimRange(stage.GetPrimAtPath(ARTICULATION_PATH)):
        if pr.GetName().startswith("link_6"):
            link6 = str(pr.GetPath()); break
    if link6 is None:
        raise RuntimeError("找不到 link_6* 連桿：%s" % ARTICULATION_PATH)
    base, l6, hand_w, tcp_w, cam_w = world(ARTICULATION_PATH), world(link6), world(HAND_LINK_PATH), world(TCP_PRIM_PATH), world(CAMERA_PRIM_PATH)
    hi = np.linalg.inv(hand_w)
    load_static(dict(base=base, link6_to_hand=np.linalg.inv(l6) @ hand_w, hand_to_tcp=hi @ tcp_w, hand_to_cam=hi @ cam_w))
    _stage_loaded = True


# ---- FK（運算順序與 lab/arm_fk.fk 完全一致，預設值下同一組 q 結果逐位相同）----
def _rz(t):
    c, s = np.cos(t), np.sin(t)
    M = np.eye(4); M[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]); return M


def _qarr(q):
    a = np.asarray(q, dtype=float).reshape(-1)
    if a.shape[0] != N_ARM or not np.all(np.isfinite(a)):
        raise ValueError("q 必須是 6 個有限數值")
    return a


def _chain(q):
    """→ (link_6 世界 4x4, [各關節轉動前的座標系 4x4（z 軸＝關節軸）])"""
    q = _qarr(q); M = _S["base"].copy(); pre = []
    for k in range(N_ARM):
        pre.append(M @ JT[k]); M = M @ JT[k] @ _rz(q[k])
    return M, pre


def link6_matrix(q):
    return _chain(q)[0]


def hand_matrix(q):
    return _chain(q)[0] @ _S["link6_to_hand"]


def tcp_matrix(q):
    M6 = _chain(q)[0]
    if np.array_equal(_S["link6_to_hand"], np.eye(4)):         # 預設：手＝link_6，與 arm_fk.fk 同一個乘法（逐位相同）
        return M6 @ _S["hand_to_tcp"]
    return M6 @ _S["link6_to_hand"] @ _S["hand_to_tcp"]


def camera_matrix(q):
    if _S["hand_to_cam"] is None:
        raise RuntimeError("相機偏移尚未載入（先 load_static／load_static_from_stage）")
    return hand_matrix(q) @ _S["hand_to_cam"]


def _quat_wxyz(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0); w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]); w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]); w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]); w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return (-q if q[0] < 0 else q).tolist()                    # 正規化、w ≥ 0


def _pose(M):
    return M[:3, 3].tolist(), _quat_wxyz(M[:3, :3])


def base_xy():
    """Robot base world xy (list, metres): a static value, read from the stage once by load_static_from_stage (before that: the lab/arm_fk.py default base)."""
    return [float(_S["base"][0, 3]), float(_S["base"][1, 3])]


def tcp(q):
    """→ (xyz list, wxyz list)，世界座標"""
    return _pose(tcp_matrix(q))


def hand(q):
    """手掌（Robotiq base_link；沒載入 link6_to_hand 時＝link_6 座標系）→ (xyz list, wxyz list)"""
    return _pose(hand_matrix(q))


def camera(q):
    """→ dict(position_m, right, up, forward)；相機看向本地 -Z（同 d455_capture.camera_frame）"""
    M = camera_matrix(q); R = M[:3, :3]
    n = lambda v: (v / np.linalg.norm(v)).tolist()
    return dict(position_m=M[:3, 3].tolist(), right=n(R[:, 0]), up=n(R[:, 1]), forward=n(-R[:, 2]))


def jacobian(q):
    """6x6：前三列線速度（m/s per rad/s）、後三列世界座標角速度；對 TCP 點。與 ik_controller 的 j_tcp 同慣例。"""
    _, pre = _chain(q); p = tcp_matrix(q)[:3, 3]; J = np.zeros((6, N_ARM))
    for k in range(N_ARM):
        z = pre[k][:3, 2]; o = pre[k][:3, 3]
        J[:3, k] = np.cross(z, p - o); J[3:, k] = z
    return J


# ---- 讀關節（全專案唯一允許讀前 6 軸關節角的地方）----
def _controller():
    reg = getattr(builtins, _REGISTRY_ATTR, None)
    inst = None if reg is None else reg.get("instance")
    if inst is None or getattr(inst, "_art", None) is None:
        raise RuntimeError("IK 控制器尚未啟動（registry instance 為空）")
    return inst


def read_q():
    """articulation 前 6 個自由度（rad，float64 ndarray）。"""
    inst = _controller()
    q = np.asarray(inst._art.get_dof_positions().numpy()[0], dtype=float)[list(inst._arm_dof_indices)][:N_ARM].copy()
    if q.shape[0] != N_ARM or not np.all(np.isfinite(q)):
        raise RuntimeError("手臂關節角不是 6 個有限數值：%s" % q.tolist())
    return q


def read_qd_for_record():
    """關節速度（rad/s）。名字寫明：只供紀錄峰值與監看平滑度，不得拿來做決策。"""
    inst = _controller()
    return np.asarray(inst._art.get_dof_velocities().numpy()[0], dtype=float)[list(inst._arm_dof_indices)][:N_ARM].copy()
