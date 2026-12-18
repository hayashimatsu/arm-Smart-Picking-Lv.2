"""Robotiq 2F-85 回報層（0b-B02）：模擬一個真機拿得到的三種夾爪回報，手臂程式只准讀這裡的輸出。

真機夾爪（官方手冊 2F-85 & 2F-140 Instruction Manual p.52–64，核對紀錄見 docs/robotiq-2f85-report-layer.md）只回報三件事：
  gPO  開合位置 0–255（0＝全開、255＝全閉；每格約 0.4 mm）
  gOBJ 物體偵測 0–3（見下）
  gCU  馬達電流 0–255（官方：約 10 mA 一格）
並接受一個位置指令 gPR 0–255。GOAL §4.1 第 4 點與原則 7：手臂做決定只准用這三個回報，
除了本檔，手臂程式不得讀夾爪模擬關節角；放開檢查只看 gPO。

分兩層：
  1. 純核心 RobotiqReport：輸入「這一幀的手指角度（度）、最近一次位置指令、時間」，輸出 GripperReport。不 import omni，可離線測。
  2. 薄的 Kit 轉接 read_finger_deg()／KitFingerReader：只讀 articulation 第 7 軸（index 6）finger_joint 一個自由度，
     不讀 5 個從動關節。這是全專案唯一允許讀夾爪關節角的地方。

gOBJ 定義以官方手冊為準（知識庫文章把 1、2 寫反，不採用）：
  0 手指正在往目標位置移動，還沒偵測到物體
  1 手指「張開」途中、還沒到目標就卡住：偵測到物體
  2 手指「閉合」途中、還沒到目標就卡住：偵測到物體
  3 手指已到目標位置；或物體夾過（曾是 2）之後掉了
  物體由 2 變 3 的那一刻，GripperReport.obj_dropped 只會是 True 一次（掉落主訊號）。

這張只做回報層，不接線；滑動偵測（gOBJ 仍是 2 但 gPO 往內收 ≥ 8 格就再夾緊）不在這裡（Lin 決定第 22 條 (4)）。
"""
import math
from dataclasses import dataclass
from typing import Optional

# ---- 角度 ↔ 格數 ---------------------------------------------------------------------------------------------------
DEG_MAX = 47.0               # 模擬夾爪主關節行程上限（同 gripper_controller.DEG_MAX）：0°＝全開、47°＝全閉
GPO_MAX = 255
# 對應：0～47° 線性對應 0～255（Lin 決定第 22 條 (3)）。每格約 0.184°；14 格≈2.58°、8 格≈1.47°。
# 已知差異（先不照做）：官方知識庫寫真機裝指尖時全開約讀 3、全閉約讀 230（手冊本文沒寫）。
# 要不要把 230 對到 47°，要 Lin 決定；要改只改這一個常數（GPO_AT_DEG_MAX）。
GPO_AT_DEG_MAX = 255.0
COUNTS_PER_DEG = GPO_AT_DEG_MAX / DEG_MAX

# ---- 物體偵測 ------------------------------------------------------------------------------------------------------
# 和現行接觸判定等價（fast_pick.py 的 contact_lag_deg=1.5）：閉合中，（指令位置−實際位置）≥ 這個角度，就是夾到東西（gOBJ=2）。
CONTACT_LAG_DEG = 1.5
CONTACT_LAG_COUNTS = CONTACT_LAG_DEG * COUNTS_PER_DEG    # ≈ 8.14 格
# 到達目標的容許誤差（同 fast_pick.close_once 等手指到位用的 0.5°）。落在 0.5°～1.5° 之間視為還在動（gOBJ=0）。
ARRIVE_TOL_DEG = 0.5

# ---- 馬達電流（合成值）--------------------------------------------------------------------------------------------
# 白話：這不是真的馬達電流，是用「指令位置 與 實際位置差多少格」湊出來的假電流：差越多，電流越大，最多 255。
# 官方只說 gCU 一格約 10 mA（手冊 p.57），沒有公開「差幾格＝幾 mA」的換算，所以真機的換算我們不知道；
# 這裡只保證「差越大、數值不會變小，且不超過 255」，不要拿這個數值去對真機的毫安培。
GCU_PER_LAG_COUNT = 1.0      # 每差 1 格給 1 格 gCU（合成用，沒有官方依據）
GCU_MAX = 255

_EPS = 1e-9


def deg_to_counts(deg: float) -> float:
    """度 → 格（浮點，不取整、不夾範圍）。0°→0、47°→255。"""
    return float(deg) * COUNTS_PER_DEG


def counts_to_deg(counts: float) -> float:
    """格 → 度。14 格≈2.58°、8 格≈1.47°。"""
    return float(counts) / COUNTS_PER_DEG


def deg_to_gpo(deg: float) -> int:
    """度 → gPO／gPR 整數格數，夾在 0–255（全開時關節讀到 -0.01° 也是 0）。"""
    return int(min(GPO_MAX, max(0, round(deg_to_counts(deg)))))


def gpo_to_deg(gpo: float) -> float:
    return counts_to_deg(gpo)


@dataclass(frozen=True)
class GripperReport:
    """一次回報。手臂只准讀這裡的欄位。"""
    gPO: int                 # 開合位置 0–255
    gOBJ: int                # 物體偵測 0–3
    gCU: int                 # 馬達電流 0–255（合成值，見上）
    gPR: Optional[int]       # 位置指令回聲 0–255；還沒下過指令是 None
    t: Optional[float]       # 這筆回報的更新時間；還沒更新過是 None
    updated: bool            # 這次呼叫有沒有真的更新（False＝被週期節流擋下、回上一筆）
    obj_dropped: bool        # 只在 gOBJ 由 2 變 3 的那一次更新是 True（之後回 False）


class RobotiqReport:
    """純核心：餵「手指角度、時間」，吐 GripperReport。指令用 command_deg()／command_gpr() 下。

    update_period_s：更新週期。預設 0＝每次 update()（每個模擬幀）都更新（Lin 決定第 22 條 (3)）；
    設成大於 0 時，距離上次更新不到這麼久就回上一筆（updated=False），不重算。

    已知限制：gOBJ 的「卡住」只看（指令−實際）落差（和現行接觸判定等價），沒有另外檢查手指速度；
    所以一次跳很遠的指令，手指還在自由移動的那幾幀也會讀到落差。現行做法（先跳到接觸前、再小步漸進）不受影響；
    接線時（B08 以後）要照這個行為用。
    """

    def __init__(self, update_period_s: float = 0.0):
        self.update_period_s = float(update_period_s)
        self.reset()

    def reset(self):
        self._cmd_deg: Optional[float] = None
        self._cmd_serial = 0              # 指令每換一次加 1：手指一動（新指令）就清掉物體偵測的記憶
        self._seen_serial = 0
        self._holding = False             # 上一次更新是 gOBJ=2（夾著東西）
        self._dropped_latch = False       # 掉了之後保持 3，直到下新指令
        self._last: Optional[GripperReport] = None
        self._last_t: Optional[float] = None
        # 掉落事件旗標（0b-B09）：obj_dropped 只在那一次 update() 的回傳值是 True，被別處先呼叫的 step 吃掉就看不到；
        # 所以另記一個只增不減的計數（不被新指令清掉），呼叫端在搬運開始時記下基準值，之後比大小就不會漏。
        self.drop_count = 0
        self.drop_t: Optional[float] = None

    # ---- 指令 ----
    def command_deg(self, deg: float):
        """下位置指令（度，0–47）。保留原始角度，不先取整到格，才能和現行 1.5° 接觸判定等價。"""
        deg = min(DEG_MAX, max(0.0, float(deg)))
        if self._cmd_deg is None or abs(deg - self._cmd_deg) > _EPS:
            self._cmd_serial += 1
        self._cmd_deg = deg

    def command_gpr(self, gpr: float):
        """下位置指令 gPR（0–255 格）。"""
        self.command_deg(counts_to_deg(min(GPO_MAX, max(0.0, float(gpr)))))

    @property
    def gpr(self) -> Optional[int]:
        return None if self._cmd_deg is None else deg_to_gpo(self._cmd_deg)

    # ---- 更新 ----
    def update(self, finger_deg: float, t: float) -> GripperReport:
        """這一幀的手指角度（度）與時間（秒）→ 回報。"""
        if (self._last is not None and self._last_t is not None and self.update_period_s > 0.0
                and t - self._last_t < self.update_period_s - _EPS):
            return GripperReport(self._last.gPO, self._last.gOBJ, self._last.gCU, self.gpr, self._last.t,
                                 updated=False, obj_dropped=False)

        gpo = deg_to_gpo(finger_deg)
        dropped = False
        if self._cmd_deg is None:
            gobj, gcu = 0, 0
        else:
            if self._cmd_serial != self._seen_serial:      # 新指令：清掉掉落鎖定；舊的「夾著」記憶不算掉落
                self._seen_serial = self._cmd_serial
                self._dropped_latch = False
                self._holding = False
            lag = self._cmd_deg - float(finger_deg)         # >0 閉合方向的落差、<0 張開方向
            if self._dropped_latch:
                gobj = 3
            elif lag >= CONTACT_LAG_DEG:
                gobj, self._holding = 2, True
            elif -lag >= CONTACT_LAG_DEG:
                gobj, self._holding = 1, False
            elif self._holding:                             # 夾過（上一筆是 2），現在落差消失＝物體掉了
                gobj, dropped = 3, True
                self._holding, self._dropped_latch = False, True
                self.drop_count += 1
                self.drop_t = float(t)
            elif abs(lag) <= ARRIVE_TOL_DEG:
                gobj = 3
            else:
                gobj = 0
            gcu = int(min(GCU_MAX, max(0, math.floor(abs(deg_to_counts(lag)) * GCU_PER_LAG_COUNT + 0.5))))

        self._last_t = float(t)
        self._last = GripperReport(gPO=gpo, gOBJ=gobj, gCU=gcu, gPR=self.gpr, t=float(t), updated=True, obj_dropped=dropped)
        return self._last


# ---- Kit 轉接（唯一允許讀夾爪關節角的地方）-------------------------------------------------------------------------
ARTICULATION_PATH = "/World/ArmWithHandOnly"
FINGER_DOF_INDEX = 6        # 第 7 軸 finger_joint；另 5 個（index 7～11）是從動關節，不讀


def _cached_prim(cls, path):
    """同 gripper_controller 的共用快取（避免每次重建 physics view 造成效能下降）。"""
    import builtins as _b, os as _os
    fn = getattr(_b, "_nhc_cached_prim_fn", None)
    if fn is None:
        here = _os.path.dirname(_os.path.abspath(globals().get("__file__", "features/motion/robotiq_report.py")))
        p = _os.path.join(here, "prim_cache.py"); g = {"__file__": p}
        exec(compile(open(p, encoding="utf-8").read(), p, "exec"), g)
        fn = g["cached_prim"]; setattr(_b, "_nhc_cached_prim_fn", fn)
    return fn(cls, path)


def read_finger_deg(art=None) -> float:
    """讀 finger_joint（articulation 第 7 軸）一個自由度，回傳度。art 可傳已建好的 Articulation（測試用假的）。"""
    if art is None:
        from isaacsim.core.experimental.prims import Articulation
        art = _cached_prim(Articulation, ARTICULATION_PATH)
    return float(art.get_dof_positions().numpy()[0][FINGER_DOF_INDEX]) * (180.0 / math.pi)


class KitFingerReader:
    """把純核心接上 Kit：每個模擬幀呼叫 step(t)，讀一個關節角、回 GripperReport。"""

    def __init__(self, core: Optional[RobotiqReport] = None, art=None):
        self.core = core if core is not None else RobotiqReport()
        self._art = art

    def command_deg(self, deg: float):
        self.core.command_deg(deg)

    def command_gpr(self, gpr: float):
        self.core.command_gpr(gpr)

    @property
    def drop_count(self) -> int:
        """物體狀態由 2 變 3 的累計次數（只增不減；0b-B09 掉落主訊號的事件旗標）。"""
        return self.core.drop_count

    def step(self, t: float) -> GripperReport:
        return self.core.update(read_finger_deg(self._art), t)
