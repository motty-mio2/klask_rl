import re
from pathlib import Path
from typing import Any

import mujoco  # type: ignore
import numpy as np

import config
import torch as th


def get_device() -> str:
    # if th.backends.mps.is_available():
    #     return "mps"
    # if th.cuda.is_available():
    #     return "cuda"
    return "cpu"


class MotorFilter:
    """CoreXY モータスペック（最高速度・加速度）による指令値制限フィルタ"""

    def __init__(self, init_pos: float, max_vel: float, max_acc: float, dt: float) -> None:
        self.pos = init_pos
        self.vel = 0.0
        self.max_vel = max_vel
        self.max_acc = max_acc
        self.dt = dt

    def reset(self, init_pos: float) -> None:
        self.pos = init_pos
        self.vel = 0.0

    def update(self, target_pos: float) -> float:
        # 残り距離
        dx = target_pos - self.pos

        # 減速限界：ブレーキ距離 d = v^2 / (2 * a) から逆算される最大許容速度
        # v_limit = sqrt(2 * a_max * |dx|)
        # 非常に小さい dx の領域での数値的不安定性を防ぐため、目標に直接到達可能な速度を上限とする
        if abs(dx) < 1e-6:
            desired_vel = 0.0
        else:
            v_limit = (2.0 * self.max_acc * abs(dx)) ** 0.5
            desired_vel = np.sign(dx) * min(self.max_vel, v_limit)

        # 加速度制限
        desired_acc = (desired_vel - self.vel) / self.dt
        acc = np.clip(desired_acc, -self.max_acc, self.max_acc)

        # 速度更新
        self.vel += acc * self.dt
        self.vel = np.clip(self.vel, -self.max_vel, self.max_vel)

        # 位置更新
        self.pos += self.vel * self.dt
        return self.pos


# ==========================================
# MuJoCo モデルの読み込み
# ==========================================
_MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


def _is_real_mesh(path: Path) -> bool:
    """ファイルが存在し、Git LFS のポインタファイルではない実メッシュかを判定"""
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        return not f.read(64).startswith(b"version https://git-lfs")


def load_klask_model() -> Any:
    """klask.xml を読み込む。

    描画専用のメッシュ (contype=0) が欠落 / LFS ポインタのままの場合は、
    そのメッシュを取り除いて読み込む (物理挙動には影響しない)。
    """
    xml = (_MODEL_DIR / "klask.xml").read_text()
    assets: dict[str, bytes] = {}
    for mesh_name, file_name in re.findall(r'<mesh name="(\w+)" file="([^"]+)"', xml):
        mesh_path = _MODEL_DIR / file_name
        if _is_real_mesh(mesh_path):
            assets[file_name] = mesh_path.read_bytes()
        else:
            xml = re.sub(rf'\s*<mesh name="{mesh_name}"[^>]*/>', "", xml)
            xml = re.sub(rf'\s*<geom[^>]*mesh="{mesh_name}"[^>]*/>', "", xml)
    return mujoco.MjModel.from_xml_string(xml, assets)


# ==========================================
# 強力なルールベース練習相手 (高速ラリー強制発生用)
# ==========================================
class AggressiveHeuristicPolicy:
    """ボールが来たら確実に相手ゴールまたは壁反射で強烈に打ち返す強力なAI。

    セルフプレイ初期のお見合いを打破し、激しいラリーを強制的に発生させる。
    """

    X_SCALE = 0.16
    Y_SCALE = 0.21
    RANGE_X = 0.1511
    RANGE_Y = 0.0976
    STRIKER_Y0 = -0.105
    OPP_HOLE = np.array([0.0, 0.174])
    OWN_HOLE = np.array([0.0, -0.174])

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        puck = np.array([obs[0] * self.X_SCALE, obs[1] * self.Y_SCALE])
        striker = np.array([obs[2] * self.X_SCALE, obs[3] * self.Y_SCALE])
        puck_vel = np.array([obs[-6], obs[-5]]) * config.OBS_VEL_SCALE

        if puck[1] < 0.0:
            # 自陣にボールがある:
            predicted_puck = puck + puck_vel * 0.06
            to_goal = self.OPP_HOLE - predicted_puck
            to_goal_dir = to_goal / (np.linalg.norm(to_goal) + 1e-6)

            # ストライカーがボールより前 (相手側) にいる場合は、一旦ボールの後ろへ回り込む
            if striker[1] > predicted_puck[1] + 0.01:
                # ボールを迂回して後ろへ
                offset_x = 0.04 if striker[0] >= predicted_puck[0] else -0.04
                target = predicted_puck + np.array([offset_x, -0.04])
            else:
                # ボールの後ろにいるので、相手ゴール方向へ勢いよくボールを踏み抜いて叩く
                target = predicted_puck + to_goal_dir * 0.05
        else:
            # 敵陣にボールがある: 自ゴールとボールを結ぶシュートコースを完璧に遮蔽ブロック
            to_puck = puck - self.OWN_HOLE
            to_puck_dir = to_puck / (np.linalg.norm(to_puck) + 1e-6)
            target = self.OWN_HOLE + to_puck_dir * 0.065
            target[1] = max(target[1], -0.14)

        # 自ゴール穴への落下回避
        d = target - self.OWN_HOLE
        if np.linalg.norm(d) < 0.038:
            target = self.OWN_HOLE + d / (np.linalg.norm(d) + 1e-6) * 0.038

        # 可動範囲内にクリップ
        target[0] = np.clip(target[0], -self.RANGE_X, self.RANGE_X)
        target[1] = np.clip(target[1], self.STRIKER_Y0 - self.RANGE_Y, min(-0.01, self.STRIKER_Y0 + self.RANGE_Y))

        if getattr(config, "ACTION_MODE", "absolute") == "delta":
            # 相対速度・変位モード: target へ向かう速度指令を出力 (目標位置に到達したら 0 で静止)
            diff = target - striker
            max_d = getattr(config, "MAX_STEP_DELTA", 0.01333)
            action = np.clip(diff / max_d, -1.0, 1.0).astype(np.float32)
        else:
            # 旧・絶対位置モード
            action = np.array(
                [target[0] / self.RANGE_X, (target[1] - self.STRIKER_Y0) / self.RANGE_Y],
                dtype=np.float32,
            )
        return np.clip(action, -1.0, 1.0), None


# 互換性エイリアス
HeuristicPolicy = AggressiveHeuristicPolicy

