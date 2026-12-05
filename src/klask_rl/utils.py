import re
from pathlib import Path
from typing import Any

import mujoco  # type: ignore
import numpy as np

from klask_rl import config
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
# 高度な先読み＆壁反射インターセプトAI (スパーリング用)
# ==========================================
class AggressiveHeuristicPolicy:
    """壁反射の物理計算と未来着弾点の先回り、強力なスイング打球を行うAI。

    人間の上級プレイヤーのように、ボールが自陣に来る前に先回りして構え、
    引きつけてから相手ゴールへ一気に打ち抜く。
    """

    RANGE_X = 0.145
    RANGE_Y = 0.095
    STRIKER_Y0 = -0.105
    OPP_HOLE = np.array([0.0, 0.174])
    OWN_HOLE = np.array([0.0, -0.174])
    DEFENSE_LINE_Y = -0.090  # 守備・待ち構え基本ライン

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()

    def _predict_intercept_x(self, px: float, py: float, vx: float, vy: float, target_y: float) -> float:
        """壁バウンド反射を考慮した未来X到達地点の幾何計算"""
        if vy >= -0.03:
            return float(np.clip(px, -self.RANGE_X, self.RANGE_X))
        t = (target_y - py) / vy
        if t <= 0.0 or t > 1.5:
            return float(np.clip(px, -self.RANGE_X, self.RANGE_X))

        x_raw = px + vx * t
        w = 2.0 * self.RANGE_X
        shifted = (x_raw + self.RANGE_X) % (2.0 * w)
        if shifted > w:
            shifted = 2.0 * w - shifted
        return float(shifted - self.RANGE_X)

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        striker = obs[0:2]
        striker_vel = obs[2:4]
        puck = obs[8:10]
        puck_vel = obs[10:12]

        # 1. 守備位置・迎撃位置の決定
        if puck[1] < -0.015:
            # 【自陣ボール局面: 確実なミート＆強打スイング】
            # ボールの速度を考慮した近未来位置 (遅い球はほぼ現在位置)
            puck_pred = puck + puck_vel * 0.04
            dx = puck_pred[0] - striker[0]
            dy = puck_pred[1] - striker[1]

            # ボールから相手ゴールへの方向
            to_goal = self.OPP_HOLE - puck_pred
            to_goal_dir = to_goal / (np.linalg.norm(to_goal) + 1e-6)

            if puck_pred[1] < -0.155 or abs(puck_pred[0]) > 0.125:
                # 壁際・コーナーのボール: 真後ろ回り込みが壁に阻まれるため、
                # 少し後ろ斜めからボールの中心を通って盤面内側・前方へ掻き出す
                to_ball = puck_pred - striker
                dist_b = float(np.linalg.norm(to_ball))
                if dist_b < 0.035 and dy > -0.005:
                    # 近いのでそのままボールを貫通して前・内側へ押し出す
                    push_dir = np.array([-np.sign(puck_pred[0]) * 0.4 if abs(puck_pred[0]) > 0.11 else 0.0, 1.0])
                    push_dir /= np.linalg.norm(push_dir)
                    target = puck_pred + push_dir * 0.05
                else:
                    # まずボールの少し後ろ内側へアプローチ
                    inward_x = -np.sign(puck_pred[0]) * 0.015 if abs(puck_pred[0]) > 0.11 else 0.0
                    target = np.array([puck_pred[0] + inward_x, max(puck_pred[1] - 0.02, -0.19)])
            elif dy > 0.010 and abs(dx) < 0.014:
                # ボールの真後ろの狭いスイング窓に入っている:
                # ボールの中心を確実に貫通して相手ゴール方向へ全力スイング！
                strike_dir = puck_pred - striker
                strike_dir /= (np.linalg.norm(strike_dir) + 1e-6)
                blend_dir = strike_dir * 0.7 + to_goal_dir * 0.3
                blend_dir /= (np.linalg.norm(blend_dir) + 1e-6)
                target = puck_pred + blend_dir * 0.065
            elif dy > 0.005:
                # ボールより後ろにいるがX軸がまだズレている:
                # ゴール射線上のボール真後ろ (2.5cm後ろ) へ正確にXを合わせる
                behind_spot = puck_pred - to_goal_dir * 0.025
                target = behind_spot
            else:
                # ボールより前にいるか真横: 横を迂回してボールの後ろ (-y) へ素早く回り込む
                avoid_offset_x = 0.038 if striker[0] >= puck_pred[0] else -0.038
                if abs(puck_pred[0] + avoid_offset_x) > self.RANGE_X:
                    avoid_offset_x = -avoid_offset_x
                target = np.array([puck_pred[0] + avoid_offset_x, puck_pred[1] - 0.035])

        elif puck_vel[1] < -0.05:
            # 【接近中局面: 壁反射先読みによるインターセプト待ち構え】
            # ボールが自陣守備ライン (y = -0.09) に到達するX座標を事前予測
            pred_x = self._predict_intercept_x(
                puck[0], puck[1], puck_vel[0], puck_vel[1], self.DEFENSE_LINE_Y
            )
            # 自陣穴をブロックしない位置で待ち受ける
            target = np.array([pred_x, self.DEFENSE_LINE_Y])

        else:
            # 【敵陣ボール局面: シュート遮蔽ポジショニング】
            # 相手ゴール穴と自ゴール穴を結ぶ射線上の守備ラインに待機
            to_puck = puck - self.OWN_HOLE
            to_puck_dir = to_puck / (np.linalg.norm(to_puck) + 1e-6)
            target = self.OWN_HOLE + to_puck_dir * 0.08
            target[1] = np.clip(target[1], -0.13, -0.07)

        # 2. 自陣ゴール穴への落下回避 (Klask自滅防止)
        d_hole = target - self.OWN_HOLE
        dist_hole = float(np.linalg.norm(d_hole))
        if dist_hole < 0.040:
            target = self.OWN_HOLE + (d_hole / (dist_hole + 1e-6)) * 0.040

        # 3. 可動限界内にクリップ
        target[0] = np.clip(target[0], -self.RANGE_X, self.RANGE_X)
        y_min = self.STRIKER_Y0 - self.RANGE_Y
        y_max = min(-0.015, self.STRIKER_Y0 + self.RANGE_Y)
        target[1] = np.clip(target[1], y_min, y_max)

        # 4. 目標値への速度指令 [-1, 1] (キレのある素早い応答)
        diff = target - striker
        # Pゲイン高めの機敏な指令
        action = np.clip(diff / 0.025, -1.0, 1.0).astype(np.float32)
        return action, None


# 互換性エイリアス
HeuristicPolicy = AggressiveHeuristicPolicy

