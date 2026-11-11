import os
from collections import deque
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco  # type: ignore
import numpy as np
import torch as th
from gymnasium import spaces

from klask_rl import config
from klask_rl.utils import AggressiveHeuristicPolicy, load_klask_model


def calculate_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """2つの2Dベクトルのなす角 [0, pi] を計算"""
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 0.0
    cos_theta = float(np.dot(v1, v2) / (norm1 * norm2))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.arccos(cos_theta))


class KlaskEnv(gym.Env[np.ndarray, np.ndarray]):
    """Klask MuJoCo Environment (Real-Hardware Spec: 30Hz Control / 60fps Vision Estimator).

    Observation (20 dims):
      [0:2]   own_pos (x, y) [m] (Encoder/Motor feedback: accurate & zero latency)
      [2:4]   own_vel (vx, vy) [m/s]
      [4:6]   other_pos (x, y) [m] (Vision: with realistic noise & occasional dropout)
      [6:8]   other_vel (vx, vy) [m/s]
      [8:10]  ball_pos (x, y) [m] (Vision: 60fps camera latest frame)
      [10:12] ball_vel (vx, vy) [m/s] (Estimated from consecutive 60fps frames, dt=16.67ms)
      [12:16] Relative geometric angles (angle_own_ball_goal, angle_other_ball_goal, etc.)
      [16:20] Relative geometric distances (ball-goals, ball-players)

    Actions:
      2D continuous [-1.0, 1.0] velocity command, rate-limited by max_accel (3.0 m/s^2)
      and safe-clamped near boundaries (collision avoidance).
    """

    def __init__(
        self,
        render_mode: str | None = None,
        mode: str = "pretrain",
    ) -> None:
        super().__init__()
        th.set_num_threads(1)

        self.inference_hz = config.INFERENCE_HZ
        self.num_substeps = config.MUJOCO_SUBSTEPS
        self.step_dt = 1.0 / self.inference_hz
        self.substep_dt = self.step_dt / self.num_substeps

        # 60fps カメラサンプリングのサブステップ位置 (中間ステップ = 16.67ms 前)
        self.camera_mid_substep = self.num_substeps // 2
        self.camera_dt = (self.num_substeps - self.camera_mid_substep) * self.substep_dt

        self.mode = mode  # "pretrain" or "selfplay"

        self.metadata: dict[str, Any] = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(self.inference_hz),
        }

        self.model = load_klask_model()
        self.model.opt.timestep = self.substep_dt
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer: Any = None
        self.opponent_policy: Any = None
        self._opponent_key: str | None = None

        # 幾何パラメータ
        self.range_x = np.array(config.JOINT_X_LIMIT, dtype=np.float64)
        self.range_y1 = np.array(config.JOINT_Y1_LIMIT, dtype=np.float64)
        self.range_y2 = np.array(config.JOINT_Y2_LIMIT, dtype=np.float64)

        self.hole_player = np.array(config.PLAYER_GOAL[:2], dtype=np.float64)
        self.hole_opponent = np.array(config.OPPONENT_GOAL[:2], dtype=np.float64)
        self.hole_radius = config.HOLE_RADIUS
        self.peg_radius = config.PEG_RADIUS
        self.puck_radius = config.PUCK_RADIUS
        self.contact_dist = self.peg_radius + self.puck_radius + 0.002
        self.max_ball_vel = config.MAX_BALL_VEL

        # 衝突回避パラメータ
        self.decel_distance = config.COLLISION_AVOIDANCE_DECEL_DIST
        self.min_clearance = config.COLLISION_AVOIDANCE_MIN_CLEARANCE

        # 速度・加速度制限 (現行 CoreXY 実機スペック: 0.4 m/s, 3.0 m/s^2)
        self.max_vel = config.MOTOR_MAX_VELOCITY
        self.max_acc = config.MOTOR_MAX_ACCEL
        self.max_dv = self.max_acc * self.step_dt

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(config.OBS_DIM,), dtype=np.float32
        )

        self.prev_v1 = np.zeros(2, dtype=np.float64)
        self.prev_v2 = np.zeros(2, dtype=np.float64)
        self.ref_p1 = np.zeros(2, dtype=np.float64)
        self.ref_p2 = np.zeros(2, dtype=np.float64)

        # 60fps ビジョンバッファ (中間フレーム位置記録用)
        self.ball_pos_mid = np.zeros(2, dtype=np.float64)
        self.other_pos_cached_p1 = np.zeros(2, dtype=np.float64)
        self.other_pos_cached_p2 = np.zeros(2, dtype=np.float64)

        self.episode_steps = 0
        self.max_steps = config.MAX_EPISODE_STEPS
        self.num_hits = 0
        self.total_env_steps = 0
        self.stall_steps = 0

        self.ball_init_vel_prob = 1.0
        self.ball_init_max_vel = 0.75

    def set_mode(self, mode: str) -> None:
        assert mode in ("pretrain", "selfplay")
        self.mode = mode

    def set_opponent_policy(self, policy: Any) -> None:
        if policy is None or policy == "none":
            self.opponent_policy = None
            self._opponent_key = "none"
        elif policy == "heuristic":
            self.opponent_policy = AggressiveHeuristicPolicy()
            self._opponent_key = "heuristic"
        elif isinstance(policy, str):
            if self._opponent_key == policy and self.opponent_policy is not None:
                return
            if os.path.exists(policy) or os.path.exists(policy + ".zip"):
                try:
                    from stable_baselines3 import PPO
                    load_path = policy if policy.endswith(".zip") else policy + ".zip"
                    self.opponent_policy = PPO.load(load_path, device="cpu")
                    self._opponent_key = policy
                except Exception as e:
                    print(f"[KlaskEnv] Failed to load opponent {policy}: {e}")
                    self.opponent_policy = AggressiveHeuristicPolicy()
                    self._opponent_key = "heuristic"
            else:
                self.opponent_policy = AggressiveHeuristicPolicy()
                self._opponent_key = "heuristic"
        else:
            self.opponent_policy = policy
            self._opponent_key = "custom"

    # ------------------------------------------------------------------
    # 観測計算 (ビジョン60fps速度推定 ＆ 実機ノイズ模擬)
    # ------------------------------------------------------------------
    def _compute_extended_obs(
        self,
        own_pos: np.ndarray,
        own_vel: np.ndarray,
        other_pos: np.ndarray,
        other_vel: np.ndarray,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        own_goal: np.ndarray,
        other_goal: np.ndarray,
    ) -> np.ndarray:
        v_own_to_ball = ball_pos - own_pos
        v_own_to_goal = other_goal - own_pos
        v_own_to_other = other_pos - own_pos

        v_other_to_ball = ball_pos - other_pos
        v_other_to_goal = own_goal - other_pos
        v_other_to_own = own_pos - other_pos

        ang_own_ball_goal = calculate_angle(v_own_to_ball, v_own_to_goal)
        ang_other_ball_goal = calculate_angle(v_other_to_ball, v_other_to_goal)
        ang_own_ball_other = calculate_angle(v_own_to_ball, v_own_to_other)
        ang_other_ball_own = calculate_angle(v_other_to_ball, v_other_to_own)

        dist_ball_own_goal = float(np.linalg.norm(ball_pos - own_goal))
        dist_ball_other_goal = float(np.linalg.norm(ball_pos - other_goal))
        dist_ball_own = float(np.linalg.norm(v_own_to_ball))
        dist_ball_other = float(np.linalg.norm(v_other_to_ball))

        obs = np.array([
            own_pos[0], own_pos[1],
            own_vel[0], own_vel[1],
            other_pos[0], other_pos[1],
            other_vel[0], other_vel[1],
            ball_pos[0], ball_pos[1],
            ball_vel[0], ball_vel[1],
            ang_own_ball_goal,
            ang_other_ball_goal,
            ang_own_ball_other,
            ang_other_ball_own,
            dist_ball_own_goal,
            dist_ball_other_goal,
            dist_ball_own,
            dist_ball_other,
        ], dtype=np.float32)
        return obs

    def _get_obs_p1(self) -> np.ndarray:
        # 自位置・速度 (モータエンコーダ: 高精度・ノイズなし)
        s1_pos = self.data.qpos[0:2] + np.array([0.0, -config.STRIKER_Y_OFFSET])
        s1_vel = self.data.qvel[0:2].copy()

        # 相手位置 (カメラビジョン: ノイズ・欠落を模擬)
        s2_pos_true = self.data.qpos[2:4] + np.array([0.0, config.STRIKER_Y_OFFSET])
        if config.ENABLE_REAL_SENSOR_NOISE and self.np_random.random() < config.OPPONENT_DROP_PROB:
            s2_pos = self.other_pos_cached_p1.copy()
        else:
            s2_pos = s2_pos_true.copy()
            if config.ENABLE_REAL_SENSOR_NOISE:
                s2_pos += self.np_random.normal(0.0, config.OPPONENT_POS_NOISE_STD, size=2)
            self.other_pos_cached_p1 = s2_pos.copy()
        s2_vel = self.data.qvel[2:4].copy()

        # ボール (最新カメラフレーム位置 ＋ 60fps直近差分からの速度推定)
        b_pos = self.data.qpos[4:6].copy()
        # 60fps (dt ≈ 16.67ms) の差分から速度を算出
        b_vel = (b_pos - self.ball_pos_mid) / max(self.camera_dt, 1e-4)
        b_vel = np.clip(b_vel, -config.MAX_BALL_VEL, config.MAX_BALL_VEL)

        return self._compute_extended_obs(
            own_pos=s1_pos,
            own_vel=s1_vel,
            other_pos=s2_pos,
            other_vel=s2_vel,
            ball_pos=b_pos,
            ball_vel=b_vel,
            own_goal=self.hole_player,
            other_goal=self.hole_opponent,
        )

    def _get_obs_p2(self) -> np.ndarray:
        """P2視点: 盤面座標を180°反転 (点対称)"""
        s1_pos_true = -(self.data.qpos[0:2] + np.array([0.0, -config.STRIKER_Y_OFFSET]))
        if config.ENABLE_REAL_SENSOR_NOISE and self.np_random.random() < config.OPPONENT_DROP_PROB:
            s1_pos = self.other_pos_cached_p2.copy()
        else:
            s1_pos = s1_pos_true.copy()
            if config.ENABLE_REAL_SENSOR_NOISE:
                s1_pos += self.np_random.normal(0.0, config.OPPONENT_POS_NOISE_STD, size=2)
            self.other_pos_cached_p2 = s1_pos.copy()
        s1_vel = -self.data.qvel[0:2].copy()

        s2_pos = -(self.data.qpos[2:4] + np.array([0.0, config.STRIKER_Y_OFFSET]))
        s2_vel = -self.data.qvel[2:4].copy()

        b_pos = -self.data.qpos[4:6].copy()
        b_vel = (b_pos - (-self.ball_pos_mid)) / max(self.camera_dt, 1e-4)
        b_vel = np.clip(b_vel, -config.MAX_BALL_VEL, config.MAX_BALL_VEL)

        return self._compute_extended_obs(
            own_pos=s2_pos,
            own_vel=s2_vel,
            other_pos=s1_pos,
            other_vel=s1_vel,
            ball_pos=b_pos,
            ball_vel=b_vel,
            own_goal=self.hole_player,
            other_goal=self.hole_opponent,
        )

    # ------------------------------------------------------------------
    # 制御 & 衝突回避
    # ------------------------------------------------------------------
    def _apply_collision_avoidance(
        self,
        vel: np.ndarray,
        pos_joint: np.ndarray,
        range_x: np.ndarray,
        range_y: np.ndarray,
    ) -> np.ndarray:
        v_out = vel.copy()
        safe_zone = self.decel_distance + self.peg_radius

        # X軸
        dist_min_x = pos_joint[0] - range_x[0]
        if dist_min_x <= safe_zone:
            if dist_min_x <= self.min_clearance:
                v_out[0] = max(v_out[0], 0.0)
            else:
                interp = (self.max_vel / self.decel_distance) * (dist_min_x - self.min_clearance)
                v_out[0] = max(v_out[0], -interp)
        dist_max_x = range_x[1] - pos_joint[0]
        if dist_max_x <= safe_zone:
            if dist_max_x <= self.min_clearance:
                v_out[0] = min(v_out[0], 0.0)
            else:
                interp = (self.max_vel / self.decel_distance) * (dist_max_x - self.min_clearance)
                v_out[0] = min(v_out[0], interp)

        # Y軸
        dist_min_y = pos_joint[1] - range_y[0]
        if dist_min_y <= safe_zone:
            if dist_min_y <= self.min_clearance:
                v_out[1] = max(v_out[1], 0.0)
            else:
                interp = (self.max_vel / self.decel_distance) * (dist_min_y - self.min_clearance)
                v_out[1] = max(v_out[1], -interp)
        dist_max_y = range_y[1] - pos_joint[1]
        if dist_max_y <= safe_zone:
            if dist_max_y <= self.min_clearance:
                v_out[1] = min(v_out[1], 0.0)
            else:
                interp = (self.max_vel / self.decel_distance) * (dist_max_y - self.min_clearance)
                v_out[1] = min(v_out[1], interp)

        return v_out

    def _scale_action_to_velocity(
        self,
        action: np.ndarray,
        prev_v: np.ndarray,
        pos_joint: np.ndarray,
        range_x: np.ndarray,
        range_y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        v_target = np.clip(action, -1.0, 1.0) * self.max_vel
        dv = np.clip(v_target - prev_v, -self.max_dv, self.max_dv)
        v_rate_limited = prev_v + dv
        v_cmd = self._apply_collision_avoidance(v_rate_limited, pos_joint, range_x, range_y)
        return v_cmd, v_rate_limited

    # ------------------------------------------------------------------
    # リセット
    # ------------------------------------------------------------------
    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        rng = self.np_random

        p1_x = rng.uniform(-0.08, 0.08)
        p1_y = rng.uniform(-0.02, 0.04)  # 物理joint座標 (世界座標 y = -0.125 ~ -0.065 の守備体勢)
        p2_x = rng.uniform(-0.08, 0.08)
        p2_y = rng.uniform(-0.04, 0.02)  # 世界座標 y = 0.065 ~ 0.125

        self.data.qpos[0] = p1_x
        self.data.qpos[1] = p1_y
        self.data.qpos[2] = p2_x
        self.data.qpos[3] = p2_y

        # 公式Klaskサーブ再現: 自陣側または敵陣側のサーブスポットから相手陣地へ打ち出す
        serve_side = 1.0 if rng.random() < 0.5 else -1.0
        b_x = rng.uniform(-0.11, 0.11)
        b_y = serve_side * rng.uniform(0.08, 0.15)
        self.data.qpos[4] = b_x
        self.data.qpos[5] = b_y
        self.data.qpos[6] = 0.01

        # サーブ初速 (相手コートへ向けて斜めまたはストレートに打ち込み)
        serve_speed = rng.uniform(0.35, self.ball_init_max_vel)
        # 相手コート方向 (serve_sideが1(敵陣)なら-y方向へ、-1(自陣)なら+y方向へ)
        dir_y = -1.0 if serve_side > 0 else 1.0
        angle = np.arctan2(dir_y, rng.uniform(-0.8, 0.8))
        self.data.qvel[4] = serve_speed * np.cos(angle)
        self.data.qvel[5] = serve_speed * np.sin(angle)

        self.ref_p1 = self.data.qpos[0:2].copy()
        self.ref_p2 = self.data.qpos[2:4].copy()
        self.data.ctrl[0:2] = self.ref_p1
        self.data.ctrl[2:4] = self.ref_p2

        self.prev_v1 = np.zeros(2, dtype=np.float64)
        self.prev_v2 = np.zeros(2, dtype=np.float64)

        self.ball_pos_mid = self.data.qpos[4:6].copy()
        self.other_pos_cached_p1 = self.data.qpos[2:4] + np.array([0.0, config.STRIKER_Y_OFFSET])
        self.other_pos_cached_p2 = -(self.data.qpos[0:2] + np.array([0.0, -config.STRIKER_Y_OFFSET]))

        self.episode_steps = 0
        self.num_hits = 0
        self.stall_steps = 0

        mujoco.mj_forward(self.model, self.data)

        return self._get_obs_p1(), {}

    # ------------------------------------------------------------------
    # ステップ実行 (30Hz制御 ＋ 60fpsビジョンサンプリング)
    # ------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        self.total_env_steps += 1
        self.episode_steps += 1

        action_p1 = np.asarray(action, dtype=np.float64)

        if self.opponent_policy is not None:
            act_p2, _ = self.opponent_policy.predict(self._get_obs_p2(), deterministic=True)
            action_p2 = np.asarray(act_p2, dtype=np.float64)
        else:
            action_p2 = np.zeros(2, dtype=np.float64)

        v_cmd_p1, v_next_p1 = self._scale_action_to_velocity(
            action_p1, self.prev_v1, self.data.qpos[0:2], self.range_x, self.range_y1
        )
        self.prev_v1 = v_next_p1

        world_act_p2 = -action_p2
        v_cmd_p2, v_next_p2 = self._scale_action_to_velocity(
            world_act_p2, self.prev_v2, self.data.qpos[2:4], self.range_x, self.range_y2
        )
        self.prev_v2 = v_next_p2

        terminated = False
        outcome: str | None = None
        hit_occurred = False

        for substep_idx in range(self.num_substeps):
            self.ref_p1 += v_cmd_p1 * self.substep_dt
            self.ref_p1[0] = np.clip(self.ref_p1[0], self.range_x[0], self.range_x[1])
            self.ref_p1[1] = np.clip(self.ref_p1[1], self.range_y1[0], self.range_y1[1])

            self.ref_p2 += v_cmd_p2 * self.substep_dt
            self.ref_p2[0] = np.clip(self.ref_p2[0], self.range_x[0], self.range_x[1])
            self.ref_p2[1] = np.clip(self.ref_p2[1], self.range_y2[0], self.range_y2[1])

            self.data.ctrl[0:2] = self.ref_p1
            self.data.ctrl[2:4] = self.ref_p2

            mujoco.mj_step(self.model, self.data)

            # 60fps カメラサンプリング地点 (中間ステップ 16.67ms 前の位置を記録)
            if substep_idx == self.camera_mid_substep:
                self.ball_pos_mid = self.data.qpos[4:6].copy()

            p_pos = self.data.qpos[4:6]
            s1_pos = self.data.qpos[0:2] + np.array([0.0, -config.STRIKER_Y_OFFSET])
            s2_pos = self.data.qpos[2:4] + np.array([0.0, config.STRIKER_Y_OFFSET])
            b_vel_norm = float(np.linalg.norm(self.data.qvel[4:6]))

            if np.linalg.norm(p_pos - self.hole_opponent) < self.hole_radius and b_vel_norm < self.max_ball_vel:
                outcome = "win_goal"
                terminated = True
                break
            elif np.linalg.norm(p_pos - self.hole_player) < self.hole_radius and b_vel_norm < self.max_ball_vel:
                outcome = "lose_goal"
                terminated = True
                break
            elif np.linalg.norm(s1_pos - self.hole_player) < self.hole_radius:
                outcome = "lose_klask"
                terminated = True
                break
            elif np.linalg.norm(s2_pos - self.hole_opponent) < self.hole_radius:
                outcome = "win_klask"
                terminated = True
                break

            if np.linalg.norm(s1_pos - p_pos) < self.contact_dist:
                hit_occurred = True

        if hit_occurred:
            self.num_hits += 1

        s1_pos = self.data.qpos[0:2] + np.array([0.0, -config.STRIKER_Y_OFFSET])
        s1_vel = self.data.qvel[0:2]
        b_pos = self.data.qpos[4:6]
        b_vel = self.data.qvel[4:6]
        b_speed = float(np.linalg.norm(b_vel))

        # ==============================================================
        # 膠着 (ボール静止・お見合い) の強制即時終了判定 (死に時間完全排除)
        # ==============================================================
        if b_speed < 0.035:
            self.stall_steps += 1
        else:
            self.stall_steps = 0

        # 約0.5秒 (15ステップ) 静止が続いた場合、膠着で即座にエピソード終了
        if not terminated and self.stall_steps >= 15:
            terminated = True
            if b_pos[1] < 0.0:
                # 自陣でボールが静止・放置された: P1の怠惰失注
                outcome = "lose_stall"
            else:
                # 敵陣でボールが静止・放置された: P2の怠惰失注 (P1の勝利)
                outcome = "win_stall"

        reward = 0.0
        decay = float(np.exp(-config.REWARD_DECAY_RATE * self.total_env_steps))

        d_ball_s1 = float(np.linalg.norm(b_pos - s1_pos))

        # ==============================================================
        # 共通のアクティブ・プレイ動機 (棒立ち・壁張り付きを構造的に排除)
        # ==============================================================
        if b_pos[1] < 0.0:
            # 【自陣ボール局面: ボール追撃・背後回り込み迎撃ドライブ】
            # 1. ボール接近リワード (近いほど強い正の勾配)
            reward += 3.5 * float(np.exp(-7.0 * d_ball_s1))

            # 2. 背後回り込みポジティブ誘導:
            # ストライカーがボールの後ろ (yがボールより下) にいる場合ボーナス
            if s1_pos[1] < b_pos[1] - 0.01:
                reward += 1.5 * max(0.0, 1.0 - abs(s1_pos[0] - b_pos[0]) / 0.1)
            else:
                # ボールより前に突っ立っている (ボールを放置して前線にいる) 場合は強烈に減点
                reward -= 0.10 * float(max(0.0, s1_pos[1] - b_pos[1]) / 0.05)

            # 3. 前方への強打プッシュ加点 (ボールに向かって突進して前方に弾く)
            if s1_vel[1] > 0.05:
                reward += 1.0 * float(s1_vel[1])

            # 4. 自陣ルーズボール放置ペナルティ
            if d_ball_s1 > 0.04:
                reward -= 0.04 * min(1.0, (d_ball_s1 - 0.04) / 0.15)
        else:
            # 【敵陣ボール局面: ホームポジション (y ≈ -0.09) リトリート守備】
            home_target = np.array([0.0, -0.09], dtype=np.float64)
            d_home = float(np.linalg.norm(s1_pos - home_target))
            reward += 1.0 * max(0.0, 1.0 - d_home / 0.15)

        # 5. 中間線突破ショット報酬 (ボールを相手コートへ強く打ち抜いた瞬間)
        is_near_center = (0.0 <= b_pos[1] <= 0.03)
        is_moving_forward = (b_vel[1] > 0.1)
        if is_near_center and is_moving_forward:
            shot_mult = config.PRETRAIN_SHOT_OVER_MIDDLE if self.mode == "pretrain" else 5.0
            reward += (abs(float(b_vel[1])) ** 2) * shot_mult * decay

        # 6. ボール接触ボーナス (触ることを常に肯定)
        if d_ball_s1 < 0.018:
            rel_speed = float(np.linalg.norm(b_vel - s1_vel))
            col_weight = config.PRETRAIN_COLLISION_BALL if self.mode == "pretrain" else config.SELFPLAY_COLLISION_BALL
            reward += col_weight * float(np.exp(-0.1 / (rel_speed + 1e-6))) * decay

        # 7. 壁際スタック・張り付きペナルティ (境界から 3cm 以内で毎ステップ減点)
        cost_wall = 0.0
        if (s1_pos[0] - self.range_x[0]) < 0.025:
            cost_wall += float(np.exp(-5.0 * (s1_pos[0] - self.range_x[0])))
        if (self.range_x[1] - s1_pos[0]) < 0.025:
            cost_wall += float(np.exp(-5.0 * (self.range_x[1] - s1_pos[0])))
        y_limit = (self.range_y1[0] - config.STRIKER_Y_OFFSET, self.range_y1[1] - config.STRIKER_Y_OFFSET)
        if (s1_pos[1] - y_limit[0]) < 0.025:
            cost_wall += float(np.exp(-5.0 * (s1_pos[1] - y_limit[0])))
        if (y_limit[1] - s1_pos[1]) < 0.025:
            cost_wall += float(np.exp(-5.0 * (y_limit[1] - s1_pos[1])))
        reward -= 0.05 * cost_wall

        if self.mode == "pretrain":
            reward += config.PRETRAIN_BALL_SPEED * b_speed * decay

            if b_speed < 0.005:
                reward += config.PRETRAIN_BALL_STATIONARY

            reward += config.PRETRAIN_TIME_PUNISHMENT

            if outcome == "win_goal":
                reward += config.PRETRAIN_GOAL_SCORED
            elif outcome == "lose_goal":
                reward += config.PRETRAIN_GOAL_CONCEDED
            elif outcome == "lose_klask":
                reward += config.PRETRAIN_PLAYER_IN_GOAL
            elif outcome == "lose_stall":
                reward -= 15.0  # 自陣放置・お見合いによる敗退
            elif outcome == "win_stall":
                reward += 10.0

        else:
            if outcome == "win_goal":
                reward += config.SELFPLAY_GOAL_SCORED
            elif outcome == "lose_goal":
                reward += config.SELFPLAY_GOAL_CONCEDED
            elif outcome == "lose_klask":
                reward += config.SELFPLAY_PLAYER_IN_GOAL
            elif outcome == "win_klask":
                reward += config.SELFPLAY_OPPONENT_IN_GOAL
            elif outcome == "lose_stall":
                reward -= 15.0  # 自陣放置・お見合いによる敗退
            elif outcome == "win_stall":
                reward += 10.0

            d_to_opp_goal = float(np.linalg.norm(b_pos - self.hole_opponent))
            reward += config.SELFPLAY_DIST_BALL_OPP_GOAL * float(np.exp(-5.0 * d_to_opp_goal)) * decay

            d_to_own_goal = float(np.linalg.norm(b_pos - self.hole_player))
            reward += config.SELFPLAY_DIST_BALL_OWN_GOAL * float(np.exp(-5.0 * d_to_own_goal)) * decay

            if b_speed < 0.005:
                reward += config.SELFPLAY_BALL_STATIONARY

            reward += config.SELFPLAY_TIME_PUNISHMENT

        truncated = False
        if not terminated and self.episode_steps >= self.max_steps:
            truncated = True
            outcome = "timeout"

        info = {
            "outcome": outcome,
            "num_hits": self.num_hits,
            "episode_steps": self.episode_steps,
        }

        obs = self._get_obs_p1()
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self.viewer is None:
            import mujoco.viewer
            if self.render_mode == "human":
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self.render_mode == "human" and self.viewer is not None:
            self.viewer.sync()
            return None
        elif self.render_mode == "rgb_array":
            renderer = mujoco.Renderer(self.model, height=480, width=640)
            renderer.update_scene(self.data)
            return renderer.render()
        return None

    def close(self) -> None:
        if self.viewer is not None:
            if hasattr(self.viewer, "close"):
                self.viewer.close()
            self.viewer = None
