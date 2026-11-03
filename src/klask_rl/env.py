import os
from collections import deque
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco  # type: ignore
import numpy as np
import torch as th
from gymnasium import spaces

import config
from utils import HeuristicPolicy, MotorFilter, load_klask_model

# 1フレームあたりの観測量: [puck_x, puck_y, own_x, own_y, opp_x, opp_y]
FRAME_DIM = 6
X_SCALE = 0.16
Y_SCALE = 0.21
STRIKER_Y_OFFSET = 0.105  # ジョイント原点 → 盤面座標 (P1: -0.105, P2: +0.105)


def obs_dim(num_history: int = config.NUM_HISTORY_FRAMES) -> int:
    """観測ベクトルの次元数 = 位置履歴 (6 × 履歴数) + 最新速度 (6)"""
    return FRAME_DIM * num_history + FRAME_DIM


class KlaskEnv(gym.Env[np.ndarray, np.ndarray]):
    """Klask 環境: カメラ30Hz、CoreXYモータ制限、過去履歴スタック、ドメインランダマイゼーション対応版

    観測 (自分視点、P2 は点対称に反転):
        [frame_t, frame_{t-1}, ..., frame_{t-N+1}, vel_t]
        frame = [puck_x, puck_y, own_x, own_y, opp_x, opp_y] (位置 / (0.16, 0.21))
        vel   = 上記の (frame_t - frame_{t-1}) から求めた速度 [m/s] / OBS_VEL_SCALE
    """

    def __init__(self, render_mode: str | None = None, domain_randomization: bool | None = None) -> None:
        super().__init__()
        # サブプロセスごとに torch がCPUを奪い合わないようにする (相手ポリシー推論用)
        th.set_num_threads(1)

        # config からパラメータを取得
        self.num_history = config.NUM_HISTORY_FRAMES
        self.inference_hz = config.INFERENCE_HZ
        self.num_substeps = config.MUJOCO_SUBSTEPS
        self.enable_dr = config.ENABLE_DR if domain_randomization is None else domain_randomization

        self.metadata: dict[str, Any] = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(self.inference_hz),
        }

        self.model = load_klask_model()

        # 30Hzなどの推論周期に合わせるため、物理演算タイムステップを自動調整
        self.model.opt.timestep = (1.0 / self.inference_hz) / self.num_substeps
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer: Any = None
        self.opponent_policy: Any = None
        self._opponent_key: tuple[str, float] | None = None

        self.range_x = np.array([-0.1511, 0.1511])
        self.range_y = np.array([-0.0976, 0.0976])
        self.min_striker_pos = np.array([self.range_x[0], self.range_y[0]], dtype=np.float64)
        self.max_striker_pos = np.array([self.range_x[1], self.range_y[1]], dtype=np.float64)
        # 修正: XMLの実際の座標 (pos="0 +/-0.174 0.001") に合わせる
        self.hole_p1 = np.array([0, -0.174])
        self.hole_p2 = np.array([0, 0.174])
        self.hole_radius = 0.018
        self.striker_radius = 0.0074
        self.puck_radius = 0.0075
        self.contact_dist = self.striker_radius + self.puck_radius + 0.0015
        # ゴール入球判定の有効半径 (ボールの中心が穴の縁にかかれば吸い込まれて落ちる)
        self.goal_threshold = self.hole_radius + self.puck_radius * 0.6  # 約 0.0225m

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(obs_dim(self.num_history),), dtype=np.float32
        )

        self.prev_action = np.zeros(2)

        # カメラ観測の履歴 (盤面座標 [puck(2), s1(2), s2(2)]、ノイズ・遅延適用済み)
        self.max_obs_latency = max(config.DR_OBS_LATENCY)
        self.true_hist: deque[np.ndarray] = deque(maxlen=self.max_obs_latency + 1)
        self.cam_hist: deque[np.ndarray] = deque(maxlen=self.num_history + 1)

        # 遅延バッファ (アクションの履歴を保持)
        self.action_buffer_p1: deque[np.ndarray] = deque(maxlen=10)
        self.action_buffer_p2: deque[np.ndarray] = deque(maxlen=10)
        self.latency_steps_p1 = 0
        self.latency_steps_p2 = 0
        self.obs_latency = 0
        self.obs_noise_std = 0.0
        self.action_noise_std = 0.0

        # モータフィルタ (物理ステップごとに適用)
        dt = self.model.opt.timestep
        self.motor_filters = [
            MotorFilter(0.0, config.MOTOR_MAX_VELOCITY, config.MOTOR_MAX_ACCEL, dt) for _ in range(4)
        ]  # [p1_x, p1_y, p2_x, p2_y]

        # XML内の各種 ID 検索と初期物理パラメータのバックアップ
        def gid(name: str) -> int:
            return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))

        def bid(name: str) -> int:
            return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))

        self.puck_geom_id = gid("puck_geom")
        self.s1_geom_id = gid("striker_geom")
        self.s2_geom_id = gid("striker_opp_geom")
        self.wall_geom_ids = [gid(n) for n in ("wall_left", "wall_right", "wall_top", "wall_bottom")]
        self.bounce_geom_ids = [self.puck_geom_id, self.s1_geom_id, self.s2_geom_id, *self.wall_geom_ids]

        self.puck_body_id = bid("puck")
        self.s1_body_id = bid("striker")
        self.s2_body_id = bid("striker_opp")

        self.init_geom_friction = self.model.geom_friction.copy()
        self.init_geom_solref = self.model.geom_solref.copy()
        self.init_body_mass = self.model.body_mass.copy()
        self.init_body_inertia = self.model.body_inertia.copy()
        self.init_dof_damping = self.model.dof_damping.copy()
        self.init_gainprm = self.model.actuator_gainprm.copy()
        self.init_biasprm = self.model.actuator_biasprm.copy()
        self.init_gravity = self.model.opt.gravity.copy()

        # 報酬設計用の状態変数
        self.in_contact = False
        self.hit_cooldown = 0
        self.num_hits = 0
        self.stall_steps = 0  # ボール静止ステップ数のカウント (膠着排除用)

    # ------------------------------------------------------------------
    # 観測
    # ------------------------------------------------------------------
    def _true_state(self) -> np.ndarray:
        """盤面座標の真値 [puck_x, puck_y, s1_x, s1_y, s2_x, s2_y]"""
        p = self.data.qpos[4:6]
        s1 = self.data.qpos[0:2] + np.array([0.0, -STRIKER_Y_OFFSET])
        s2 = self.data.qpos[2:4] + np.array([0.0, STRIKER_Y_OFFSET])
        return np.concatenate([p, s1, s2]).astype(np.float64)

    def _capture_camera_frame(self, reset: bool = False) -> None:
        """カメラ1フレーム分の観測を記録 (遅延・ノイズ・フレーム欠落を模擬)"""
        self.true_hist.append(self._true_state())
        if reset:
            self.true_hist.clear()
            for _ in range(self.true_hist.maxlen or 1):
                self.true_hist.append(self._true_state())
        if not reset and len(self.cam_hist) > 0 and self.enable_dr and self.np_random.random() < config.DR_OBS_DROP_PROB:
            frame = self.cam_hist[-1].copy()
        else:
            idx = -1 - min(self.obs_latency, len(self.true_hist) - 1)
            frame = self.true_hist[idx].copy()
            if self.obs_noise_std > 0.0:
                frame += self.np_random.normal(0.0, self.obs_noise_std, size=frame.shape)
        if reset:
            self.cam_hist.clear()
            for _ in range(self.cam_hist.maxlen or 1):
                self.cam_hist.append(frame.copy())
        else:
            self.cam_hist.append(frame)

    @staticmethod
    def _to_player_frame(world: np.ndarray, player: int) -> np.ndarray:
        """盤面座標の [puck, s1, s2] を、各プレイヤー視点の [puck, own, opp] に変換"""
        if player == 1:
            v = world
        else:
            v = -np.concatenate([world[0:2], world[4:6], world[2:4]])
        return v

    def _get_obs(self, player: int) -> np.ndarray:
        frames = list(self.cam_hist)[::-1]  # 新しい順
        scale = np.array([X_SCALE, Y_SCALE] * 3)
        pos = [self._to_player_frame(f, player) / scale for f in frames[: self.num_history]]
        vel = (self._to_player_frame(frames[0], player) - self._to_player_frame(frames[1], player)) * self.inference_hz
        vel = np.clip(vel / config.OBS_VEL_SCALE, -5.0, 5.0)
        return np.concatenate([*pos, vel]).astype(np.float32)

    def _get_obs_p1(self) -> np.ndarray:
        return self._get_obs(1)

    def _get_obs_p2(self) -> np.ndarray:
        return self._get_obs(2)

    # ------------------------------------------------------------------
    # ドメインランダマイゼーション
    # ------------------------------------------------------------------
    def _restore_defaults(self) -> None:
        self.model.geom_friction[:] = self.init_geom_friction
        self.model.geom_solref[:] = self.init_geom_solref
        self.model.body_mass[:] = self.init_body_mass
        self.model.body_inertia[:] = self.init_body_inertia
        self.model.dof_damping[:] = self.init_dof_damping
        self.model.actuator_gainprm[:] = self.init_gainprm
        self.model.actuator_biasprm[:] = self.init_biasprm
        self.model.opt.gravity[:] = self.init_gravity
        for f in self.motor_filters:
            f.max_vel = config.MOTOR_MAX_VELOCITY
            f.max_acc = config.MOTOR_MAX_ACCEL
        self.latency_steps_p1 = 0
        self.latency_steps_p2 = 0
        self.obs_latency = 0
        self.obs_noise_std = 0.0
        self.action_noise_std = 0.0

    def _apply_domain_randomization(self) -> None:
        rng = self.np_random
        m = self.model

        # 1. 摩擦 (床・壁の摩擦は小さく設定してあるので、max則でパック側の値が効く)
        m.geom_friction[self.puck_geom_id, 0] = rng.uniform(*config.DR_PUCK_FRICTION)
        m.geom_friction[self.puck_geom_id, 2] = rng.uniform(*config.DR_PUCK_ROLL_FRICTION)
        striker_fric = rng.uniform(*config.DR_STRIKER_FRICTION)
        m.geom_friction[self.s1_geom_id, 0] = striker_fric
        m.geom_friction[self.s2_geom_id, 0] = striker_fric

        # 2. 質量と慣性モーメント
        for body_id, rng_range in (
            (self.puck_body_id, config.DR_PUCK_MASS),
            (self.s1_body_id, config.DR_STRIKER_MASS),
            (self.s2_body_id, config.DR_STRIKER_MASS),
        ):
            mass = rng.uniform(*rng_range)
            m.body_mass[body_id] = mass
            m.body_inertia[body_id] = self.init_body_inertia[body_id] * (mass / self.init_body_mass[body_id])

        # 3. 反発 (壁・ストライカー・パックの solref 減衰比)
        dampratio = rng.uniform(*config.DR_RESTITUTION_DAMPRATIO)
        for g in self.bounce_geom_ids:
            m.geom_solref[g, 1] = dampratio

        # 4. パックの並進粘性抵抗 (free joint の並進3自由度)
        m.dof_damping[4:7] = rng.uniform(*config.DR_PUCK_DAMPING)

        # 5. ストライカー追従系 (アクチュエータゲイン・ジョイント粘性)。プレイヤーごとに独立
        for player in range(2):
            kp = rng.uniform(*config.DR_STRIKER_KP)
            damping = rng.uniform(*config.DR_STRIKER_DAMPING)
            for a in (2 * player, 2 * player + 1):
                m.actuator_gainprm[a, 0] = kp
                m.actuator_biasprm[a, 1] = -kp
                m.dof_damping[a] = damping

        # 6. 盤面の傾き
        tilt = np.deg2rad(rng.uniform(-config.DR_TABLE_TILT_DEG, config.DR_TABLE_TILT_DEG, size=2))
        g = float(np.linalg.norm(self.init_gravity))
        m.opt.gravity[:] = [g * np.sin(tilt[0]), g * np.sin(tilt[1]), -g * np.cos(tilt[0]) * np.cos(tilt[1])]

        # 7. モータ限界 (軸ごと・プレイヤーごとに独立)
        for f in self.motor_filters:
            f.max_vel = rng.uniform(*config.DR_MOTOR_MAX_VELOCITY)
            f.max_acc = rng.uniform(*config.DR_MOTOR_MAX_ACCEL)

        # 8. 制御遅延・観測遅延・ノイズ
        lo, hi = config.DR_CONTROL_LATENCY
        self.latency_steps_p1 = int(rng.integers(lo, hi + 1))
        self.latency_steps_p2 = int(rng.integers(lo, hi + 1))
        lo, hi = config.DR_OBS_LATENCY
        self.obs_latency = int(rng.integers(lo, hi + 1))
        self.obs_noise_std = float(rng.uniform(*config.DR_OBS_NOISE_STD))
        self.action_noise_std = float(rng.uniform(*config.DR_ACTION_NOISE_STD))

    # ------------------------------------------------------------------
    # リセット
    # ------------------------------------------------------------------
    def _sample_striker_qpos(self, hole: np.ndarray, y_offset: float) -> np.ndarray:
        for _ in range(100):
            q = np.array([
                self.np_random.uniform(*self.range_x) * 0.9,
                self.np_random.uniform(*self.range_y) * 0.9,
            ])
            if np.linalg.norm(q + np.array([0.0, y_offset]) - hole) > 0.045:
                return q
        return np.zeros(2)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # ドメインランダマイゼーションの適用 (物理パラメータを先に決める)
        self._restore_defaults()
        if self.enable_dr:
            self._apply_domain_randomization()

        # ストライカーの初期位置
        if config.RESET_RANDOM_STRIKER:
            self.data.qpos[0:2] = self._sample_striker_qpos(self.hole_p1, -STRIKER_Y_OFFSET)
            self.data.qpos[2:4] = self._sample_striker_qpos(self.hole_p2, STRIKER_Y_OFFSET)
        s1 = self.data.qpos[0:2] + np.array([0.0, -STRIKER_Y_OFFSET])
        s2 = self.data.qpos[2:4] + np.array([0.0, STRIKER_Y_OFFSET])

        # パックの初期位置
        use_corner_drill = getattr(config, "CURRICULUM_CORNER_DRILL", False) and self.np_random.random() < getattr(config, "CORNER_DRILL_PROB", 0.6)
        side = 1.0 if self.np_random.random() < 0.5 else -1.0

        if use_corner_drill:
            # 【コーナー脱出カリキュラム】自陣コーナー・壁際スタック局面から開始
            corner_x = side * self.np_random.uniform(0.08, 0.135)
            corner_y = self.np_random.uniform(-0.19, -0.14)
            puck = np.array([corner_x, corner_y])
            # 止まりかけ〜低速 (0.05〜0.2 m/s)
            drill_angle = self.np_random.uniform(-np.pi, np.pi)
            drill_speed = self.np_random.uniform(0.02, 0.15)
            serve_vel = drill_speed * np.array([np.cos(drill_angle), np.sin(drill_angle)])
            # P1ストライカーはボールの前方・中央寄りに配置 (回り込んで前へ出す課題を与える)
            self.data.qpos[0] = np.clip(corner_x * 0.4 + self.np_random.uniform(-0.03, 0.03), -self.range_x[1], self.range_x[1])
            self.data.qpos[1] = np.clip(-0.08 + self.np_random.uniform(-0.03, 0.03) + STRIKER_Y_OFFSET, -self.range_y[1], self.range_y[1])
        else:
            # 公式サーブ方式: 常に動いている状態からゲームを開始
            # 50% は P1 サーブ (自陣コーナーから相手陣地へ向けて打ち出し)
            # 50% は P2 サーブ (相手陣コーナーから自陣へ向けて打ち出し)
            is_p1_serve = self.np_random.random() < 0.5
            corner_x = side * self.np_random.uniform(0.08, 0.13)

            if is_p1_serve:
                # P1 コーナーサーブ
                puck = np.array([corner_x, -0.16])
                serve_angle = self.np_random.uniform(np.pi * 0.25, np.pi * 0.75)  # 相手コート方向
                serve_speed = self.np_random.uniform(0.3, 0.6)
                serve_vel = serve_speed * np.array([np.cos(serve_angle), np.sin(serve_angle)])
            else:
                # P2 コーナーサーブ (P1視点では奥から手前に飛んでくる)
                puck = np.array([corner_x, 0.16])
                serve_angle = self.np_random.uniform(-np.pi * 0.75, -np.pi * 0.25)  # 自コート方向
                serve_speed = self.np_random.uniform(0.3, 0.6)
                serve_vel = serve_speed * np.array([np.cos(serve_angle), np.sin(serve_angle)])

        self.data.qpos[4:7] = [puck[0], puck[1], self.puck_radius]
        self.data.qpos[7:11] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[4:6] = serve_vel

        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(2)

        # 指令位置 (ref) の初期化: 初期物理位置に合わせる
        self.ref_p1 = self.data.qpos[0:2].copy()
        self.ref_p2 = self.data.qpos[2:4].copy()

        # モータフィルタのリセット・指令位置も初期物理位置に揃えておく
        for i, f in enumerate(self.motor_filters):
            f.reset(float(self.data.qpos[i]))
            self.data.ctrl[i] = self.data.qpos[i]

        # 遅延バッファの初期化 (deltaモードなら速度0、絶対位置モードなら初期位置)
        if getattr(config, "ACTION_MODE", "absolute") == "delta":
            init_a1 = np.zeros(2, dtype=np.float64)
            init_a2 = np.zeros(2, dtype=np.float64)
        else:
            init_a1 = self._ref_to_action(self.data.qpos[0:2])
            init_a2 = self._ref_to_action(-self.data.qpos[2:4])

        self.action_buffer_p1.clear()
        self.action_buffer_p2.clear()
        for _ in range(self.action_buffer_p1.maxlen or 1):
            self.action_buffer_p1.append(init_a1.copy())
            self.action_buffer_p2.append(init_a2.copy())

        # 観測履歴の初期化
        self._capture_camera_frame(reset=True)

        # 報酬設計用状態変数のリセット
        self.in_contact = False
        self.hit_cooldown = 0
        self.num_hits = 0
        self.stall_steps = 0
        self.prev_puck_y = float(puck[1])
        self.puck_was_in_corner = bool(abs(puck[0]) > 0.07 and puck[1] < -0.13)

        return self._get_obs_p1(), {}

    # ------------------------------------------------------------------
    # ステップ
    # ------------------------------------------------------------------
    def _action_to_ref(self, action: np.ndarray) -> np.ndarray:
        return np.array([action[0] * self.range_x[1], action[1] * self.range_y[1]])

    def _ref_to_action(self, ref: np.ndarray) -> np.ndarray:
        return np.array([ref[0] / self.range_x[1], ref[1] / self.range_y[1]])

    def _noisy(self, action: np.ndarray) -> np.ndarray:
        if self.action_noise_std > 0.0:
            action = action + self.np_random.normal(0.0, self.action_noise_std, size=2)
        return np.clip(action, -1.0, 1.0)

    def _potential(self, state: np.ndarray) -> float:
        """ポテンシャル関数 Φ(s) (P1視点) - ETH Zurich Klask AI 幾何アライメント導入版"""
        puck, s1 = state[0:2], state[2:4]
        # 1. パックを相手陣地へ進める基本ポテンシャル
        phi = config.SHAPING_PUCK_PROGRESS * float(puck[1] / Y_SCALE)

        # 相手ゴール穴への詰めポテンシャル (8cm以内でゴール決定力を強烈に促進)
        dist_to_opp_hole = float(np.linalg.norm(puck - self.hole_p2))
        if dist_to_opp_hole < 0.08:
            phi += 2.0 * (1.0 - dist_to_opp_hole / 0.08)

        if puck[1] < 0.0:
            # 【自陣ボール時: ETH シュートライン・アライメント】
            # パックから相手ゴールへの方向ベクトル
            to_opp_goal = self.hole_p2 - puck
            opp_goal_dist = float(np.linalg.norm(to_opp_goal)) + 1e-6
            dir_to_opp_goal = to_opp_goal / opp_goal_dist

            # ストライカーからパックへの方向ベクトル
            to_puck = puck - s1
            puck_dist = float(np.linalg.norm(to_puck)) + 1e-6
            dir_to_puck = to_puck / puck_dist

            # 射線アライメント: cos(θ) = dir_to_puck · dir_to_opp_goal
            # 1.0 = ゴール、パック、ストライカーが一直線に並び、ゴール方向へ打てる理想体勢
            alignment = float(np.dot(dir_to_puck, dir_to_opp_goal))

            # 距離接近ポテンシャル (近いほど急峻に高くなる非線形シェーピング: 空振り後の再アタックを強力に誘導)
            dist_clamped = min(puck_dist, 0.3)
            approach = (1.0 - dist_clamped / 0.3) ** 1.5

            # ボールの背後 (自陣側: s1[1] < puck[1] - 0.015) に回り込んでいる場合は回り込みボーナス
            # ボールの正面や奥から突っ込まず、背後から前方へ打ち出す姿勢を強力に誘導
            behind_bonus = 0.5 if s1[1] < puck[1] - 0.015 else 0.0

            # ボールの後ろ (自陣側) からゴールを狙っている時はさらにアライメント報酬を付与
            if alignment > 0.0:
                phi += config.SHAPING_APPROACH * (approach * (1.0 + 0.8 * alignment)) + behind_bonus
            else:
                phi += config.SHAPING_APPROACH * (approach * 0.7) + behind_bonus

        else:
            # 【敵陣ボール時: ホームポジション・リトリート & ディフェンス・シャドウライン】
            # 打った後にその場に止まるのを防ぎ、自陣ホームポジション (Y ≈ -0.09) へサッと後退して構える
            puck_to_own_goal = self.hole_p1 - puck
            own_line_dist = float(np.linalg.norm(puck_to_own_goal)) + 1e-6
            dir_line = puck_to_own_goal / own_line_dist

            # 自ゴール (0, -0.174) から前方 8.5cm (Y ≈ -0.089)。穴から十分離れて安全かつ広角にシュートコースをブロック
            ideal_def_pos = self.hole_p1 - dir_line * 0.085
            ideal_def_pos[0] = np.clip(ideal_def_pos[0], -0.10, 0.10)
            ideal_def_pos[1] = np.clip(ideal_def_pos[1], -0.11, -0.07)

            def_dist = float(np.linalg.norm(s1 - ideal_def_pos))
            def_score = max(0.0, 1.0 - def_dist / 0.15)
            # 引力を 2.5 に強化 (自陣アタックと同等の力で即座にホームへ引き戻す)
            phi += getattr(config, "SHAPING_DEFENSE", 2.5) * def_score

        return float(phi)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # アクションを遅延バッファに保存し、遅延されたアクションを取得
        self.action_buffer_p1.append(action.copy())
        eff_action_p1 = self._noisy(self.action_buffer_p1[-1 - self.latency_steps_p1])

        # 相手アクション（P2目標位置・速度）
        if self.opponent_policy is not None:
            act_p2, _ = self.opponent_policy.predict(self._get_obs_p2(), deterministic=True)
            self.action_buffer_p2.append(np.clip(np.asarray(act_p2, dtype=np.float64), -1.0, 1.0))
        else:
            self.action_buffer_p2.append(self.action_buffer_p2[-1].copy())
        eff_action_p2 = self._noisy(self.action_buffer_p2[-1 - self.latency_steps_p2])

        if getattr(config, "ACTION_MODE", "absolute") == "delta":
            # 相対速度・変位モード: action in [-1, 1] で指令位置を更新
            max_d = getattr(config, "MAX_STEP_DELTA", 0.01333)
            delta_p1 = eff_action_p1 * max_d
            self.ref_p1 = np.clip(self.ref_p1 + delta_p1, self.min_striker_pos, self.max_striker_pos)

            # P2は座標反転して制御 (P2から見て前進 = 盤面マイナス方向)
            delta_p2 = -eff_action_p2 * max_d
            self.ref_p2 = np.clip(self.ref_p2 + delta_p2, self.min_striker_pos, self.max_striker_pos)

            refs = [self.ref_p1[0], self.ref_p1[1], self.ref_p2[0], self.ref_p2[1]]
        else:
            # 旧・絶対位置モード
            ref_p1 = self._action_to_ref(eff_action_p1)
            ref_p2 = -self._action_to_ref(eff_action_p2)
            refs = [ref_p1[0], ref_p1[1], ref_p2[0], ref_p2[1]]

        state_before = self._true_state()
        puck_vel_before = self.data.qvel[4:6].copy()

        reward = 0.0
        terminated = False
        outcome: str | None = None
        contact_started = False

        # 指定されたサブステップ数だけシミュレーションを進める
        for _ in range(self.num_substeps):
            # モータの速度・加速度制限を適用して指令値を更新
            for i, f in enumerate(self.motor_filters):
                self.data.ctrl[i] = f.update(refs[i])

            mujoco.mj_step(self.model, self.data)
            st = self._true_state()
            p_pos, s1_pos, s2_pos = st[0:2], st[2:4], st[4:6]

            # --- ゴール・自滅判定 (物理入球判定) ---
            if np.linalg.norm(p_pos - self.hole_p2) < self.goal_threshold:
                reward += config.REWARD_GOAL
                outcome = "win_goal"
            elif np.linalg.norm(p_pos - self.hole_p1) < self.goal_threshold:
                reward += config.REWARD_CONCEDE
                outcome = "lose_goal"
            elif np.linalg.norm(s1_pos - self.hole_p1) < self.hole_radius:
                reward += config.REWARD_OWN_KLASK
                outcome = "lose_klask"
            elif np.linalg.norm(s2_pos - self.hole_p2) < self.hole_radius:
                reward += config.REWARD_OPP_KLASK
                outcome = "win_klask"
            if outcome is not None:
                terminated = True
                break

            contact = bool(np.linalg.norm(s1_pos - p_pos) < self.contact_dist)
            if contact and not self.in_contact:
                contact_started = True
            self.in_contact = contact

        state_after = self._true_state()

        # --- ポテンシャルベースのシェーピング (終端状態の Φ は 0) ---
        phi_before = self._potential(state_before)
        phi_after = 0.0 if terminated else self._potential(state_after)
        reward += config.GAMMA * phi_after - phi_before

        # 1. 守備位置ペナルティ (ボールに抜かれて前線で棒立ちするのを防止)
        # ボールが自陣前方 (-0.12 <= puck_y < 0) にあり、ストライカーがボールより前 (相手側) にいる場合はペナルティ
        # ※最深部 (-0.20〜-0.12) や ボール近傍 (8cm以内) は空振り直後のもみ合い・再アタックエリアのためペナルティ免除
        d_puck_s1 = float(np.linalg.norm(s1_pos - p_pos))
        if -0.12 <= p_pos[1] < 0.0 and s1_pos[1] > p_pos[1] and d_puck_s1 > 0.08:
            reward -= 0.03 * float((s1_pos[1] - p_pos[1]) / 0.1)

        # 敵陣ボール時の前線居座り・棒立ちペナルティ (打った後にホームへ戻らずハーフラインに居座るのを防止)
        if p_pos[1] > 0.03 and s1_pos[1] > -0.04:
            reward -= 0.015 * float((s1_pos[1] - (-0.04)) / 0.04)

        # 2. 自陣ルーズボール追撃ペナルティ:
        # 自陣にボールがあり、ボール速度が遅い (v < 0.15m/s) のにボールから離れている場合は毎ステップペナルティ (フラフラ見ているのを根絶)
        p_speed = float(np.linalg.norm(self.data.qvel[4:6]))
        if p_pos[1] < 0.0 and p_speed < 0.15:
            if d_puck_s1 > 0.045:
                reward -= 0.02 * min(1.0, (d_puck_s1 - 0.045) / 0.15)

        # 3. クリア報酬: 自陣にあったボールを相手コートへ打ち返したボーナス
        if getattr(config, "REWARD_CLEAR", 0.0) > 0.0:
            if self.prev_puck_y < 0.0 and p_pos[1] >= 0.0:
                reward += config.REWARD_CLEAR

        self.prev_puck_y = float(p_pos[1])

        # 4. コーナー脱出ボーナス: コーナー・奥壁際から中央・前方へボールを救出したボーナス
        now_in_corner = bool(abs(p_pos[0]) > 0.07 and p_pos[1] < -0.13)
        if getattr(config, "REWARD_CORNER_ESCAPE", 0.0) > 0.0:
            if self.puck_was_in_corner and (p_pos[1] > -0.09 or abs(p_pos[0]) < 0.05):
                reward += config.REWARD_CORNER_ESCAPE
                self.puck_was_in_corner = False
        else:
            self.puck_was_in_corner = now_in_corner

        # 5. ヒット報酬: 接触開始時 (触ることは100%肯定・前へ弾けば大加点)
        if self.hit_cooldown > 0:
            self.hit_cooldown -= 1
        if contact_started and self.hit_cooldown == 0:
            to_goal = self.hole_p2 - p_pos
            to_goal /= np.linalg.norm(to_goal) + 1e-6
            dv = float(np.dot(self.data.qvel[4:6] - puck_vel_before, to_goal))

            # 触るだけで無条件 +1.5 の基本ボーナス (触覚恐怖症を完全に払拭)
            # さらにゴール方向への初速増分 dv に応じて最大 +3.5 加点 (合計最大 5.0)
            base_hit = 1.5
            extra_hit = min(max(0.0, dv) * config.REWARD_HIT, max(0.0, config.REWARD_HIT_MAX - base_hit))
            reward += base_hit + extra_hit

            self.hit_cooldown = config.HIT_COOLDOWN_STEPS
            self.num_hits += 1

        # 3. ボールが自陣にある時の放置ペナルティ (自陣奥ほど強い)
        if p_pos[1] < 0.0:
            reward -= config.PENALTY_PUCK_IN_OWN_HALF * float(-p_pos[1] / Y_SCALE)

        # 4. 自ゴール周辺にいることへのソフトペナルティ (自陣最深部 Y < -0.14 かつ 穴に近い時のみ)
        if s1_pos[1] < -0.14:
            d_hole = float(np.linalg.norm(s1_pos - self.hole_p1))
            if d_hole < config.NEAR_OWN_HOLE_RADIUS:
                reward -= config.PENALTY_NEAR_OWN_HOLE * (1.0 - d_hole / config.NEAR_OWN_HOLE_RADIUS)

        # 5. タイムペナルティ・行動の急変抑制
        reward -= config.PENALTY_TIME
        reward -= config.PENALTY_ACTION_SMOOTH * float(np.linalg.norm(action - self.prev_action))

        self.prev_action = action.copy()

        # 観測履歴の更新
        self._capture_camera_frame()
        obs = self._get_obs_p1()

        # ボール静止判定 (1.0秒間ボールが止まったままなら即座にエピソード終了して次へ)
        p_speed = float(np.linalg.norm(self.data.qvel[4:6]))
        if p_speed < 0.03:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        is_stalled = self.stall_steps >= 30

        truncated = (not terminated) and (self.data.time > config.EPISODE_TIME_LIMIT or is_stalled)
        if truncated:
            if is_stalled:
                # コーナー最深部 (物理的にストライカーが回り込めない壁際) での静止は不可抗力デッドボール
                is_corner = (abs(p_pos[0]) > 0.125 and abs(p_pos[1]) > 0.165)
                # 自陣オープンフィールドでボールを放置して静止させた場合のみ試合放棄ペナルティ
                if p_pos[1] < 0.0 and (not is_corner) and getattr(config, "PENALTY_STALLED_OWN", 0.0) > 0.0:
                    reward -= config.PENALTY_STALLED_OWN
            elif getattr(config, "PENALTY_TIMEOUT", 0.0) > 0.0:
                reward -= config.PENALTY_TIMEOUT

        info: dict[str, Any] = {}
        if terminated or truncated:
            if outcome is not None:
                info["outcome"] = outcome
            elif is_stalled:
                info["outcome"] = "stalled"
            else:
                info["outcome"] = "timeout"
            info["num_hits"] = self.num_hits
            info["is_success"] = info["outcome"].startswith("win")
        return obs, float(reward), terminated, truncated, info

    def render(self) -> None:
        pass

    # ------------------------------------------------------------------
    # セルフプレイ
    # ------------------------------------------------------------------
    def set_opponent_policy(self, policy: Any) -> None:
        """練習相手を設定する。

        policy:
            - None: 動かない相手
            - "heuristic": ルールベースの相手
            - str (パス): SB3 の PPO モデル (.zip) を読み込む (同一ファイルならキャッシュを再利用)
            - それ以外: `predict(obs, deterministic)` を持つオブジェクト
        """
        if isinstance(policy, str):
            if policy == "heuristic":
                self.opponent_policy = HeuristicPolicy(self.np_random)
                self._opponent_key = None
                return
            from stable_baselines3 import PPO

            zip_path = policy if policy.endswith(".zip") else policy + ".zip"
            key = (zip_path, os.path.getmtime(zip_path))
            if key != self._opponent_key:
                self.opponent_policy = PPO.load(zip_path, device="cpu")
                self._opponent_key = key
        else:
            self.opponent_policy = policy
            self._opponent_key = None
