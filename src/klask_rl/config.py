# Configuration file for Klask RL Environment
# 実機スペック同期版: 制御 30Hz / ビジョン 60fps 速度推定 / CoreXY NEMA17 モータ

# ==========================================
# 物理シミュレーション & 制御周期 (実機現行スペック)
# ==========================================
INFERENCE_HZ = 30.0            # 制御・推論周期 30Hz (33.33ms)
CAMERA_HZ = 60.0               # カメラビジョン周期 60fps (16.67ms)
CAMERA_FRAME_DT = 1.0 / CAMERA_HZ

# 物理シミュレータのサブステップ数 (タイムステップ 約 0.001s = 1ms を維持)
PHYSICS_DT = 0.001
MUJOCO_SUBSTEPS = int(round((1.0 / INFERENCE_HZ) / PHYSICS_DT))  # 33 サブステップ

# ==========================================
# モータスペック (現行実機 CoreXY NEMA17 + TMC2209)
# ==========================================
MOTOR_MAX_VELOCITY = 0.4       # [m/s] 最大速度 (400 mm/s)
MOTOR_MAX_ACCEL = 3.0          # [m/s^2] 最大加速度 (脱調防止・実用安全スペック 3000 mm/s^2)
COLLISION_AVOIDANCE_DECEL_DIST = 0.09  # [m] 減速開始距離
COLLISION_AVOIDANCE_MIN_CLEARANCE = 0.0075 * 1.8  # [m] 最小マージン

# 1制御ステップあたりの最大移動量 (約 13.3 mm)
MAX_STEP_DELTA = MOTOR_MAX_VELOCITY / INFERENCE_HZ

# ==========================================
# 幾何パラメータ (ETH klask_params / 実機テーブル)
# ==========================================
JOINT_X_LIMIT = (-0.1511, 0.1511)
JOINT_Y1_LIMIT = (-0.0976, 0.0976)   # player: 盤面 y: -0.2026 ~ -0.0074
JOINT_Y2_LIMIT = (-0.0976, 0.0976)   # opponent: 盤面 y: +0.0074 ~ +0.2026
STRIKER_Y_OFFSET = 0.105

PLAYER_GOAL = (0.0, -0.174, 0.0)
OPPONENT_GOAL = (0.0, 0.174, 0.0)
HOLE_RADIUS = 0.018
PEG_RADIUS = 0.0075
PUCK_RADIUS = 0.0075
BALL_MASS = 0.0017             # 1.7g
MAX_BALL_VEL = 5.0             # [m/s]

# エピソード制限時間 (秒) (30Hz x 5.0s = 150 steps)
EPISODE_TIME_LIMIT = 5.0
MAX_EPISODE_STEPS = int(EPISODE_TIME_LIMIT * INFERENCE_HZ)

# ==========================================
# リセット設定 (初期配置)
# ==========================================
BALL_RESET_X = (-0.15, 0.15)
BALL_RESET_Y = (-0.10, 0.10)
PEG1_RESET_X = (-0.10, 0.10)
PEG1_RESET_Y = (-0.035, 0.075) # 盤面 y: -0.140 ~ -0.030
PEG2_RESET_X = (-0.10, 0.10)
PEG2_RESET_Y = (-0.075, 0.035) # 盤面 y: +0.030 ~ +0.140

# ==========================================
# 観測空間 (ETH 20次元相対幾何観測)
# ==========================================
OBS_DIM = 20

# 実機ノイズ・ロスト耐性 (相手カメラ座標の揺らぎ・一時的欠落)
ENABLE_REAL_SENSOR_NOISE = True
OPPONENT_POS_NOISE_STD = 0.005  # [m] 相手位置のビジョンノイズ (5mm)
OPPONENT_DROP_PROB = 0.05       # 相手検出の一時的欠落・前フレーム保持確率 (5%)

# ==========================================
# 報酬設定 (健全なスケール: Value Loss 爆発を完全防止)
# ==========================================
# Stage 1: Pretraining (打球・前衛シュート獲得)
PRETRAIN_PROXIMITY_BALL = 2.0
PRETRAIN_SHOT_OVER_MIDDLE = 5.0
PRETRAIN_COLLISION_BALL = 3.0
PRETRAIN_BALL_SPEED = 1.0
PRETRAIN_BALL_STATIONARY = -0.05
PRETRAIN_GOAL_SCORED = 10.0
PRETRAIN_GOAL_CONCEDED = -5.0
PRETRAIN_PLAYER_IN_GOAL = -5.0
PRETRAIN_TIME_PUNISHMENT = -0.01
PRETRAIN_BALL_IN_OWN_HALF = 0.001

# Stage 2: Self-Play (対戦・ゴール奪取・防衛)
SELFPLAY_GOAL_SCORED = 15.0
SELFPLAY_GOAL_CONCEDED = -10.0
SELFPLAY_PLAYER_IN_GOAL = -10.0
SELFPLAY_OPPONENT_IN_GOAL = 10.0
SELFPLAY_DIST_BALL_OPP_GOAL = 2.0
SELFPLAY_DIST_BALL_OWN_GOAL = -2.0
SELFPLAY_BALL_STATIONARY = -0.1
SELFPLAY_COLLISION_BALL = 1.5
SELFPLAY_CLOSE_TO_BOUNDARIES = -0.05
SELFPLAY_TIME_PUNISHMENT = -0.01

REWARD_DECAY_RATE = 1.0e-7

# ==========================================
# PPO ハイパーパラメータ
# ==========================================
NUM_ENVS = 8
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
NET_ARCH = [256, 128, 64]
ACTIVATION_FN = "elu"
ENT_COEF = 0.01
CLIP_RANGE = 0.2
N_STEPS = 256
BATCH_SIZE = 512
N_EPOCHS = 8
MAX_GRAD_NORM = 0.4

OPPONENT_UPDATE_STEPS = 20_000
OPPONENT_PROB_LATEST = 0.25
OPPONENT_PROB_PAST = 0.20
OPPONENT_PROB_HEURISTIC = 0.55

SAVE_CHECKPOINT_STEPS = 100_000
