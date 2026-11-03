import os
import sys
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import KlaskEnv, obs_dim, X_SCALE, Y_SCALE, STRIKER_Y_OFFSET
import config

model_path = "experiments/exp16_velocity_action_scratch_3M/models/klask_ppo_model.zip"
model = PPO.load(model_path, device="cpu")

print("=== Policy Action Analysis (exp16 Delta Mode) ===")
log_std = model.policy.log_std.detach().numpy()
print("log_std:", log_std, "std:", np.exp(log_std))

def query_policy(puck_x, puck_y, s1_x, s1_y, s2_x=0.0, s2_y=0.105, puck_vx=0.0, puck_vy=0.0):
    frame = np.array([
        puck_x / X_SCALE, puck_y / Y_SCALE,
        s1_x / X_SCALE, s1_y / Y_SCALE,
        s2_x / X_SCALE, s2_y / Y_SCALE,
    ], dtype=np.float32)
    vel = np.array([puck_vx, puck_vy, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) / config.OBS_VEL_SCALE
    obs = np.concatenate([frame, frame, frame, vel])
    action, _ = model.predict(obs, deterministic=True)
    return action

# 1. 敵陣中央にボール
act = query_policy(0.0, 0.15, 0.0, -0.105)
print(f"Puck at (0, 0.15), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 2. 敵陣左にボール
act = query_policy(-0.10, 0.15, 0.0, -0.105)
print(f"Puck at (-0.10, 0.15), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 3. 敵陣右にボール
act = query_policy(0.10, 0.15, 0.0, -0.105)
print(f"Puck at (0.10, 0.15), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 4. 自陣奥にボール (0, -0.18)
act = query_policy(0.0, -0.18, 0.0, -0.105)
print(f"Puck at (0, -0.18), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 5. 自陣左奥にボール (-0.12, -0.18)
act = query_policy(-0.12, -0.18, 0.0, -0.105)
print(f"Puck at (-0.12, -0.18), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 6. 自陣中央にボール (0, -0.05)
act = query_policy(0.0, -0.05, 0.0, -0.105)
print(f"Puck at (0, -0.05), S1 at (0, -0.105) -> Action (Velocity): {act}")

# 7. S1 がすでにハーフライン近く (0, -0.02) にいるとき、敵陣ボール
act = query_policy(0.0, 0.15, 0.0, -0.02)
print(f"Puck at (0, 0.15), S1 at (0, -0.02) -> Action (Velocity): {act}")
