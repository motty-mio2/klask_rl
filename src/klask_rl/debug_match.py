import os
import sys
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import KlaskEnv, STRIKER_Y_OFFSET
import config

model_path = "experiments/exp14_corner_escape_curriculum_3M/models/klask_ppo_model.zip"
model = PPO.load(model_path, device="cpu")

env = KlaskEnv(domain_randomization=False)
env.set_opponent_policy("heuristic")

print("--- Running 5 Detailed Match Traces ---")
for ep in range(5):
    obs, _ = env.reset(seed=2000 + ep)
    print(f"\n=== Episode {ep+1} ===")
    puck_init = env.data.qpos[4:6].copy()
    print(f"Init Puck pos: x={puck_init[0]:.3f}, y={puck_init[1]:.3f}")
    
    for step in range(150):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)
        
        puck_pos = env.data.qpos[4:6]
        puck_vel = env.data.qvel[4:6]
        s1_pos = env.data.qpos[0:2] + np.array([0.0, -STRIKER_Y_OFFSET])
        s2_pos = env.data.qpos[2:4] + np.array([0.0, STRIKER_Y_OFFSET])
        
        if step % 10 == 0 or term or trunc:
            print(f"step {step:2d}: P1=({s1_pos[0]:+.2f}, {s1_pos[1]:+.2f}), P2=({s2_pos[0]:+.2f}, {s2_pos[1]:+.2f}), Puck=({puck_pos[0]:+.2f}, {puck_pos[1]:+.2f}), Vel=({puck_vel[0]:+.2f}, {puck_vel[1]:+.2f}), Rew={reward:+.2f}")
            
        if term or trunc:
            print(f"Outcome: {info.get('outcome')} at step {step}, hits: {info.get('num_hits')}")
            break
