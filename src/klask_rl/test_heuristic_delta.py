import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import KlaskEnv, STRIKER_Y_OFFSET
from utils import HeuristicPolicy
import config

env = KlaskEnv(domain_randomization=False)
p1_policy = HeuristicPolicy()
p2_policy = HeuristicPolicy()

print("--- Testing Heuristic vs Heuristic with Delta Action ---")
for ep in range(3):
    obs_p1, _ = env.reset(seed=100 + ep)
    env.set_opponent_policy(p2_policy)
    
    hits = 0
    for step in range(60):
        # P1 policy
        act_p1, _ = p1_policy.predict(obs_p1, deterministic=True)
        obs_p1, reward, term, trunc, info = env.step(act_p1)
        
        st = env._true_state()
        puck = st[0:2]
        s1 = st[2:4]
        s2 = st[4:6]
        
        if step % 10 == 0 or term or trunc:
            print(f"step {step:2d}: P1=({s1[0]:+.3f}, {s1[1]:+.3f}), Puck=({puck[0]:+.3f}, {puck[1]:+.3f}), ActP1=({act_p1[0]:+.2f}, {act_p1[1]:+.2f}), Rew={reward:+.2f}")
        if term or trunc:
            print(f"Episode {ep+1} ended: outcome={info.get('outcome')}, hits={info.get('num_hits')}")
            break
