import os
from pathlib import Path

import imageio
import mujoco  # type: ignore
import numpy as np
from stable_baselines3 import PPO

from klask_rl import config
from klask_rl.env import KlaskEnv
from klask_rl.utils import get_device


def record_30s_video(
    model_path: str = "models/klask_ppo_selfplay.zip",
    output_path: str = "videos/klask_real_spec_30s.mp4",
    target_duration_sec: float = 30.0,
) -> str:
    fps = int(config.INFERENCE_HZ)  # 50 fps
    total_target_frames = int(target_duration_sec * fps)  # 1500 frames

    print(f"🎬 Recording {target_duration_sec}s video ({total_target_frames} frames @ {fps} fps)...")
    print(f"Model: {model_path}")

    device = get_device()
    model = PPO.load(model_path, device=device)

    env = KlaskEnv(mode="selfplay")

    # レンダラーの準備 (720p HD)
    renderer = mujoco.Renderer(env.model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -38
    cam.distance = 0.88
    cam.lookat = np.array([0.0, 0.0, 0.0])

    frames = []

    # 前半 (15秒): Self-Play (RL Agent vs RL Agent)
    # 後半 (15秒): RL Agent vs Aggressive Heuristic Opponent
    match_modes = [
        ("Self-Play (RL vs RL)", model, total_target_frames // 2),
        ("RL vs Aggressive Heuristic", "heuristic", total_target_frames - (total_target_frames // 2)),
    ]

    for mode_name, opponent, target_frames_for_mode in match_modes:
        print(f"\n--- Recording {mode_name} ({target_frames_for_mode} frames) ---")
        env.set_opponent_policy(opponent)
        mode_recorded = 0

        while mode_recorded < target_frames_for_mode:
            obs, _ = env.reset()
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render())
            mode_recorded += 1

            done = False
            while not done and mode_recorded < target_frames_for_mode:
                action, _ = model.predict(obs, deterministic=True)
                obs, rew, term, trunc, info = env.step(action)
                done = term or trunc

                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render())
                mode_recorded += 1

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nEncoding MP4 video ({len(frames)} frames)...")
    imageio.mimsave(str(out_file), frames, fps=fps, quality=8)
    file_size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"✅ Video successfully saved to: {out_file} ({file_size_mb:.2f} MB, {len(frames)/fps:.1f}s)")

    env.close()
    return str(out_file)


if __name__ == "__main__":
    record_30s_video()
