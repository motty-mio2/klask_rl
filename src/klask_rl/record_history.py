"""過去の学習チェックポイントおよび推論の20秒動画を一括生成・保存するスクリプト。

ファイル名は「学習日時.mp4」（例: 2026-11-06_22-37-38.mp4）として保存します。
"""

import subprocess
from datetime import datetime
from pathlib import Path

import imageio
import mujoco  # type: ignore
import numpy as np
from stable_baselines3 import PPO

from klask_rl.env import KlaskEnv
from klask_rl.utils import get_device


def record_model_video(
    model_path: str,
    output_path: str,
    duration_sec: float = 20.0,
    fps: int = 30,
) -> None:
    """指定されたモデルから指定秒数の動画をレンダリングして保存"""
    total_frames = int(duration_sec * fps)
    half_frames = total_frames // 2

    print(f"\n==========================================")
    print(f"🎬 Recording {duration_sec}s video ({total_frames} frames @ {fps} fps)")
    print(f"Model: {model_path}")
    print(f"Output: {output_path}")
    print(f"==========================================")

    device = get_device()
    model = PPO.load(model_path, device=device)
    env = KlaskEnv(mode="selfplay")

    # 720p HD レンダラー
    renderer = mujoco.Renderer(env.model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -38
    cam.distance = 0.88
    cam.lookat = np.array([0.0, 0.0, 0.0])

    frames = []

    # 前半 (10秒): Self-Play (RL vs RL)
    # 後半 (10秒): RL vs Aggressive Heuristic Opponent
    modes = [
        ("Self-Play (RL vs RL)", model, half_frames),
        ("RL vs Aggressive Heuristic", "heuristic", total_frames - half_frames),
    ]

    for mode_name, opponent, target_frames_for_mode in modes:
        print(f"  -> Recording {mode_name} ({target_frames_for_mode} frames)...")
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

    env.close()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Encoding MP4 video to {out_file} ({len(frames)} frames)...")
    imageio.mimsave(str(out_file), frames, fps=fps, quality=8)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"✅ Saved: {out_file.name} ({size_mb:.2f} MB, {len(frames)/fps:.1f}s)")


def clip_existing_video(
    input_path: str,
    output_path: str,
    duration_sec: float = 20.0,
) -> None:
    """既存の過去動画から先頭20秒を切り出し"""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n✂️ Clipping {input_path} to {duration_sec}s -> {output_path}")

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-t", str(duration_sec),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(out_file)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"✅ Saved clipped video: {out_file.name} ({size_mb:.2f} MB)")


def main():
    target_dir = Path("videos/history")
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. 2026-11-06 のETH最新アーキテクチャの学習モデル群と正確な学習タイムスタンプ
    eth_checkpoints = [
        (Path("models/checkpoints/klask_ppo_100360_steps.zip"), "2026-11-06_08-50-36.mp4"),
        (Path("models/checkpoints/klask_ppo_151560_steps.zip"), "2026-11-06_22-36-12.mp4"),
        (Path("models/checkpoints/klask_ppo_200000_steps.zip"), "2026-11-06_22-36-32.mp4"),
        (Path("models/checkpoints/klask_ppo_300000_steps.zip"), "2026-11-06_22-37-04.mp4"),
        (Path("models/klask_ppo_selfplay.zip"), "2026-11-06_22-37-38.mp4"),
    ]

    for model_p, out_name in eth_checkpoints:
        if not model_p.exists():
            print(f"⚠️ Model not found: {model_p}")
            continue
        out_path = target_dir / out_name
        record_model_video(str(model_p), str(out_path), duration_sec=20.0, fps=30)

    # 2. 過去の主要実験（2026-10-28 Baseline, 2026-11-03 exp17/18）の既存推論動画のクリップ
    past_videos = [
        (Path("videos/baseline_selfplay.mp4"), "2026-10-28_01-18-59.mp4"),
        (Path("videos/selfplay_long.mp4"), "2026-11-03_22-05-25.mp4"),
    ]

    for src_p, target_name in past_videos:
        if src_p.exists():
            out_path = target_dir / target_name
            clip_existing_video(str(src_p), str(out_path), duration_sec=20.0)

    print("\n🎉 All history videos generated successfully!")


if __name__ == "__main__":
    main()
