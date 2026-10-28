import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import imageio
import mujoco  # type: ignore
import numpy as np
from stable_baselines3 import PPO

# src/klask_rl のインポート解決
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from env import KlaskEnv
from utils import HeuristicPolicy, get_device


def create_camera(model: Any, angle: str = "perspective") -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    if angle == "topdown":
        cam.azimuth = 90
        cam.elevation = -90
        cam.distance = 0.75
        cam.lookat = np.array([0, 0, 0])
    else:  # perspective
        cam.azimuth = 90
        cam.elevation = -40
        cam.distance = 0.85
        cam.lookat = np.array([0, 0, 0])
    return cam


def evaluate(
    model_path: str,
    opponent_type: str = "heuristic",
    n_episodes: int = 50,
    save_video_episodes: int = 3,
    video_output: str = "eval_play.mp4",
    camera_angle: str = "perspective",
) -> dict[str, Any]:
    print(f"\n==========================================")
    print(f" Klask Agent Evaluation")
    print(f" Model: {model_path}")
    print(f" Opponent: {opponent_type}")
    print(f" Episodes: {n_episodes}")
    print(f"==========================================\n")

    device = get_device()
    model = PPO.load(model_path, device=device)

    env = KlaskEnv(domain_randomization=False)

    # 相手ポリシーの設定
    if opponent_type == "heuristic":
        env.set_opponent_policy("heuristic")
    elif opponent_type == "self":
        env.set_opponent_policy(model)
    elif opponent_type == "static":
        env.set_opponent_policy(None)
    elif os.path.exists(opponent_type) or os.path.exists(opponent_type + ".zip"):
        env.set_opponent_policy(opponent_type)
    else:
        raise ValueError(f"Unknown opponent type: {opponent_type}")

    # 動画用レンダラーの準備
    renderer: mujoco.Renderer | None = None
    cam: mujoco.MjvCamera | None = None
    video_frames: list[np.ndarray] = []

    if save_video_episodes > 0:
        renderer = mujoco.Renderer(env.model, height=720, width=1280)
        cam = create_camera(env.model, angle=camera_angle)

    outcomes: Counter[str] = Counter()
    total_returns: list[float] = []
    total_hits: list[int] = []
    episode_lengths: list[int] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        ep_return = 0.0
        ep_len = 0
        record_this_ep = ep < save_video_episodes and renderer is not None and cam is not None

        if record_this_ep and renderer is not None and cam is not None:
            renderer.update_scene(env.data, camera=cam)
            video_frames.append(renderer.render())

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            ep_len += 1

            if record_this_ep and renderer is not None and cam is not None:
                renderer.update_scene(env.data, camera=cam)
                video_frames.append(renderer.render())

            if terminated or truncated:
                outcome = info.get("outcome", "timeout")
                outcomes[outcome] += 1
                total_returns.append(ep_return)
                total_hits.append(info.get("num_hits", 0))
                episode_lengths.append(ep_len)
                break

    # 動画の書き出し
    if len(video_frames) > 0:
        out_dir = Path("videos")
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = out_dir / video_output
        imageio.mimsave(str(video_path), video_frames, fps=int(config.INFERENCE_HZ))
        print(f"🎬 Video saved to: {video_path} ({len(video_frames)} frames)")

    # 集計と結果の表示
    win_goal = outcomes["win_goal"]
    win_klask = outcomes["win_klask"]
    lose_goal = outcomes["lose_goal"]
    lose_klask = outcomes["lose_klask"]
    timeout = outcomes["timeout"]
    stalled = outcomes["stalled"]

    total_wins = win_goal + win_klask
    total_losses = lose_goal + lose_klask
    win_rate = total_wins / n_episodes * 100
    loss_rate = total_losses / n_episodes * 100
    timeout_rate = (timeout + stalled) / n_episodes * 100

    print("\n---------------- Results -----------------")
    print(f"Total Episodes      : {n_episodes}")
    print(f"Win Rate            : {win_rate:5.1f}% (Goal: {win_goal}, OppKlask: {win_klask})")
    print(f"Loss Rate           : {loss_rate:5.1f}% (Concede: {lose_goal}, OwnKlask: {lose_klask})")
    print(f"Timeout (Draw) Rate : {timeout_rate:5.1f}% ({timeout})")
    print(f"Avg Hits / Episode  : {np.mean(total_hits):5.2f}")
    print(f"Avg Return          : {np.mean(total_returns):5.2f} (std: {np.std(total_returns):.2f})")
    print(f"Avg Episode Length  : {np.mean(episode_lengths):5.1f} steps ({np.mean(episode_lengths) / config.INFERENCE_HZ:.1f}s)")
    print("------------------------------------------\n")

    return {
        "n_episodes": n_episodes,
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "timeout_rate": timeout_rate,
        "outcomes": dict(outcomes),
        "mean_hits": float(np.mean(total_hits)),
        "mean_return": float(np.mean(total_returns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Klask trained agent")
    parser.add_argument(
        "--model",
        type=str,
        default="models/klask_ppo_model",
        help="Path to trained model (.zip)",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="heuristic",
        choices=["heuristic", "static", "self"],
        help="Opponent type (or path to another .zip model)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--video-episodes",
        type=int,
        default=3,
        help="Number of episodes to record as MP4 (0 to disable)",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default="eval_play.mp4",
        help="Output video filename in videos/",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="perspective",
        choices=["perspective", "topdown"],
        help="Camera angle for recording",
    )

    args = parser.parse_args()
    evaluate(
        model_path=args.model,
        opponent_type=args.opponent,
        n_episodes=args.episodes,
        save_video_episodes=args.video_episodes,
        video_output=args.output_video,
        camera_angle=args.camera,
    )


if __name__ == "__main__":
    main()
