import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# src/klask_rl インポート解決
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from evaluate import evaluate
from train import train


EXPERIMENTS_DIR = Path("experiments")


def record_experiment(
    exp_id: str,
    title: str,
    description: str,
    param_overrides: dict[str, Any],
    timesteps: int = 1_000_000,
    pretrained_model_path: str | None = None,
) -> dict[str, Any]:
    """1つの実験パターンを完全に独立したディレクトリで学習・評価・動画保存・記録する。"""
    exp_dir = EXPERIMENTS_DIR / exp_id
    exp_models_dir = exp_dir / "models"
    exp_videos_dir = exp_dir / "videos"
    exp_dir.mkdir(parents=True, exist_ok=True)
    exp_models_dir.mkdir(parents=True, exist_ok=True)
    exp_videos_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"🚀 Starting Experiment: [{exp_id}] {title}")
    print(f"Description: {description}")
    print(f"Overrides: {param_overrides}")
    print(f"Timesteps: {timesteps:,}")
    print(f"Directory: {exp_dir}")
    print(f"{'='*60}\n")

    # 1. パラメータの上書き
    orig_params = {}
    for k, v in param_overrides.items():
        if hasattr(config, k):
            orig_params[k] = getattr(config, k)
            setattr(config, k, v)
        else:
            print(f"Warning: config has no attribute '{k}'")

    # 設定情報の保存
    config_dump = {
        "exp_id": exp_id,
        "title": title,
        "description": description,
        "date": datetime.now().isoformat(),
        "timesteps": timesteps,
        "param_overrides": param_overrides,
        "motor_max_vel": config.MOTOR_MAX_VELOCITY,
        "motor_max_accel": config.MOTOR_MAX_ACCEL,
        "ent_coef": getattr(config, "ENT_COEF", 0.005),
        "reward_hit": config.REWARD_HIT,
        "shaping_approach": config.SHAPING_APPROACH,
        "shaping_progress": config.SHAPING_PUCK_PROGRESS,
        "penalty_time": config.PENALTY_TIME,
    }
    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dump, f, indent=2, ensure_ascii=False)

    # 2. 学習の実行
    t_start = time.time()
    train(
        run_name=exp_id,
        total_timesteps=timesteps,
        ent_coef=config.ENT_COEF,
        num_envs=config.NUM_ENVS,
        pretrained_model_path=pretrained_model_path,
    )
    t_train = time.time() - t_start

    # 生成されたモデルを実験ディレクトリに移動/コピー
    src_model_dir = Path("models") / exp_id
    if src_model_dir.exists():
        for item in src_model_dir.iterdir():
            target = exp_models_dir / item.name
            if item.is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)

    model_path = str(exp_models_dir / "klask_ppo_model")

    # 3. 評価 & MP4動画の生成 (vs Heuristic, vs Self)
    print(f"\n🎬 Evaluating and recording videos for {exp_id}...")
    eval_heuristic = evaluate(
        model_path=model_path,
        opponent_type="heuristic",
        n_episodes=50,
        save_video_episodes=3,
        video_output="vs_heuristic.mp4",
    )
    # 生成動画を exp_videos_dir に移動
    if Path("videos/vs_heuristic.mp4").exists():
        shutil.move("videos/vs_heuristic.mp4", exp_videos_dir / "vs_heuristic.mp4")

    eval_self = evaluate(
        model_path=model_path,
        opponent_type="self",
        n_episodes=30,
        save_video_episodes=2,
        video_output="selfplay.mp4",
    )
    if Path("videos/selfplay.mp4").exists():
        shutil.move("videos/selfplay.mp4", exp_videos_dir / "selfplay.mp4")

    # 評価結果の保存
    eval_summary = {
        "train_time_sec": round(t_train, 1),
        "vs_heuristic": eval_heuristic,
        "vs_selfplay": eval_self,
    }
    with open(exp_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)

    # 個別 README.md の作成
    readme_content = f"""# Experiment: {exp_id} - {title}

- **実施日時**: {config_dump['date']}
- **学習時間**: {t_train / 60:.1f} 分 ({timesteps:,} steps)
- **概要**: {description}

## 主なパラメータ設定
```json
{json.dumps(param_overrides, indent=2)}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: {eval_heuristic['win_rate']:.1f}% (ゴール: {eval_heuristic['outcomes'].get('win_goal', 0)}, 相手自滅: {eval_heuristic['outcomes'].get('win_klask', 0)})
- **敗率**: {eval_heuristic['loss_rate']:.1f}% (失点: {eval_heuristic['outcomes'].get('lose_goal', 0)}, 自滅: {eval_heuristic['outcomes'].get('lose_klask', 0)})
- **タイムアウト率**: {eval_heuristic['timeout_rate']:.1f}%
- **平均ヒット数 / 試合**: {eval_heuristic['mean_hits']:.2f} 回

## 評価結果 (自己対戦 30試合)
- **勝率**: {eval_self['win_rate']:.1f}%
- **敗率**: {eval_self['loss_rate']:.1f}%
- **タイムアウト率**: {eval_self['timeout_rate']:.1f}%
- **平均ヒット数 / 試合**: {eval_self['mean_hits']:.2f} 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
"""
    with open(exp_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)

    # 元のパラメータに戻す
    for k, v in orig_params.items():
        setattr(config, k, v)

    # 全体サマリーの更新
    update_experiments_summary()

    print(f"\n✅ Completed Experiment: {exp_id}\n")
    return eval_summary


def update_experiments_summary() -> None:
    """experiments/ ディレクトリ内の全実験を探索し、SUMMARY.md を生成する。"""
    experiments = []
    for exp_dir in sorted(EXPERIMENTS_DIR.glob("exp*")):
        if not exp_dir.is_dir():
            continue
        cfg_file = exp_dir / "config.json"
        res_file = exp_dir / "eval_results.json"
        if cfg_file.exists() and res_file.exists():
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
            with open(res_file, encoding="utf-8") as f:
                res = json.load(f)
            experiments.append((exp_dir.name, cfg, res))

    summary_md = """# Klask RL 改善実験サマリー (Experiments Summary)

各実験のモデル、評価動画、設定パラメータはそれぞれのディレクトリ内で完全に紐づけて管理されています。

| 実験ID | タイトル | 勝率 (vs Heuristic) | 自滅率 | 平均ヒット数 | タイムアウト率 | 対戦動画 (MP4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
"""

    for exp_id, cfg, res in experiments:
        h = res.get("vs_heuristic", {})
        win = f"{h.get('win_rate', 0):.1f}%"
        own_klask = f"{h.get('outcomes', {}).get('lose_klask', 0) / h.get('n_episodes', 1) * 100:.1f}%"
        hits = f"{h.get('mean_hits', 0):.2f}"
        timeout = f"{h.get('timeout_rate', 0):.1f}%"
        title = cfg.get("title", "")
        summary_md += f"| [{exp_id}](./{exp_id}/README.md) | **{title}** | {win} | {own_klask} | {hits} | {timeout} | [動画](./{exp_id}/videos/vs_heuristic.mp4) |\n"

    with open(EXPERIMENTS_DIR / "SUMMARY.md", "w", encoding="utf-8") as f:
        f.write(summary_md)


if __name__ == "__main__":
    update_experiments_summary()
    print("Summary updated")
