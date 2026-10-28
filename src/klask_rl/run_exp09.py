import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp08_master_curriculum_3M/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp09_finetune_goal_surge",
        title="exp08継ぎ足し継続学習 & ゴール報酬特大(+30.0)決定力強化",
        description="exp08の基礎フィジカル(サーブレシーブ・ラリー力)を維持したまま、ゴール報酬を+30.0に3倍化し、相手ゴール前詰めポテンシャルを追加してシュート決定力を特訓",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_HIT": 3.0,
            "REWARD_HIT_MAX": 3.0,
            "ENT_COEF": 0.01,
            "OPPONENT_PROB_HEURISTIC": 0.3,
            "OPPONENT_PROB_LATEST": 0.5,
            "OPPONENT_PROB_PAST": 0.2,
        },
        timesteps=2_000_000,
        pretrained_model_path=pretrained,
    )


if __name__ == "__main__":
    main()
