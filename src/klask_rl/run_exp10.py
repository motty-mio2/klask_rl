import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp08_master_curriculum_3M/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp10_breakthrough",
        title="物理入球判定修正 & 壁反発強化 & exp08継ぎ足し学習",
        description="穴の中心判定から物理入球半径(2.25cm)へ修正、壁の反発solref強化、ゴール報酬+30.0特大化、exp08から200万歩ファインチューニング",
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
