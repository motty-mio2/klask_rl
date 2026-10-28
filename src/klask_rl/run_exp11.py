import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp10_breakthrough/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp11_rally_clear_punish",
        title="自陣放置ペナルティ(-5.0) & クリア報酬(+5.0) & exp10継ぎ足し学習",
        description="自陣でのボール停止(stalled)にペナルティ(-5.0)を課して角逃避・サボりを撲滅。相手コートへのクリアボーナス(+5.0)で積極的な打ち返しを学習。exp10から200万歩ファインチューニング。",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "ENT_COEF": 0.015,
            "OPPONENT_PROB_HEURISTIC": 0.3,
            "OPPONENT_PROB_LATEST": 0.5,
            "OPPONENT_PROB_PAST": 0.2,
        },
        timesteps=2_000_000,
        pretrained_model_path=pretrained,
    )


if __name__ == "__main__":
    main()
