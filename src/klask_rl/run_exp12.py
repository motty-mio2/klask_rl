import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp11_rally_clear_punish/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp12_striker_dominance_3M",
        title="改良Heuristicスパーリング & 強打ショット(+5.0) & コーナー判定適正化 × 300万歩継ぎ足し",
        description="改良された積極型Heuristicとの対戦、コーナー不可抗力デッドボールの判定適正化、強烈ショット報酬(+5.0)、クリア報酬(+5.0)を適用し、exp11から300万歩ファインチューニング。",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "ENT_COEF": 0.01,
            "OPPONENT_PROB_HEURISTIC": 0.35,
            "OPPONENT_PROB_LATEST": 0.45,
            "OPPONENT_PROB_PAST": 0.20,
        },
        timesteps=3_000_000,
        pretrained_model_path=pretrained,
    )


if __name__ == "__main__":
    main()
