import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp13_pursuit_relentless_3M/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp15_positive_behind_strike_3M",
        title="接触恐怖症の完全払拭 & ボール背後回り込みポジティブ誘導 × 300万歩",
        description="exp14の接触時ペナルティによる触覚恐怖症(ボール回避)を完全撤廃。触るだけで無条件加点(+1.5)、背後回り込みポテンシャル(+0.5)、コーナー脱出ボーナス(+4.0)で、ボールを怖がらずに背後から前へ叩き出す積極性を完全復活。exp13から300万歩ファインチューニング。",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "SHAPING_APPROACH": 2.5,
            "CURRICULUM_CORNER_DRILL": True,
            "CORNER_DRILL_PROB": 0.35,
            "REWARD_CORNER_ESCAPE": 4.0,
            "ENT_COEF": 0.015,
            "OPPONENT_PROB_HEURISTIC": 0.35,
            "OPPONENT_PROB_LATEST": 0.45,
            "OPPONENT_PROB_PAST": 0.20,
        },
        timesteps=3_000_000,
        pretrained_model_path=pretrained,
    )


if __name__ == "__main__":
    main()
