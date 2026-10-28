import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp13_pursuit_relentless_3M/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp14_corner_escape_curriculum_3M",
        title="コーナー脱出単体カリキュラム & 奥壁押し込みペナルティ & exp13継ぎ足し300万歩",
        description="角に押し込んで止まる悪癖を撲滅するため、自陣コーナー配置から開始する単体脱出ドリル(60%)、自陣奥への押し込みペナルティ(-3.0)、コーナー脱出ボーナス(+3.0)、壁挟みペナルティ(-0.05)を導入し、exp13から300万歩ファインチューニング。",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "SHAPING_APPROACH": 2.5,
            "CURRICULUM_CORNER_DRILL": True,
            "CORNER_DRILL_PROB": 0.60,
            "PENALTY_PUSH_TO_CORNER": 3.0,
            "REWARD_CORNER_ESCAPE": 3.0,
            "PENALTY_WALL_PIN": 0.05,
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
