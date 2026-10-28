import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    record_experiment(
        exp_id="exp04_active_strike",
        title="裏抜け防止ペナルティ & 前方スポーン & 接近シェーピング改善",
        description="ハーフライン張り付き局所解を解消するため、ボールに抜かれた時の守備ペナルティ、打てる位置への初期スポーン(60%)、正の接近ポテンシャルを導入",
        param_overrides={
            "ENT_COEF": 0.015,
            "REWARD_HIT": 4.0,
            "REWARD_HIT_MAX": 4.0,
            "SHAPING_APPROACH": 1.0,
            "SHAPING_PUCK_PROGRESS": 1.0,
            "PENALTY_TIME": 0.003,
        },
        timesteps=1_000_000,
    )


if __name__ == "__main__":
    main()
