import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    record_experiment(
        exp_id="exp05_strike_and_alignment",
        title="X軸アライメント追従 & 穴恐怖ゾーン限定 & 正面スポーン(70%)",
        description="右壁張り付き局所解を解消するため、パックの正面(X軸)に立つアライメントポテンシャル、自滅ペナルティ範囲を自陣最深部(Y<-0.14)に限定、真正面スポーン70%を導入",
        param_overrides={
            "ENT_COEF": 0.015,
            "REWARD_HIT": 4.0,
            "REWARD_HIT_MAX": 4.0,
            "SHAPING_APPROACH": 1.2,
            "SHAPING_PUCK_PROGRESS": 1.2,
            "PENALTY_TIME": 0.003,
        },
        timesteps=1_000_000,
    )


if __name__ == "__main__":
    main()
