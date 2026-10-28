import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    record_experiment(
        exp_id="exp06_eth_shooting_line",
        title="ETH射線アライメント & 守備遮蔽ライン & タイムアウトペナルティ",
        description="ETH Zurich IDSC仕様の相手ゴールへの射線幾何アライメント(cosθ)・敵陣ボール時の自ゴール遮蔽守備ライン・タイムアウト引き分けペナルティ(-2.0)を導入",
        param_overrides={
            "ENT_COEF": 0.015,
            "REWARD_HIT": 4.0,
            "REWARD_HIT_MAX": 4.0,
            "SHAPING_APPROACH": 1.2,
            "SHAPING_PUCK_PROGRESS": 1.2,
            "PENALTY_TIME": 0.003,
            "PENALTY_TIMEOUT": 2.0,
        },
        timesteps=1_000_000,
    )


if __name__ == "__main__":
    main()
