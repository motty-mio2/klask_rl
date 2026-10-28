import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    record_experiment(
        exp_id="exp07_rally_revolution",
        title="サーブ開始 & 静止即時リセット & 強AIスパーリング (渋さ撲滅)",
        description="公式サーブ(速度0.3-0.6m/s)開始、ボール静止時(1.5秒)の即時リセットで死に時間を完全排除、強力な打ち返しAI(20%)を対戦相手プールに投入",
        param_overrides={
            "ENT_COEF": 0.015,
            "REWARD_HIT": 6.0,
            "REWARD_HIT_MAX": 6.0,
            "SHAPING_APPROACH": 1.2,
            "SHAPING_PUCK_PROGRESS": 1.2,
            "PENALTY_TIME": 0.003,
            "PENALTY_TIMEOUT": 2.0,
        },
        timesteps=1_000_000,
    )


if __name__ == "__main__":
    main()
