import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    print("\n" + "=" * 70)
    print("🚀 Running Autonomous Experiment Pipeline (Pattern B & Pattern C)")
    print("=" * 70 + "\n")

    # 実験 2: アグレッシブ探索＆ショット報酬強化型
    record_experiment(
        exp_id="exp02_aggressive_hit",
        title="アグレッシブ探索 & ショット報酬強化",
        description="タイムアウト96%のすくみ打開のため、探索エントロピー(0.02)とヒット報酬(5.0)を大幅強化し、接近ポテンシャルとタイムペナルティを倍増",
        param_overrides={
            "ENT_COEF": 0.02,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "SHAPING_APPROACH": 1.0,
            "PENALTY_TIME": 0.005,
        },
        timesteps=1_000_000,
    )

    # 実験 3: 高加速度ハイパワースイング型
    record_experiment(
        exp_id="exp03_high_accel_strike",
        title="超俊敏スイング (加速度 3.5m/s^2)",
        description="NEMA17のハイパワー領域を活用し、最高速度0.5m/s・加速度3.5m/s^2で強烈な弾きと高速ラリーを実現",
        param_overrides={
            "ENT_COEF": 0.02,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "SHAPING_APPROACH": 1.0,
            "PENALTY_TIME": 0.005,
            "MOTOR_MAX_VELOCITY": 0.5,
            "MOTOR_MAX_ACCEL": 3.5,
            "DR_MOTOR_MAX_VELOCITY": (0.4, 0.6),
            "DR_MOTOR_MAX_ACCEL": (2.8, 4.2),
        },
        timesteps=1_000_000,
    )

    print("\n" + "=" * 70)
    print("🎉 All scheduled experiments completed successfully!")
    print("Check experiments/SUMMARY.md for full comparison results.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
