import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    # 汚染・飽和した過去モデルを捨て、ゼロからクリーンにスクラッチ学習
    record_experiment(
        exp_id="exp16_velocity_action_scratch_3M",
        title="相対変位・速度制御(Delta Action)への刷新 & ゼロからのクリーン学習(300万歩)",
        description="絶対位置指令によるポリシー飽和(±120発散 & 壁張り付き)を根本治療するため、行動空間を1ステップあたりの目標移動ベクトル[vx, vy]へ刷新。action=[0,0]でその場待機を可能にし、std暴走を防ぐためent_coef=0.005にて正常な初期化からクリーンに300万歩学習。",
        param_overrides={
            "ACTION_MODE": "delta",
            "ENT_COEF": 0.005,
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "SHAPING_APPROACH": 2.5,
            "OPPONENT_PROB_HEURISTIC": 0.35,
            "OPPONENT_PROB_LATEST": 0.45,
            "OPPONENT_PROB_PAST": 0.20,
        },
        timesteps=3_000_000,
        pretrained_model_path=None,
    )


if __name__ == "__main__":
    main()
