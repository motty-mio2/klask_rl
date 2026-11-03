import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    # exp16 (健全な相対速度制御モデル) をベースに、打球後のリトリート守備を定着させるファインチューニング
    record_experiment(
        exp_id="exp17_retreat_defense_3M",
        title="敵陣ボール時のリトリート守備誘導 & 前線居座りペナルティによる打球後ホームポジション復帰",
        description="exp16の健全な基礎ポリシーをベースに、打球後にハーフラインや前線で棒立ち・静止する問題を治療。自ゴール穴から安全な8.5cm前方(Y ≈ -0.09)をホームポジションと定め、敵陣ボール時の守備ポテンシャル引力を2.5に大幅強化。さらにハーフライン前線居座りペナルティを導入し、打球後即座にホームへ後退(リトリート)して構えるラリー動作を定着させる。",
        param_overrides={
            "ACTION_MODE": "delta",
            "ENT_COEF": 0.003,
            "SHAPING_DEFENSE": 2.5,
            "SHAPING_APPROACH": 2.5,
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "OPPONENT_PROB_HEURISTIC": 0.35,
            "OPPONENT_PROB_LATEST": 0.45,
            "OPPONENT_PROB_PAST": 0.20,
        },
        timesteps=3_000_000,
        pretrained_model_path="experiments/exp16_velocity_action_scratch_3M/models/klask_ppo_model.zip",
    )


if __name__ == "__main__":
    main()
