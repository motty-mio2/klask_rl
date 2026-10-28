import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    pretrained = "experiments/exp12_striker_dominance_3M/models/klask_ppo_model.zip"

    record_experiment(
        exp_id="exp13_pursuit_relentless_3M",
        title="ルーズボール追撃ペナルティ & 非線形接近ポテンシャル & exp12継ぎ足し300万歩",
        description="空振り後のフラフラ待機を根絶するため、自陣ルーズボール追撃ペナルティ、非線形急峻接近ポテンシャル(係数2.5)、接触即時ボーナス(+1.5)を導入。静止判定を1.0秒に短縮し、exp12から300万歩ファインチューニング。",
        param_overrides={
            "REWARD_GOAL": 30.0,
            "REWARD_CONCEDE": -30.0,
            "REWARD_HIT": 5.0,
            "REWARD_HIT_MAX": 5.0,
            "REWARD_CLEAR": 5.0,
            "PENALTY_STALLED_OWN": 5.0,
            "SHAPING_APPROACH": 2.5,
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
