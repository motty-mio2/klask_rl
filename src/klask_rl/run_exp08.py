import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    # 対戦相手プールで強気ルールベース相手の比率を40%に引き上げ
    record_experiment(
        exp_id="exp08_master_curriculum_3M",
        title="強AIスパーリング(40%) & サーブラリー × 300万ステップ",
        description="強烈なシュートを打つルールベースAIとの対戦比率を40%に高め、ステップ数を300万に拡大して本格的なカウンターとシュート決定力を獲得させる",
        param_overrides={
            "ENT_COEF": 0.015,
            "REWARD_HIT": 6.0,
            "REWARD_HIT_MAX": 6.0,
            "SHAPING_APPROACH": 1.2,
            "SHAPING_PUCK_PROGRESS": 1.2,
            "PENALTY_TIME": 0.003,
            "PENALTY_TIMEOUT": 2.0,
            "OPPONENT_PROB_HEURISTIC": 0.4,
            "OPPONENT_PROB_LATEST": 0.4,
            "OPPONENT_PROB_PAST": 0.2,
        },
        timesteps=3_000_000,
    )


if __name__ == "__main__":
    main()
