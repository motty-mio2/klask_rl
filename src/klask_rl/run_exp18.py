import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_runner import record_experiment


def main() -> None:
    # delta action の clip バグ完全修正後、クリーンな正常空間でのスクラッチ学習
    record_experiment(
        exp_id="exp18_fix_clip_rally_3M",
        title="アクションクリップ修正による全域可動化 & ゼロからのクリーン相対速度制御学習",
        description="delta action の clip バグ (range_x/range_y が混同され左端・ハーフラインに固定されていた問題) を完全修正。ストライカーが盤面全域を自由に動ける正常な環境下で、ゼロからクリーンに300万歩学習。打球後のリトリート守備誘導 (SHAPING_DEFENSE=2.5) と前線居座り防止ペナルティも正常に機能させ、真のラリーと守備体勢を確立する。",
        param_overrides={
            "ACTION_MODE": "delta",
            "ENT_COEF": 0.005,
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
        pretrained_model_path=None,
    )


if __name__ == "__main__":
    main()
