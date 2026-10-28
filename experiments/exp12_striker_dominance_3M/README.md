# Experiment: exp12_striker_dominance_3M - 改良Heuristicスパーリング & 強打ショット(+5.0) & コーナー判定適正化 × 300万歩継ぎ足し

- **実施日時**: 2026-10-28T12:54:54.523645
- **学習時間**: 14.0 分 (3,000,000 steps)
- **概要**: 改良された積極型Heuristicとの対戦、コーナー不可抗力デッドボールの判定適正化、強烈ショット報酬(+5.0)、クリア報酬(+5.0)を適用し、exp11から300万歩ファインチューニング。

## 主なパラメータ設定
```json
{
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_HIT": 5.0,
  "REWARD_HIT_MAX": 5.0,
  "REWARD_CLEAR": 5.0,
  "PENALTY_STALLED_OWN": 5.0,
  "ENT_COEF": 0.01,
  "OPPONENT_PROB_HEURISTIC": 0.35,
  "OPPONENT_PROB_LATEST": 0.45,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 6.0% (ゴール: 0, 相手自滅: 3)
- **敗率**: 12.0% (失点: 2, 自滅: 4)
- **タイムアウト率**: 82.0%
- **平均ヒット数 / 試合**: 0.80 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 13.3%
- **敗率**: 10.0%
- **タイムアウト率**: 76.7%
- **平均ヒット数 / 試合**: 0.80 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
