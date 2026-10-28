# Experiment: exp15_positive_behind_strike_3M - 接触恐怖症の完全払拭 & ボール背後回り込みポジティブ誘導 × 300万歩

- **実施日時**: 2026-10-28T16:13:16.273277
- **学習時間**: 13.3 分 (3,000,000 steps)
- **概要**: exp14の接触時ペナルティによる触覚恐怖症(ボール回避)を完全撤廃。触るだけで無条件加点(+1.5)、背後回り込みポテンシャル(+0.5)、コーナー脱出ボーナス(+4.0)で、ボールを怖がらずに背後から前へ叩き出す積極性を完全復活。exp13から300万歩ファインチューニング。

## 主なパラメータ設定
```json
{
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_HIT": 5.0,
  "REWARD_HIT_MAX": 5.0,
  "REWARD_CLEAR": 5.0,
  "PENALTY_STALLED_OWN": 5.0,
  "SHAPING_APPROACH": 2.5,
  "CURRICULUM_CORNER_DRILL": true,
  "CORNER_DRILL_PROB": 0.35,
  "REWARD_CORNER_ESCAPE": 4.0,
  "ENT_COEF": 0.015,
  "OPPONENT_PROB_HEURISTIC": 0.35,
  "OPPONENT_PROB_LATEST": 0.45,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 2.0% (ゴール: 0, 相手自滅: 1)
- **敗率**: 6.0% (失点: 2, 自滅: 1)
- **タイムアウト率**: 92.0%
- **平均ヒット数 / 試合**: 0.82 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 16.7%
- **敗率**: 6.7%
- **タイムアウト率**: 76.7%
- **平均ヒット数 / 試合**: 0.50 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
