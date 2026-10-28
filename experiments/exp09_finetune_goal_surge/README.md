# Experiment: exp09_finetune_goal_surge - exp08継ぎ足し継続学習 & ゴール報酬特大(+30.0)決定力強化

- **実施日時**: 2026-10-28T12:18:42.822342
- **学習時間**: 8.9 分 (2,000,000 steps)
- **概要**: exp08の基礎フィジカル(サーブレシーブ・ラリー力)を維持したまま、ゴール報酬を+30.0に3倍化し、相手ゴール前詰めポテンシャルを追加してシュート決定力を特訓

## 主なパラメータ設定
```json
{
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_HIT": 3.0,
  "REWARD_HIT_MAX": 3.0,
  "ENT_COEF": 0.01,
  "OPPONENT_PROB_HEURISTIC": 0.3,
  "OPPONENT_PROB_LATEST": 0.5,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 0.0% (ゴール: 0, 相手自滅: 0)
- **敗率**: 6.0% (失点: 3, 自滅: 0)
- **タイムアウト率**: 94.0%
- **平均ヒット数 / 試合**: 0.36 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 3.3%
- **タイムアウト率**: 96.7%
- **平均ヒット数 / 試合**: 0.33 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
