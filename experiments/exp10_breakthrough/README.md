# Experiment: exp10_breakthrough - 物理入球判定修正 & 壁反発強化 & exp08継ぎ足し学習

- **実施日時**: 2026-10-28T12:31:01.261667
- **学習時間**: 8.9 分 (2,000,000 steps)
- **概要**: 穴の中心判定から物理入球半径(2.25cm)へ修正、壁の反発solref強化、ゴール報酬+30.0特大化、exp08から200万歩ファインチューニング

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
- **勝率**: 2.0% (ゴール: 1, 相手自滅: 0)
- **敗率**: 4.0% (失点: 2, 自滅: 0)
- **タイムアウト率**: 94.0%
- **平均ヒット数 / 試合**: 0.24 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 0.0%
- **タイムアウト率**: 100.0%
- **平均ヒット数 / 試合**: 0.23 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
