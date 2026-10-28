# Experiment: exp06_eth_shooting_line - ETH射線アライメント & 守備遮蔽ライン & タイムアウトペナルティ

- **実施日時**: 2026-10-28T11:48:56.473000
- **学習時間**: 4.5 分 (1,000,000 steps)
- **概要**: ETH Zurich IDSC仕様の相手ゴールへの射線幾何アライメント(cosθ)・敵陣ボール時の自ゴール遮蔽守備ライン・タイムアウト引き分けペナルティ(-2.0)を導入

## 主なパラメータ設定
```json
{
  "ENT_COEF": 0.015,
  "REWARD_HIT": 4.0,
  "REWARD_HIT_MAX": 4.0,
  "SHAPING_APPROACH": 1.2,
  "SHAPING_PUCK_PROGRESS": 1.2,
  "PENALTY_TIME": 0.003,
  "PENALTY_TIMEOUT": 2.0
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 0.0% (ゴール: 0, 相手自滅: 0)
- **敗率**: 2.0% (失点: 1, 自滅: 0)
- **タイムアウト率**: 98.0%
- **平均ヒット数 / 試合**: 0.20 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 6.7%
- **タイムアウト率**: 93.3%
- **平均ヒット数 / 試合**: 0.20 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
