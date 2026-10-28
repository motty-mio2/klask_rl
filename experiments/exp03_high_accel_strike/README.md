# Experiment: exp03_high_accel_strike - 超俊敏スイング (加速度 3.5m/s^2)

- **実施日時**: 2026-10-28T01:50:45.955659
- **学習時間**: 4.5 分 (1,000,000 steps)
- **概要**: NEMA17のハイパワー領域を活用し、最高速度0.5m/s・加速度3.5m/s^2で強烈な弾きと高速ラリーを実現

## 主なパラメータ設定
```json
{
  "ENT_COEF": 0.02,
  "REWARD_HIT": 5.0,
  "REWARD_HIT_MAX": 5.0,
  "SHAPING_APPROACH": 1.0,
  "PENALTY_TIME": 0.005,
  "MOTOR_MAX_VELOCITY": 0.5,
  "MOTOR_MAX_ACCEL": 3.5,
  "DR_MOTOR_MAX_VELOCITY": [
    0.4,
    0.6
  ],
  "DR_MOTOR_MAX_ACCEL": [
    2.8,
    4.2
  ]
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 2.0% (ゴール: 1, 相手自滅: 0)
- **敗率**: 2.0% (失点: 1, 自滅: 0)
- **タイムアウト率**: 96.0%
- **平均ヒット数 / 試合**: 0.10 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 3.3%
- **敗率**: 0.0%
- **タイムアウト率**: 96.7%
- **平均ヒット数 / 試合**: 0.07 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
