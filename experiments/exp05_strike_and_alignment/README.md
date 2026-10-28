# Experiment: exp05_strike_and_alignment - X軸アライメント追従 & 穴恐怖ゾーン限定 & 正面スポーン(70%)

- **実施日時**: 2026-10-28T02:04:29.734270
- **学習時間**: 4.6 分 (1,000,000 steps)
- **概要**: 右壁張り付き局所解を解消するため、パックの正面(X軸)に立つアライメントポテンシャル、自滅ペナルティ範囲を自陣最深部(Y<-0.14)に限定、真正面スポーン70%を導入

## 主なパラメータ設定
```json
{
  "ENT_COEF": 0.015,
  "REWARD_HIT": 4.0,
  "REWARD_HIT_MAX": 4.0,
  "SHAPING_APPROACH": 1.2,
  "SHAPING_PUCK_PROGRESS": 1.2,
  "PENALTY_TIME": 0.003
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 0.0% (ゴール: 0, 相手自滅: 0)
- **敗率**: 0.0% (失点: 0, 自滅: 0)
- **タイムアウト率**: 100.0%
- **平均ヒット数 / 試合**: 0.26 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 6.7%
- **タイムアウト率**: 93.3%
- **平均ヒット数 / 試合**: 0.10 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
