# Experiment: exp07_rally_revolution - サーブ開始 & 静止即時リセット & 強AIスパーリング (渋さ撲滅)

- **実施日時**: 2026-10-28T11:56:07.215747
- **学習時間**: 4.5 分 (1,000,000 steps)
- **概要**: 公式サーブ(速度0.3-0.6m/s)開始、ボール静止時(1.5秒)の即時リセットで死に時間を完全排除、強力な打ち返しAI(20%)を対戦相手プールに投入

## 主なパラメータ設定
```json
{
  "ENT_COEF": 0.015,
  "REWARD_HIT": 6.0,
  "REWARD_HIT_MAX": 6.0,
  "SHAPING_APPROACH": 1.2,
  "SHAPING_PUCK_PROGRESS": 1.2,
  "PENALTY_TIME": 0.003,
  "PENALTY_TIMEOUT": 2.0
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 0.0% (ゴール: 0, 相手自滅: 0)
- **敗率**: 10.0% (失点: 5, 自滅: 0)
- **タイムアウト率**: 90.0%
- **平均ヒット数 / 試合**: 0.56 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 3.3%
- **タイムアウト率**: 96.7%
- **平均ヒット数 / 試合**: 0.40 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
