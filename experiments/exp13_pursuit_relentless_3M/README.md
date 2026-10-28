# Experiment: exp13_pursuit_relentless_3M - ルーズボール追撃ペナルティ & 非線形接近ポテンシャル & exp12継ぎ足し300万歩

- **実施日時**: 2026-10-28T13:17:26.313835
- **学習時間**: 13.8 分 (3,000,000 steps)
- **概要**: 空振り後のフラフラ待機を根絶するため、自陣ルーズボール追撃ペナルティ、非線形急峻接近ポテンシャル(係数2.5)、接触即時ボーナス(+1.5)を導入。静止判定を1.0秒に短縮し、exp12から300万歩ファインチューニング。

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
- **平均ヒット数 / 試合**: 0.60 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 6.7%
- **敗率**: 23.3%
- **タイムアウト率**: 70.0%
- **平均ヒット数 / 試合**: 0.53 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
