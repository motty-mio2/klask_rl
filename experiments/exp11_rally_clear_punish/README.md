# Experiment: exp11_rally_clear_punish - 自陣放置ペナルティ(-5.0) & クリア報酬(+5.0) & exp10継ぎ足し学習

- **実施日時**: 2026-10-28T12:43:33.491150
- **学習時間**: 9.2 分 (2,000,000 steps)
- **概要**: 自陣でのボール停止(stalled)にペナルティ(-5.0)を課して角逃避・サボりを撲滅。相手コートへのクリアボーナス(+5.0)で積極的な打ち返しを学習。exp10から200万歩ファインチューニング。

## 主なパラメータ設定
```json
{
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_CLEAR": 5.0,
  "PENALTY_STALLED_OWN": 5.0,
  "ENT_COEF": 0.015,
  "OPPONENT_PROB_HEURISTIC": 0.3,
  "OPPONENT_PROB_LATEST": 0.5,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 2.0% (ゴール: 1, 相手自滅: 0)
- **敗率**: 10.0% (失点: 4, 自滅: 1)
- **タイムアウト率**: 88.0%
- **平均ヒット数 / 試合**: 0.64 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 10.0%
- **敗率**: 26.7%
- **タイムアウト率**: 63.3%
- **平均ヒット数 / 試合**: 0.80 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
