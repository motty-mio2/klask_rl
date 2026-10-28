# Experiment: exp08_master_curriculum_3M - 強AIスパーリング(40%) & サーブラリー × 300万ステップ

- **実施日時**: 2026-10-28T12:01:08.896332
- **学習時間**: 13.1 分 (3,000,000 steps)
- **概要**: 強烈なシュートを打つルールベースAIとの対戦比率を40%に高め、ステップ数を300万に拡大して本格的なカウンターとシュート決定力を獲得させる

## 主なパラメータ設定
```json
{
  "ENT_COEF": 0.015,
  "REWARD_HIT": 6.0,
  "REWARD_HIT_MAX": 6.0,
  "SHAPING_APPROACH": 1.2,
  "SHAPING_PUCK_PROGRESS": 1.2,
  "PENALTY_TIME": 0.003,
  "PENALTY_TIMEOUT": 2.0,
  "OPPONENT_PROB_HEURISTIC": 0.4,
  "OPPONENT_PROB_LATEST": 0.4,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 0.0% (ゴール: 0, 相手自滅: 0)
- **敗率**: 8.0% (失点: 3, 自滅: 1)
- **タイムアウト率**: 92.0%
- **平均ヒット数 / 試合**: 0.32 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 0.0%
- **敗率**: 6.7%
- **タイムアウト率**: 93.3%
- **平均ヒット数 / 試合**: 0.43 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
