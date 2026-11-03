# Experiment: exp17_retreat_defense_3M - 敵陣ボール時のリトリート守備誘導 & 前線居座りペナルティによる打球後ホームポジション復帰

- **実施日時**: 2026-11-03T22:09:17.936098
- **学習時間**: 16.4 分 (3,000,000 steps)
- **概要**: exp16の健全な基礎ポリシーをベースに、打球後にハーフラインや前線で棒立ち・静止する問題を治療。自ゴール穴から安全な8.5cm前方(Y ≈ -0.09)をホームポジションと定め、敵陣ボール時の守備ポテンシャル引力を2.5に大幅強化。さらにハーフライン前線居座りペナルティを導入し、打球後即座にホームへ後退(リトリート)して構えるラリー動作を定着させる。

## 主なパラメータ設定
```json
{
  "ACTION_MODE": "delta",
  "ENT_COEF": 0.003,
  "SHAPING_DEFENSE": 2.5,
  "SHAPING_APPROACH": 2.5,
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_CLEAR": 5.0,
  "PENALTY_STALLED_OWN": 5.0,
  "OPPONENT_PROB_HEURISTIC": 0.35,
  "OPPONENT_PROB_LATEST": 0.45,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 20.0% (ゴール: 2, 相手自滅: 8)
- **敗率**: 2.0% (失点: 1, 自滅: 0)
- **タイムアウト率**: 78.0%
- **平均ヒット数 / 試合**: 0.16 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 6.7%
- **敗率**: 0.0%
- **タイムアウト率**: 93.3%
- **平均ヒット数 / 試合**: 0.17 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
