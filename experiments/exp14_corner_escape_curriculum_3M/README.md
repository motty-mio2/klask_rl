# Experiment: exp14_corner_escape_curriculum_3M - コーナー脱出単体カリキュラム & 奥壁押し込みペナルティ & exp13継ぎ足し300万歩

- **実施日時**: 2026-10-28T15:13:42.608578
- **学習時間**: 13.4 分 (3,000,000 steps)
- **概要**: 角に押し込んで止まる悪癖を撲滅するため、自陣コーナー配置から開始する単体脱出ドリル(60%)、自陣奥への押し込みペナルティ(-3.0)、コーナー脱出ボーナス(+3.0)、壁挟みペナルティ(-0.05)を導入し、exp13から300万歩ファインチューニング。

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
  "CURRICULUM_CORNER_DRILL": true,
  "CORNER_DRILL_PROB": 0.6,
  "PENALTY_PUSH_TO_CORNER": 3.0,
  "REWARD_CORNER_ESCAPE": 3.0,
  "PENALTY_WALL_PIN": 0.05,
  "ENT_COEF": 0.01,
  "OPPONENT_PROB_HEURISTIC": 0.35,
  "OPPONENT_PROB_LATEST": 0.45,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 4.0% (ゴール: 0, 相手自滅: 2)
- **敗率**: 12.0% (失点: 5, 自滅: 1)
- **タイムアウト率**: 84.0%
- **平均ヒット数 / 試合**: 0.76 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 13.3%
- **敗率**: 10.0%
- **タイムアウト率**: 76.7%
- **平均ヒット数 / 試合**: 0.43 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
