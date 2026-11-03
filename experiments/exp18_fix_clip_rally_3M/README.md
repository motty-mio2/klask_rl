# Experiment: exp18_fix_clip_rally_3M - アクションクリップ修正による全域可動化 & ゼロからのクリーン相対速度制御学習

- **実施日時**: 2026-11-03T22:30:35.012387
- **学習時間**: 15.2 分 (3,000,000 steps)
- **概要**: delta action の clip バグ (range_x/range_y が混同され左端・ハーフラインに固定されていた問題) を完全修正。ストライカーが盤面全域を自由に動ける正常な環境下で、ゼロからクリーンに300万歩学習。打球後のリトリート守備誘導 (SHAPING_DEFENSE=2.5) と前線居座り防止ペナルティも正常に機能させ、真のラリーと守備体勢を確立する。

## 主なパラメータ設定
```json
{
  "ACTION_MODE": "delta",
  "ENT_COEF": 0.005,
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
- **勝率**: 66.0% (ゴール: 2, 相手自滅: 31)
- **敗率**: 8.0% (失点: 3, 自滅: 1)
- **タイムアウト率**: 26.0%
- **平均ヒット数 / 試合**: 0.58 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 13.3%
- **敗率**: 6.7%
- **タイムアウト率**: 80.0%
- **平均ヒット数 / 試合**: 0.97 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
