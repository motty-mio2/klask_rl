# Experiment: exp16_velocity_action_scratch_3M - 相対変位・速度制御(Delta Action)への刷新 & ゼロからのクリーン学習(300万歩)

- **実施日時**: 2026-11-03T20:01:17.425105
- **学習時間**: 16.8 分 (3,000,000 steps)
- **概要**: 絶対位置指令によるポリシー飽和(±120発散 & 壁張り付き)を根本治療するため、行動空間を1ステップあたりの目標移動ベクトル[vx, vy]へ刷新。action=[0,0]でその場待機を可能にし、std暴走を防ぐためent_coef=0.005にて正常な初期化からクリーンに300万歩学習。

## 主なパラメータ設定
```json
{
  "ACTION_MODE": "delta",
  "ENT_COEF": 0.005,
  "REWARD_GOAL": 30.0,
  "REWARD_CONCEDE": -30.0,
  "REWARD_CLEAR": 5.0,
  "PENALTY_STALLED_OWN": 5.0,
  "SHAPING_APPROACH": 2.5,
  "OPPONENT_PROB_HEURISTIC": 0.35,
  "OPPONENT_PROB_LATEST": 0.45,
  "OPPONENT_PROB_PAST": 0.2
}
```

## 評価結果 (vs ルールベースAI 50試合)
- **勝率**: 20.0% (ゴール: 2, 相手自滅: 8)
- **敗率**: 2.0% (失点: 1, 自滅: 0)
- **タイムアウト率**: 78.0%
- **平均ヒット数 / 試合**: 0.24 回

## 評価結果 (自己対戦 30試合)
- **勝率**: 6.7%
- **敗率**: 0.0%
- **タイムアウト率**: 93.3%
- **平均ヒット数 / 試合**: 0.20 回

## 生成された動画
- [vs ルールベースAI 動画 (MP4)](./videos/vs_heuristic.mp4)
- [自己対戦 動画 (MP4)](./videos/selfplay.mp4)

## 保存モデル
- SB3 Model: `./models/klask_ppo_model.zip`
- ONNX Model: `./models/klask_ppo_model.onnx`
