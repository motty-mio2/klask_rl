# Klask Reinforcement Learning Agents (ETH Zurich klask_rl MuJoCo Reproduction)

このドキュメントでは、ETH Zurich の [IDSCETHZurich/klask_rl](https://github.com/IDSCETHZurich/klask_rl)（KlaskTron: An Open-Source Platform for Physical Adversarial Multi-Agent RL, RSS 2026）のコア設計を MuJoCo 物理エンジン環境において完全再現した Klask 強化学習エージェントの仕様・アーキテクチャ・学習プロセスについて解説します。

---

## 1. 概要 (Overview)

本リポジトリでは、ETH Zurich の設計に基づき、以下の改善・刷新を行いました：
1. **観測空間の刷新**: 従来の生フレーム履歴（24次元）から、ETH準拠の**20次元相対幾何観測空間**へ移行。シュートコース角、ディフェンス角、相手位置、ボール・ゴール間距離を直接提供することで、ポリシーの判断速度と精度を劇的に向上。
2. **制御・アクション層**: ETHの `VelocityScaleWrapper` および `KlaskRlCollisionAvoidanceWrapper` を再現。[-1.0, 1.0] のアクションから速度指令へのスケール、最大加速度制限 (10.0 m/s²)、境界での安全減速・停止をシミュレーション。
3. **高周波シミュレーション & MuJoCo 4.0 物理エンジン**: 制御周期 30Hz、MuJoCo 物理タイムステップ 1ms。MuJoCo 4.0.0 の新機能 `speculative="enable"` を導入し、軽量ボール（1.7g）の壁・ストライカーすり抜け（tunneling）を完全防止。
4. **2段階カリキュラム学習パイプライン**:
   - **Stage 1 (Pre-training)**: 高密度接近勾配 (`proximity_player_ball`) と中間線突破報酬 (`shot_over_middle_line: 500.0` の $|v_y|^4$ 加点) により、ボールへの回り込みと前衛への強打スキルを急速獲得。
   - **Stage 2 (Self-Play)**: 事前学習モデルをベースに、最新モデル・過去チェックポイント・ルールベースを交えたセルフプレイ対戦。ゴール奪取・失点防衛の高度な駆け引きを洗練。

---

## 2. エージェント仕様 (Specifications)

### 2.1. 観測空間 (Observation Space: 20次元)
テーブル中心 `[0.0, 0.0]` を基準とする盤面座標系から算出した連続値ベクトルです。

| インデックス | 項目 | 内容 |
| :---: | :--- | :--- |
| `0:2` | `own_pos` | 自身のストライカー位置 (x, y) [m] |
| `2:4` | `own_vel` | 自身のストライカー速度 (vx, vy) [m/s] |
| `4:6` | `other_pos` | 相手のストライカー位置 (x, y) [m] |
| `6:8` | `other_vel` | 相手のストライカー速度 (vx, vy) [m/s] |
| `8:10` | `ball_pos` | ボール (パック) の位置 (x, y) [m] |
| `10:12` | `ball_vel` | ボール (パック) の速度 (vx, vy) [m/s] |
| `12` | `angle_own_ball_goal` | 自分→ボール と 自分→相手ゴール のなす角 [rad] (シュート射線) |
| `13` | `angle_other_ball_goal` | 相手→ボール と 相手→自陣ゴール のなす角 [rad] (ディフェンス遮蔽線) |
| `14` | `angle_own_ball_other` | 自分→ボール と 自分→相手 のなす角 [rad] |
| `15` | `angle_other_ball_own` | 相手→ボール と 相手→自分 のなす角 [rad] |
| `16` | `dist_ball_own_goal` | ボールと自陣ゴールの距離 [m] (被弾危機度) |
| `17` | `dist_ball_other_goal` | ボールと相手ゴールの距離 [m] (チャンス度) |
| `18` | `dist_ball_own` | ボールと自身のストライカーの距離 [m] |
| `19` | `dist_ball_other` | ボールと相手ストライカーの距離 [m] |

* **点対称の保証**: P2（相手）の観測は、盤面座標を180°反転（XYおよび速度ベクトルに `-1` を乗算）し、自分と相手を入れ替えて入力されます。1つのモデルで双方向の対戦制御が可能です。

### 2.2. 行動空間と制御 (Action & Control)
* 行動: `[-1.0, 1.0]` (2次元連続値)
* **Velocity Scaling & Acceleration Rate Limiting**:
  $$v_{\text{target}} = \text{action} \times v_{\text{max}} \quad (v_{\text{max}} = 0.4\,\text{m/s})$$
  $$\Delta v = \text{clip}(v_{\text{target}} - v_{\text{prev}}, -a_{\text{max}}\Delta t, +a_{\text{max}}\Delta t) \quad (a_{\text{max}} = 10.0\,\text{m/s}^2)$$
  $$v_{\text{cmd}} = v_{\text{prev}} + \Delta v$$
* **Collision Avoidance (境界衝突回避)**:
  外壁境界から 0.09m 以内で壁に向かう速度を線形補間減速し、最小マージン以下では速度を 0 にクランプして壁衝突・物理破損を防止。

---

## 3. 報酬設計 (Reward Design)

### 3.1. Stage 1: Pre-training (事前学習)
* **接近勾配 (`proximity_player_ball`)**: $3.0 \times e^{-10 \times \text{dist}}$ (ボールへ近づく連続勾配)
* **中間線通過 (`shot_over_middle_line`)**: $|v_y|^4 \times 500.0$ ($0 \le y \le 0.02$ かつ $v_y > 0.1$)
* **ボール接触 (`collision_player_ball`)**: $15.1 \times e^{-0.1 / v_{\text{rel}}}$
* **ボール加速 (`ball_speed`)**: $5.0 \times \|v_{\text{ball}}\|$
* **ゴールボーナス (`goal_scored`)**: $+250.0$
* **失点 / 自滅**: $-50.0$

### 3.2. Stage 2: Self-Play (セルフプレイ対戦)
* **得点 (`goal_scored`)**: $+250.0$
* **失点 (`goal_conceded`)**: $-150.0$
* **自滅 (`player_in_goal`)**: $-150.0$
* **敵陣ゴール引き寄せ (`dist_ball_opp_goal`)**: $+10.1 \times e^{-5 \times \text{dist}}$
* **自陣ゴール遠ざけ (`dist_ball_own_goal`)**: $-10.1 \times e^{-5 \times \text{dist}}$
* **壁際ペナルティ (`close_to_boundaries`)**: 壁際でのスタック防止

---

## 4. 実行コマンド (How to Run)

### 4.1. 2段階学習の実行
事前学習（15万ステップ）からセルフプレイ（25万ステップ）までを一括実行：
```bash
uv run python -m klask_rl.train --stage all --pretrain-steps 150000 --selfplay-steps 250000 --num-envs 8
```

* 事前学習のみ実行:
  ```bash
  uv run python -m klask_rl.train --stage pretrain --pretrain-steps 150000
  ```
* 既存の事前学習モデルからセルフプレイのみ実行:
  ```bash
  uv run python -m klask_rl.train --stage selfplay --selfplay-steps 250000 --load-pretrain models/klask_ppo_pretrain.zip
  ```

### 4.2. 学習済みエージェントの描画対戦 (Enjoy)
```bash
uv run python src/klask_rl/enjoy.py --model models/klask_ppo_selfplay
```
マウスで視点操作が可能です（左ドラッグ: 回転、右ドラッグ: ズーム、Shift+左ドラッグ: 平行移動）。
