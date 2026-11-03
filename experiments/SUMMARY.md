# Klask RL 改善実験サマリー (Experiments Summary)

各実験のモデル、評価動画、設定パラメータはそれぞれのディレクトリ内で完全に紐づけて管理されています。

| 実験ID | タイトル | 勝率 (vs Heuristic) | 自滅率 | 平均ヒット数 | タイムアウト率 | 対戦動画 (MP4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| [exp01_baseline_nema17](./exp01_baseline_nema17/README.md) | **NEMA17 ベースライン (初期モデル)** | 2.0% | 0.0% | 0.12 | 96.0% | [動画](./exp01_baseline_nema17/videos/vs_heuristic.mp4) |
| [exp02_aggressive_hit](./exp02_aggressive_hit/README.md) | **アグレッシブ探索 & ショット報酬強化** | 2.0% | 0.0% | 0.08 | 96.0% | [動画](./exp02_aggressive_hit/videos/vs_heuristic.mp4) |
| [exp03_high_accel_strike](./exp03_high_accel_strike/README.md) | **超俊敏スイング (加速度 3.5m/s^2)** | 2.0% | 0.0% | 0.10 | 96.0% | [動画](./exp03_high_accel_strike/videos/vs_heuristic.mp4) |
| [exp04_active_strike](./exp04_active_strike/README.md) | **裏抜け防止ペナルティ & 前方スポーン & 接近シェーピング改善** | 4.0% | 0.0% | 0.14 | 96.0% | [動画](./exp04_active_strike/videos/vs_heuristic.mp4) |
| [exp05_strike_and_alignment](./exp05_strike_and_alignment/README.md) | **X軸アライメント追従 & 穴恐怖ゾーン限定 & 正面スポーン(70%)** | 0.0% | 0.0% | 0.26 | 100.0% | [動画](./exp05_strike_and_alignment/videos/vs_heuristic.mp4) |
| [exp06_eth_shooting_line](./exp06_eth_shooting_line/README.md) | **ETH射線アライメント & 守備遮蔽ライン & タイムアウトペナルティ** | 0.0% | 0.0% | 0.20 | 98.0% | [動画](./exp06_eth_shooting_line/videos/vs_heuristic.mp4) |
| [exp07_rally_revolution](./exp07_rally_revolution/README.md) | **サーブ開始 & 静止即時リセット & 強AIスパーリング (渋さ撲滅)** | 0.0% | 0.0% | 0.56 | 90.0% | [動画](./exp07_rally_revolution/videos/vs_heuristic.mp4) |
| [exp08_master_curriculum_3M](./exp08_master_curriculum_3M/README.md) | **強AIスパーリング(40%) & サーブラリー × 300万ステップ** | 0.0% | 2.0% | 0.32 | 92.0% | [動画](./exp08_master_curriculum_3M/videos/vs_heuristic.mp4) |
| [exp09_finetune_goal_surge](./exp09_finetune_goal_surge/README.md) | **exp08継ぎ足し継続学習 & ゴール報酬特大(+30.0)決定力強化** | 0.0% | 0.0% | 0.36 | 94.0% | [動画](./exp09_finetune_goal_surge/videos/vs_heuristic.mp4) |
| [exp10_breakthrough](./exp10_breakthrough/README.md) | **物理入球判定修正 & 壁反発強化 & exp08継ぎ足し学習** | 2.0% | 0.0% | 0.24 | 94.0% | [動画](./exp10_breakthrough/videos/vs_heuristic.mp4) |
| [exp11_rally_clear_punish](./exp11_rally_clear_punish/README.md) | **自陣放置ペナルティ(-5.0) & クリア報酬(+5.0) & exp10継ぎ足し学習** | 2.0% | 2.0% | 0.64 | 88.0% | [動画](./exp11_rally_clear_punish/videos/vs_heuristic.mp4) |
| [exp12_striker_dominance_3M](./exp12_striker_dominance_3M/README.md) | **改良Heuristicスパーリング & 強打ショット(+5.0) & コーナー判定適正化 × 300万歩継ぎ足し** | 6.0% | 8.0% | 0.80 | 82.0% | [動画](./exp12_striker_dominance_3M/videos/vs_heuristic.mp4) |
| [exp13_pursuit_relentless_3M](./exp13_pursuit_relentless_3M/README.md) | **ルーズボール追撃ペナルティ & 非線形接近ポテンシャル & exp12継ぎ足し300万歩** | 6.0% | 8.0% | 0.60 | 82.0% | [動画](./exp13_pursuit_relentless_3M/videos/vs_heuristic.mp4) |
| [exp14_corner_escape_curriculum_3M](./exp14_corner_escape_curriculum_3M/README.md) | **コーナー脱出単体カリキュラム & 奥壁押し込みペナルティ & exp13継ぎ足し300万歩** | 4.0% | 2.0% | 0.76 | 84.0% | [動画](./exp14_corner_escape_curriculum_3M/videos/vs_heuristic.mp4) |
| [exp15_positive_behind_strike_3M](./exp15_positive_behind_strike_3M/README.md) | **接触恐怖症の完全払拭 & ボール背後回り込みポジティブ誘導 × 300万歩** | 2.0% | 2.0% | 0.82 | 92.0% | [動画](./exp15_positive_behind_strike_3M/videos/vs_heuristic.mp4) |
| [exp16_velocity_action_scratch_3M](./exp16_velocity_action_scratch_3M/README.md) | **相対変位・速度制御(Delta Action)への刷新 & ゼロからのクリーン学習(300万歩)** | 20.0% | 0.0% | 0.24 | 78.0% | [動画](./exp16_velocity_action_scratch_3M/videos/vs_heuristic.mp4) |
| [exp17_retreat_defense_3M](./exp17_retreat_defense_3M/README.md) | **敵陣ボール時のリトリート守備誘導 & 前線居座りペナルティによる打球後ホームポジション復帰** | 20.0% | 0.0% | 0.16 | 78.0% | [動画](./exp17_retreat_defense_3M/videos/vs_heuristic.mp4) |
| [exp18_fix_clip_rally_3M](./exp18_fix_clip_rally_3M/README.md) | **アクションクリップ修正による全域可動化 & ゼロからのクリーン相対速度制御学習** | 66.0% | 2.0% | 0.58 | 26.0% | [動画](./exp18_fix_clip_rally_3M/videos/vs_heuristic.mp4) |
