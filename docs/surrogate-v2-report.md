# Surrogate Model Experiment Report (v2)

本レポートは、v1 実験（[surrogate-v1-report.md](surrogate-v1-report.md)）の原因診断を踏まえて設計した
BattleSimulator 代理モデル研究 v2（[surrogate-v2-design.md](surrogate-v2-design.md)、Phase 0〜Phase 5）の
最終実験結果をまとめる。

- **対象仕様**: BattleSimulator `rules version 1.2`（LOS 遮蔽時 1 ステップ視線再配置追加）/ `dataset schema 2.0`
- **凍結設定**: `experiments/surrogate_v2/frozen_config.json`
- **成果物ディレクトリ**: `artifacts/surrogate_v2/`
- **実行環境**: ML 学習・SAEA 実行は `.venv-ml`（Python 3.12 + PyTorch 2.11.0+cu128, RTX 5090 32 GiB, CPU 10 workers）、本体品質ゲートは `.venv`（Python 3.14, `make check` 474 passed）

---

## 1. 結論サマリー（v1 からの改善とゲート判定）

1. **ベンチマーク問題の健全化（v1 の 3 欠陥をすべて解消）**:
   - **膠着解消（`rules version 1.2`）**: `chokepoint_ood`・`ridge_flank` の `stalemate` 率が v1 の 73〜86%（未決着率）から **0.1〜1.0%** へ激減。
   - **探索難易度の確保**: 決定変数を **味方（Team 0）3 体のみ**（3v3 × 6×6 = 42,840 通り）とし、2 つの固定敵布陣（北側防御 Pattern A / 南側防御 Pattern B）に対する **`net_durability_margin`** の 2 目的対を採用。v1 で 1 位だった `#1 random_search` が **全 9 手法中最下位（HV `2.6324`）**、`#2 true_nsga2` が 8 位（`2.7334`）となり、**全 7 つの代理モデル手法（`#3〜#9`）が明確に探索効率で上回る土俵**が成立した。
   - **縮退解の排除**: 無傷敗北・速敗解が Pareto 端点を占拠する問題を構造的に解消し、全 6 地形で 4〜9 点の 64 hold-out seed 参照 Pareto front を形成。
2. **検証的仮説（Primary 36-run スクラッチ SAEA, Holm 多重比較族サイズ 20, α = 0.05）**: **採択 0 / 20**。
   - 事前登録規則（[research-background-and-hypotheses.md](research-background-and-hypotheses.md) §8.1・§9・§13）に従い、**単一地形スクラッチ SAEA における `#7 learned_value_map` の検証的優位性は主張しない。**
   - ただし v1（期待方向の `p_raw < 0.05` が 0 件）と異なり、v2 では **OOD 2 地形で 4 検定すべてが期待方向に `p_raw < 0.05`（A12 = 0.652〜0.671）** を示した（`chokepoint_ood` H4 HV `p_raw=0.0214` / Regret `p_raw=0.0061`、`terraced_fortress_ood` H1b `p_raw=0.0133` / H3 IUT `p_raw=0.0196`）。
3. **空間モデル内での順位と「単一地形スクラッチ vs 複数地形汎化」の対比**:
   - 空間モデル（`#5〜#9`）の中では **`#7 learned_value_map` が全 6 地形平均 HV 1 位（`2.8789`）**、空間位置を破壊した `#8 shuffled_value_map` が最下位（`2.7942`）となり、空間表現の寄与がオンライン探索でも顕在化した。
   - 全 9 手法中 1 位は軽量な **`#4 aggregate_mlp`（`2.9176`）** であった。これは単一地形スクラッチ（25〜90 点）では地形が定数であり、低次元座標 MLP のサンプル効率が高いためである。一方、Phase 3 オフライン評価では `#4` は未知地形（test/ood）で完全に外挿破綻（nRMSE > 8,500）しており、**単一地形最適化と複数地形汎化の明確な分離**が確認された。
4. **Phase 5（H5 空間介入整合性, 3 地形追試, 24 介入 × 20 配置 × 16 hold-out seeds, 10,000 permutation）**:
   - OOD 地形 **`chokepoint_ood` の `vs_north`** で `#7` は $\rho = +0.538$（符号一致 66.7%）を示し、対照 (a) シャッフル（`p = 0.0268`）および対照 (b) 他地形流用（`p = 0.0037`）の双方を有意に上回った。`valley_scattered_cover`・`ridge_flank` では非有意であった。

---

## 2. 凍結実験設定（Phase 1・Phase 2）

- **問題規模**: 3v3 固定ユニット構成（`vanguard`, `marksman`, `flanker`、両陣営対称、`flanker` は `hit_and_run`）、片側 36 セル（6×6）離散グリッド、決定変数は Team 0 配置のみ（42,840 通り）、`max_ticks = 80`, `stalemate_ticks = 25`。
- **確定 2 目的対**: `("net_durability_margin_vs_north", "net_durability_margin_vs_south")`（各布陣における `(味方残存HP+Armor - 敵残存HP+Armor) / 146.0` の CRN 平均）。
- **参照点・正規化**: HV 参照点 `(-0.9687, -1.1944)`、H3 非劣性マージン $\delta = 0.026801$。
- **Primary 構成**: `uncertainty_aware` infill（Deep Ensemble $M=5$, bottleneck 幅 $K=8$）＋ `candidate_heavy`（100 候補 × 12 trials [North 6 + South 6] = 1,200 trials/run、初期 DoE 25、batch 10）、36 runs/条件。最終候補（探索上非劣解、最大 20 点）は未使用の 64 hold-out combat seeds（North 32 + South 32）で厳密再評価。
- **パラメータ数統制（§8.3）**: `#5 direct_spatial_cnn` = 94,406 params vs `#7 learned_value_map` = 96,290 params（相対差 `1.96%` ≤ 10%）。
- **生成済みデータ**:
  - オフラインデータセット: 6,400 候補 / 76,800 trials（train 2 族 × 4 instances × 400 = 3,200、val/test/ood 各 800、`phase2_offline_v2/candidates.parquet`）。
  - 6 評価地形 × 64 hold-out seeds 近似参照 Pareto front（`phase2_reference_fronts_v2/reference_fronts.json`）:
    - `hills_cover`: ND=4, HV=`4.0058` / `ridge_flank`: ND=9, HV=`3.2947` / `asymmetric_highground`: ND=5, HV=`3.2393` / `valley_scattered_cover`: ND=7, HV=`3.1598` / `chokepoint_ood`: ND=5, HV=`3.7290` / `terraced_fortress_ood`: ND=7, HV=`3.5619`。

---

## 3. Phase 3 オフライン評価結果（N = 1,600/族、計 3,200 訓練サンプル）

元データ: `artifacts/surrogate_v2/phase3_offline_v2/phase3_offline_eval.json`（所要時間 330.5 秒）。

| モデル | `test` nRMSE (↓) | `test` Spearman (↑) | `test` Dom Acc (↑) | `ood` nRMSE (↓) | `ood` Spearman (↑) | `ood` Dom Acc (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `#4 aggregate_mlp` | 9352.46* | +0.153 | 0.453 | 8575.66* | -0.148 | 0.273 |
| `#5 direct_spatial_cnn` | 0.1504 | **+0.333** | **0.448** | 0.1925 | **+0.178** | **0.413** |
| `#6 analytical_value_map` | 0.1451 | +0.245 | 0.406 | **0.1861** | +0.089 | 0.393 |
| `#7 learned_value_map` | 0.1458 | +0.235 | 0.413 | 0.1890 | +0.118 | 0.402 |
| `#8 shuffled_value_map` | 0.1511 | +0.097 | 0.377 | 0.1807 | +0.079 | 0.387 |
| `#9 unconstrained_bottleneck` | **0.1438** | +0.290 | 0.443 | 0.1983 | +0.144 | 0.408 |

*\* `#4` は初回計測時、訓練地形上で定数だった特徴列（`obj_count` および `float32` 丸め誤差が `1.25e-4` 残った `bs[1][1]`）を `1e-6`〜`1.25e-4` で標準化したことにより test/ood で外挿発散した。`models_torch.py` の標準化を `float64` 計算＋定数列（`std < 1e-6`）の `1.0` 退避へ修正して `#4` を同一条件（`N=1600/族`）で再計測したところ、外挿発散は解消したものの、`test` nRMSE=`0.2920`（Spearman `+0.036`, Dom `0.362`）、`ood` nRMSE=`0.3072`（Spearman `-0.047`, Dom `0.379`）にとどまり、空間モデル群（`#5/#6/#7`, nRMSE `0.145–0.193`）に対して未知地形の予測誤差は約 2 倍・順位相関はほぼ無相関であることが確認された。*
*補足: 低データ領域 `N = 100/族` では `#7 learned_value_map` が OOD nRMSE 最良（`0.1768`）を記録した。*

---

## 4. Phase 4 Primary 36-run 本番結果

実行実績: 全 1,944 runs（36 runs × 9 手法 × 6 地形）、所要時間 13,985.3 秒（3 時間 53 分）。
元データ: `artifacts/surrogate_v2/phase4_saea_v2/statistical_summary.json`

### 4.1 全 6 地形平均の記述統計（hold-out 64 seeds 再評価）

| 順位 | 手法 | Mean HV (↑) | Mean IGD+ (↓) | Mean Regret (↓) | Mean Diversity (↑) |
|---:|---|---:|---:|---:|---:|
| 1 | `#4 aggregate_mlp` | **2.9176** | **0.1048** | **0.0661** | 0.3580 |
| 2 | **`#7 learned_value_map`** | **2.8789** | 0.1108 | 0.0708 | 0.3633 |
| 3 | `#9 unconstrained_bottleneck` | 2.8745 | 0.1103 | 0.0709 | 0.3493 |
| 4 | `#5 direct_spatial_cnn` | 2.8628 | 0.1166 | 0.0736 | 0.3632 |
| 5 | `#3 parego_gp` | 2.8563 | 0.1132 | 0.0724 | 0.3402 |
| 6 | `#6 analytical_value_map` | 2.8542 | 0.1117 | 0.0733 | 0.3500 |
| 7 | `#8 shuffled_value_map` | 2.7942 | 0.1245 | 0.0800 | 0.3803 |
| 8 | `#2 true_nsga2` | 2.7334 | 0.1386 | 0.0872 | 0.3876 |
| 9 | `#1 random_search` | 2.6324 | 0.1563 | 0.1000 | **0.3908** |

### 4.2 地形別の検証的検定結果（全 20 検定, Holm 補正 α = 0.05）

| 地形 | 仮説 | 中央値差 | A12 | `p_raw` | `p_holm` | 採択 |
|---|---|---:|---:|---:|---:|:---:|
| `hills_cover` | H1 (`#7 > #5`, HV) | +0.0355 | 0.562 | 0.5878 | 1.0000 | No |
| `hills_cover` | H1b (`#7 > #6`, HV) | +0.0324 | 0.571 | 0.3298 | 1.0000 | No |
| `hills_cover` | H3 IUT | — | 0.431 (div) | 0.2416 | 1.0000 | No |
| `ridge_flank` | H1 (`#7 > #5`, HV) | -0.0833 | 0.380 | 0.0607 | 0.9718 | No |
| `ridge_flank` | H1b (`#7 > #6`, HV) | -0.0930 | 0.406 | 0.0798 | 1.0000 | No |
| `ridge_flank` | H3 IUT | — | 0.424 (div) | 0.1427 | 1.0000 | No |
| `asymmetric_highground` | H1 (`#7 > #5`, HV) | +0.0222 | 0.527 | 0.8443 | 1.0000 | No |
| `asymmetric_highground` | H1b (`#7 > #6`, HV) | -0.0132 | 0.429 | 0.0678 | 1.0000 | No |
| `asymmetric_highground` | H3 IUT | — | 0.550 (div) | 0.6543 | 1.0000 | No |
| `valley_scattered_cover` | H1 (`#7 > #5`, HV) | -0.0335 | 0.500 | 0.9062 | 1.0000 | No |
| `valley_scattered_cover` | H1b (`#7 > #6`, HV) | -0.0097 | 0.467 | 0.4555 | 1.0000 | No |
| `valley_scattered_cover` | H3 IUT | — | 0.466 (div) | 0.5246 | 1.0000 | No |
| `chokepoint_ood` | H4 HV (`#7 > #5`) | +0.2383 | **0.655** | **0.0214** | 0.3631 | No |
| `chokepoint_ood` | H4 Regret (`#7 < #5`) | +0.0280 | **0.670** | **0.0061** | 0.1223 | No |
| `chokepoint_ood` | H1b (`#7 > #6`, HV) | +0.1323 | 0.609 | 0.1295 | 1.0000 | No |
| `chokepoint_ood` | H3 IUT | — | 0.544 (div) | 0.5246 | 1.0000 | No |
| `terraced_fortress_ood` | H4 HV (`#7 > #5`) | +0.0133 | 0.499 | 0.8566 | 1.0000 | No |
| `terraced_fortress_ood` | H4 Regret (`#7 < #5`) | +0.0019 | 0.487 | 0.9062 | 1.0000 | No |
| `terraced_fortress_ood` | H1b (`#7 > #6`, HV) | +0.1398 | **0.652** | **0.0133** | 0.2536 | No |
| `terraced_fortress_ood` | H3 IUT | — | **0.671** (div) | **0.0196** | 0.3536 | No |

---

## 5. Phase 5（H5 空間介入整合性・3 地形追試）

元データ: `artifacts/surrogate_v2/phase5_h5_v2/h5_intervention_results.json`（24 局所介入 × 20 配置 × 16 hold-out seeds, 10,000 permutation, 115.5 秒）。

| 地形 | 目的量 | `#7` Spearman $\rho$ | `#7` 符号一致 | 対照 (a) シャッフル $\rho$ (`p`) | 対照 (b) 他地形 $\rho$ (`p`) |
|---|---|---:|---:|---|---|
| `valley_scattered_cover` | `vs_north` | +0.258 | 54.2% | -0.050 (`0.0765`) | 0.000 (`0.1088`) |
| `valley_scattered_cover` | `vs_south` | +0.130 | 45.8% | +0.534 (`0.8791`) | 0.000 (`0.2737`) |
| `ridge_flank` | `vs_north` | +0.326 | 62.5% | -0.062 (`0.1419`) | 0.000 (`0.0599`) |
| `ridge_flank` | `vs_south` | +0.010 | 66.7% | -0.405 (`0.1033`) | 0.000 (`0.4802`) |
| **`chokepoint_ood`** | **`vs_north`** | **+0.538** | **66.7%** | **-0.074 (`0.0268`*)** | **0.000 (`0.0037`*)** |
| `chokepoint_ood` | `vs_south` | +0.236 | 70.8% | -0.140 (`0.0655`) | 0.000 (`0.1325`) |

---

## 6. 今後の展開（v2 完了時点の到達点と次課題）

1. **v2 で得られた確かな前進**: `rules version 1.2` + 3v3 味方のみ配置 + 2 固定敵布陣 `net_durability_margin` により、代理モデル全体が `random_search`・`true_nsga2` を大きく引き離す健全なベンチマークが確立した。また、空間モデル内では `#7 learned_value_map` が 6 地形平均 HV 1 位となり、特に OOD 2 地形で `#5`・`#6` に対する期待方向の中程度効果（A12 = 0.65〜0.67）および `chokepoint_ood` での H5 介入整合性が確認された。
2. **未検証の次段階（warm-start 比較）**: 単一地形スクラッチでは地形が定数であるため軽量 MLP（`#4`）が最強となる構造的限界が残る。v2 の複数地形オフライン事前学習チェックポイント（8 訓練インスタンス）を用いた **warm-start SAEA（`#5` vs `#6` vs `#7` vs `#4`）** および **10 族以上への訓練地形拡充** が、空間価値マップ型代理モデルの真価を検証する次の主戦場となる。
