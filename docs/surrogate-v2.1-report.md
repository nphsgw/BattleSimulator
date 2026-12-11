# Surrogate Model Experiment Report (v2.1: Multi-Terrain Transfer / Warm-Start)

本レポートは、v2（[surrogate-v2-design.md](surrogate-v2-design.md), [surrogate-v2-report.md](surrogate-v2-report.md)）の
ルール・配置グリッド・採点方法を完全固定したうえで、
**「複数地形で事前学習した代理モデルを、学習にもモデル調整にも一切使っていない未知地形族での少数試行最適化へ転移できるか」**
を主実験として検証した v2.1（[surrogate-v2.1-design.md](surrogate-v2.1-design.md)）の結果をまとめる。

- **対象仕様**: BattleSimulator `rules version 1.2` / `dataset schema 2.0`
- **凍結設定**: `experiments/surrogate_v2/frozen_config.json`（`min_unit_separation = 0.60`）
- **成果物ディレクトリ**: `artifacts/surrogate_v21/`
- **実行環境**: `.venv-ml`（Python 3.12 + PyTorch 2.11.0+cu128, RTX 5090 32 GiB, CPU 10 workers）、本体品質ゲートは `.venv`（Python 3.14, `make check` 475 passed）
- **標準化修正**: `#4 aggregate_mlp` を含む全モデルで `float64` 平均・標準偏差＋定数列（`std < 1e-6 → 1.0`）退避を適用し、v2 初回の外挿発散アーティファクトを排除した公平な比較を実施。

---

## 1. 結論サマリー（主張範囲とゲート判定）

1. **多地形事前学習による未知地形への少数試行転移自体は強力に有効**:
   - 訓練専用 6 地形族（24 地形インスタンス・4,800 候補 / 57,600 trials）で事前学習した全 4 手法（`#4_warm`, `#5_warm`, `#6_warm`, `#7_warm`）が、単一地形スクラッチ最強基準 `#4_scratch`（3 地形平均 HV `2.4819`）と `#1 random_search`（`2.3571`）を全 3 未知地形で大きく上回った。
   - 検証的検定（対応あり Wilcoxon 両側 + Holm 補正 12 検定, α = 0.05）では、**`#7_warm > #4_scratch` が 2 地形で統計的に採択**された（`valley_scattered_cover`: `p_holm = 0.0016`, A12 = `0.777`、`terraced_fortress_ood`: `p_holm = 0.0190`, A12 = `0.656`）。
2. **「価値マップ自体を end-to-end 学習する（`#7_warm`）」優位性は確認されず（H1b ゲート未通過）**:
   - 3 未知地形平均 HV の 1 位は **解析的価値マップ `#6_warm`（`2.7157`）**、2 位は **直接空間予測 `#5_warm`（`2.7042`）**、3 位は **`#7_warm`（`2.6702`）** であり、H1b 主張ゲート（`#7_warm > #6_warm`）および `#7_warm > #5_warm` は全 3 地形で非採択（中央値差も負方向）であった。
   - したがって **v1・v2・v2.1 の 3 実験を通じ、「最終目的値のみから end-to-end 学習した価値マップが解析的価値マップや直接空間予測を探索性能で上回る」ことは主張しない。**
3. **オフラインゼロショット精度とオンライン最適化性能の逆転（H2 の実証）**:
   - `valley_scattered_cover` のゼロショット評価では `#7 learned_value_map` が nRMSE `0.1232` / Spearman $\rho = +0.533$ / Dom Acc `0.520` で全モデル中トップだったが、40 候補のオンライン微調整 SAEA では `#5_warm`（`2.8698`）と `#6_warm`（`2.8651`）が `#7_warm`（`2.8212`）を上回った。
4. **空間入力の寄与（標準化修正済み `#4_warm` との比較）**:
   - 修正済み `#4_warm` も事前学習により `#4_scratch` から大きく改善（`2.4819 → 2.6588`）した一方、3 未知地形平均では空間モデル 3 種（`#6_warm` `2.7157` > `#5_warm` `2.7042` > `#7_warm` `2.6702`）すべてが `#4_warm` を上回った（特に `valley_scattered_cover` で `2.82–2.87` vs `2.75`）。

---

## 2. 訓練 6 地形族の事前学習と完全未知 3 地形ゼロショット評価

- **訓練データ**: `hills_cover`, `ridge_flank`, `twin_peaks_pass`, `diagonal_escarpment`, `central_basin_rim`, `staggered_baffles` の 6 族 × 各 4 インスタンス × 200 候補 = **4,800 候補 / 57,600 trials**（全族 `stalemate` 率 `0.26–1.80%`、生成 267.5 秒）。
- **パラメータ数統制**: `#5 = 94,406` vs `#7 = 96,290`（相対差 `1.96%` ≤ 10%）、`#6 = 81,538`、`#4 = 29,634`。
- 元データ: `artifacts/surrogate_v21/pretrain_offline_eval.json`（全 4 モデル Deep Ensemble $M=5$, 50 epochs, 評価は完全未知 3 地形各 800 候補）。

| モデル | `valley` nRMSE / $\rho$ / Dom | `chokepoint` nRMSE / $\rho$ / Dom | `fortress` nRMSE / $\rho$ / Dom |
|---|---|---|---|
| `#4 aggregate_mlp`（修正済み） | 0.1475 / +0.346 / 0.450 | 0.2122 / +0.165 / 0.412 | 0.1806 / **+0.090** / 0.397 |
| `#5 direct_spatial_cnn` | 0.1356 / +0.458 / 0.484 | 0.1884 / **+0.219** / 0.421 | **0.1752** / +0.073 / 0.451 |
| `#6 analytical_value_map` | 0.1364 / +0.407 / 0.464 | **0.1860** / +0.199 / **0.424** | 0.1759 / +0.070 / 0.439 |
| **`#7 learned_value_map`** | **0.1232 / +0.533 / 0.520** | 0.1987 / +0.193 / 0.399 | 0.1820 / +0.064 / **0.458** |

---

## 3. 本番 warm-start SAEA 結果（36 runs × 6 手法 × 完全未知 3 地形 = 648 runs）

- **オンライン予算**: `40 candidates × 12 trials`（初期 DoE 10 + `batch_size = 10` × 3 iters、各 iter で微調整 15 epochs, `lr = 3e-4`）。最終候補（探索上非劣解、最大 20 点）を未使用の 64 hold-out seeds（North 32 + South 32）で厳密再評価。
- **実行実績**: 648 runs 完走、所要時間 2,083.2 秒（34 分 43 秒）。
- 元データ: `artifacts/surrogate_v21/warmstart_saea_40c/statistical_summary.json`

### 3.1 未知 3 地形の記述統計（hold-out 64 seeds 再評価）

| 順位 | 手法 | `valley` HV | `chokepoint` HV | `fortress` HV | **3 地形平均 HV (↑)** | 平均 IGD+ (↓) | 平均 Regret (↓) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **`#6 analytical_value_map_warm`** | 2.8651 | 2.7539 | **2.5281** | **2.7157** | 0.1382 | **0.0910** |
| 2 | **`#5 direct_spatial_cnn_warm`** | **2.8698** | **2.7878** | 2.4550 | **2.7042** | **0.1377** | 0.0918 |
| 3 | `#7 learned_value_map_warm` | 2.8212 | 2.7007 | 2.4888 | 2.6702 | 0.1424 | 0.0955 |
| 4 | `#4 aggregate_mlp_warm`（修正済み） | 2.7518 | 2.7448 | 2.4799 | 2.6588 | 0.1503 | 0.0975 |
| 5 | `#4 aggregate_mlp_scratch` | 2.5801 | 2.5845 | 2.2812 | 2.4819 | 0.1832 | 0.1216 |
| 6 | `#1 random_search` | 2.4448 | 2.3737 | 2.2528 | 2.3571 | 0.2090 | 0.1376 |

### 3.2 検証的検定結果（全 12 検定, 対応あり Wilcoxon 両側 + Holm 補正 α = 0.05）

| 地形 | 仮説 | 比較（HV） | 中央値差 | A12 | `p_raw` | `p_holm` | 採択 |
|---|---|---|---:|---:|---:|---:|:---:|
| `valley_scattered_cover` | `H_transfer_vs_scratch` | **`#7_warm > #4_scratch`** | **+0.2479** | **0.777** | **0.0001** | **0.0016** | **Yes** |
| `valley_scattered_cover` | `H_transfer_vs_agg_warm` | `#7_warm > #4_warm` | +0.0241 | 0.582 | 0.1692 | 1.0000 | No |
| `valley_scattered_cover` | `H_transfer_vs_direct` | `#7_warm > #5_warm` | -0.0395 | 0.421 | 0.1565 | 1.0000 | No |
| `valley_scattered_cover` | `H1b_transfer_claim_gate` | `#7_warm > #6_warm` | -0.0496 | 0.429 | 0.1843 | 1.0000 | No |
| `chokepoint_ood` | `H_transfer_vs_scratch` | `#7_warm > #4_scratch` | +0.0251 | 0.575 | 0.3261 | 1.0000 | No |
| `chokepoint_ood` | `H_transfer_vs_agg_warm` | `#7_warm > #4_warm` | -0.0405 | 0.457 | 0.4561 | 1.0000 | No |
| `chokepoint_ood` | `H_transfer_vs_direct` | `#7_warm > #5_warm` | -0.0917 | 0.438 | 0.1896 | 1.0000 | No |
| `chokepoint_ood` | `H1b_transfer_claim_gate` | `#7_warm > #6_warm` | -0.0221 | 0.438 | 0.3581 | 1.0000 | No |
| `terraced_fortress_ood` | `H_transfer_vs_scratch` | **`#7_warm > #4_scratch`** | **+0.1266** | **0.656** | **0.0017** | **0.0190** | **Yes** |
| `terraced_fortress_ood` | `H_transfer_vs_agg_warm` | `#7_warm > #4_warm` | +0.0394 | 0.535 | 0.7593 | 1.0000 | No |
| `terraced_fortress_ood` | `H_transfer_vs_direct` | `#7_warm > #5_warm` | -0.0053 | 0.537 | 0.8635 | 1.0000 | No |
| `terraced_fortress_ood` | `H1b_transfer_claim_gate` | `#7_warm > #6_warm` | -0.0568 | 0.457 | 0.5453 | 1.0000 | No |

---

## 4. 研究全体の総括（v1 → v2 → v2.1）

1. **再現可能な SAEA ベンチマーク環境の確立**: BattleSimulator `rules version 1.2` + 3v3 味方のみ配置 + 2 固定敵布陣 `net_durability_margin` により、膠着と縮退解を排除し、代理モデル群が `random_search`・`true_nsga2` を大きく上回る監査可能な評価基盤を構築した。
2. **多地形転移の有効性**: 6 訓練地形族で事前学習したモデル群は、完全未知の地形族において 40 候補という少数予算でも単一地形スクラッチ最強モデル（`#4_scratch`）を有意に上回る探索効率を達成した（A12 = `0.656`〜`0.777`）。
3. **空間中間表現の構造に対する実証的結論**:
   - シミュレーターの物理規則が既知の環境では、勾配・視線・高所・カバー・objective を厳密に計算した **解析的価値マップ（`#6`）** または **直接空間 CNN（`#5`）** が未知地形での少数点微調整において最も安定して高性能であった。
   - 最終目的値のみから end-to-end 学習した価値マップ（`#7`）は、ゼロショット順位予測（`valley` $\rho = +0.533$）や局所介入整合性（`chokepoint_ood` H5 `p = 0.0268 / 0.0037`）では有望な性質を示したものの、オンライン探索性能で `#6`・`#5` を一貫して上回る証拠は得られなかった。
   - 次の研究方向としては、解析的特徴を固定土台として未知の相互作用だけを補う **残差価値マップ（`#6 + residual`）** や、未知物理規則を含むブラックボックス環境での検証が考えられる。
