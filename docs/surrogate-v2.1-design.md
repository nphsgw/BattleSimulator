# Surrogate Model Experiment Design (v2.1: Multi-Terrain Transfer / Warm-Start)

本書は、v2（[surrogate-v2-design.md](surrogate-v2-design.md), [surrogate-v2-report.md](surrogate-v2-report.md)）の
ルール・グリッド・採点方法を完全固定したうえで、価値マップ型代理モデル（`#7`）の本来の狙いである
**「複数地形で学習した知識を、学習にも調整にも一切使っていない未知地形族での少数試行最適化へ転移できるか」**
を主実験として直接検証するための v2.1 実験仕様を定める。

---

## 1. v2 から完全固定する土台

- シミュレーター: `rules version 1.2` / `dataset schema 2.0`
- ユニット編成・配置グリッド: 3v3 固定編成、Team 0 6×6 = 36 セル（`min_unit_separation = 0.60`、42,840 通り）
- 敵配置・目的対: 2 固定敵布陣（Pattern A 北側防御 / Pattern B 南側防御）に対する
  `("net_durability_margin_vs_north", "net_durability_margin_vs_south")`
- 参照点・正規化・H3 マージン・参照 Pareto front:
  `experiments/surrogate_v2/frozen_config.json` および
  `artifacts/surrogate_v2/phase2_reference_fronts_v2/reference_fronts.json`（64 hold-out seeds）をそのまま使用。

---

## 2. 訓練地形族の拡充と未知評価地形の完全隔離

v1 H1c では訓練が 2 地形族のみであったため OOD 過適合が生じた。v2.1 では **訓練専用の地形族を 6 族 × 各 4 インスタンス = 24 地形インスタンス** へ拡充し、未知評価地形族とは生成規則レベルで完全に分離する。

- **訓練専用 6 地形族（各 `instance_seed ∈ {0, 1, 2, 3}` × 200 候補 = 計 4,800 候補 / 57,600 trials）**:
  1. `hills_cover`（既存: 外周高所 + 中央小丘 + カバー）
  2. `ridge_flank`（既存: 中央尾根 + 側面迂回 + カバー）
  3. `twin_peaks_pass`（新規: 2 つの独立ピーク + 中央/南北パス + カバー + objective）
  4. `diagonal_escarpment`（新規: 斜め方向の断崖・段丘 + 稜線沿いカバー）
  5. `central_basin_rim`（新規: 外周高地リング + 中央低地盆地 + 中央 objective + カバー）
  6. `staggered_baffles`（新規: 千鳥配置の複数遮蔽丘 + 散在カバー）
  - ※ 訓練 6 族内に objective あり/なしの両方を含めることで、修正済み `#4 aggregate_mlp` にとっても特徴分布の偏りを防ぎ、公平な比較条件とする。
- **完全未知の評価 3 地形族（学習にもハイパラ調整にも一切未使用、`instance_seed = 0`）**:
  1. `valley_scattered_cover`（開けた谷と散在カバー）
  2. `chokepoint_ood`（狭い中央通路と高壁）
  3. `terraced_fortress_ood`（階段状要塞高台と objective）

---

## 3. 比較対象（6 手法）と統計検定計画

すべての学習型モデルは `models_torch.py` の `float64` 標準化（定数列 `std < 1e-6 → 1.0`）を適用する。

1. `#1 random_search`: 下限基準
2. `#4_scratch`: 単一地形スクラッチ `#4 aggregate_mlp`（v2 の事前学習なし最強基準）
3. `#4_warm`: 多地形事前学習済み `#4 aggregate_mlp` ＋ オンライン微調整
4. `#5_warm`: 多地形事前学習済み `#5 direct_spatial_cnn` ＋ オンライン微調整（パラメータ数 ±10% 統制）
5. `#6_warm`: 多地形事前学習済み `#6 analytical_value_map` ＋ オンライン微調整（H1b 主張ゲート）
6. `#7_warm`: 多地形事前学習済み `#7 learned_value_map` ＋ オンライン微調整（提案モデル）

- **オンライン評価予算（少数試行に焦点）**:
  - `candidates_per_run = 40`（初期 DoE `10` 候補 + `batch_size = 10` × 3 iterations、各候補 North 6 + South 6 = 12 trials、計 480 trials/run）
  - オンライン微調整: 各 iteration で `15 epochs`, `lr = 3e-4`（全 warm-start モデル共通）
  - 独立反復: **36 runs / 条件**（36 runs × 6 手法 × 3 未知地形 = 648 runs）、同一 `(terrain, run_seed)` で初期 DoE 10 候補と CRN seed を共有。
  - 最終再評価: 各 run の探索上非劣解（最大 20 点）を未使用の 64 hold-out seeds（North 32 + South 32）で厳密再評価。
- **検証的検定（対応あり Wilcoxon 両側 + Holm 補正 α = 0.05、全 12 検定 = 3 未知地形 × 4 比較）**:
  - `#7_warm > #5_warm`（HV: 空間 bottleneck の転移効果）
  - `#7_warm > #6_warm`（HV: H1b 主張ゲート、学習マップ vs 解析マップ）
  - `#7_warm > #4_warm`（HV: 空間表現 vs 修正済み集約特徴の転移比較）
  - `#7_warm > #4_scratch`（HV: 多地形事前学習が単一地形スクラッチ最強基準を超えるか）
  - ※ `#7_warm` が勝つことを前提とせず、逆方向に有意な場合も含めて全結果を報告する。
