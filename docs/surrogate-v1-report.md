# Surrogate Model Experiment Report (v1)

本レポートは、`docs/research-background-and-hypotheses.md`（改訂版 v3）に基づき実施した
BattleSimulator 代理モデル研究（Phase 0〜Phase 5）の最終実験結果をまとめる。

- **対象仕様**: BattleSimulator `rules version 1.1` / `dataset schema 2.0`
- **凍結設定**: `experiments/surrogate_v1/frozen_config.json`
- **成果物ディレクトリ**: `artifacts/surrogate_v1/`
- **実行環境**: ML 学習・SAEA 実行は `.venv-ml`（Python 3.12 + PyTorch CUDA, RTX 4060 Ti 16 GiB, CPU 10 workers）、本体品質ゲートは `.venv`（Python 3.14, `make check`）

---

## 1. 結論サマリー（主張範囲とゲート判定）

`docs/research-background-and-hypotheses.md` §7・§8.1・§9・§13 の事前指定規則に基づく判定は次のとおりである。

1. **検証的仮説（Primary 36-run スクラッチ SAEA, Holm 多重比較族サイズ 20, α = 0.05）**: **採択 0 / 20**。
   - **H1b（主張ゲート: `#7 learned_value_map > #6 analytical_value_map`, HV）**: 全 6 地形で棄却されず未通過（`p_holm ≥ 0.389`）。したがって **§8.1・§13 の規則に従い、「学習された価値マップの探索性能上の優位性」は主張しない。**
   - **H1（`#7 > #5`, HV, 確定 4 地形）**: 全地形非有意（A12 = 0.443–0.491, `p_raw ≥ 0.248`）。
   - **H3（IUT: IGD+ 非劣 かつ 多様性優位）**: IGD+ 非劣性は 4 / 6 地形で `p < 0.01` を満たした一方、多様性優位が全地形で不成立（`asymmetric_highground` では逆方向に `p_raw = 0.0173`, A12 = 0.355）。
   - **H4（OOD 2 地形の HV・Pareto regret）**: `#7` と `#5` はほぼ同等（A12 = 0.472–0.498, `p_raw > 0.60`）。
2. **H1c / warm-start 比較（複数地形オフライン事前学習 warm-start SAEA, `#5` vs `#6` vs `#7` vs `#1 random_search`, N ∈ {100, 400, 1600}）**:
   - 複数地形データからの事前学習により、条件によってはスクラッチ SAEA および `random_search` を大きく上回った（`chokepoint_ood` N=400 で `#5` `8293.9` / `#7` `8229.0`、N=1600 で `#5` `8196.9` / `#6` `8177.9` がいずれも `#1 random_search` `7948.2` を Holm 補正後に有意に上回った）。
   - **warm-start 版 H1b（`#7 > #6`, 地図そのものを学ぶ価値）**: 結果が条件で大きく反転した。
     - `valley_scattered_cover`（test）では **N=400・N=1600 で `#7 > #6` が有意**（`p_holm = 0.0013` / `0.0090`, A12 = `0.797` / `0.738`）だったが、**N=100 では逆に `#6`（`8150.8`）が `#7`（`7738.8`）を有意に上回り**（`p_holm = 0.0159`）、かつ `#7` の最高値（N=400: `8035.8`）も `#6` N=100 の水準を超えていない（`#7` vs `#1 random_search` `7835.1` も非有意）。
     - `chokepoint_ood`（OOD）では `#7` は全 N で `#5` に届かず、N=1600 では **`#6`（`p_holm = 0.0028`）および `#5`（`p_holm = 0.0014`）の双方が `#7` を逆方向に有意に上回った**。
   - `valley_scattered_cover` での `#7 - #5` 差は N の増加に伴い縮小方向（`+264.8 → +192.5 → +186.1`）だったが、Holm 補正後は非有意（収縮検定 `p_raw = 0.857`）。
3. **感度分析（§8.4・§8.5、Holm 族外）**:
   - `prediction_only`（150×4）でも主要結論は Primary と整合し、検証的仮説は非採択。
   - `seed_heavy`（50×12、評価ノイズ低減条件）では、`valley_scattered_cover` で `#7`（`7984.2`）と `#6`（`7907.4`）が `true_nsga2`（`7575.6`）や `#5`（`7709.1`）を上回る傾向（`#7 > #5`: A12 = 0.623, `p_raw = 0.0505`）が現れた。ただし `#7` と `#6` はほぼ同等（`p_raw ≥ 0.844`）であった。
4. **探索的分析（H2・H5）**:
   - **H2**: オフライン回帰誤差（nRMSE）や順位相関は、スクラッチ SAEA のオンライン最適化性能（HV）の十分な予測子ではなかった（test nRMSE vs HV のモデル間 Spearman ρ = `+0.714` と逆符号）。
   - **H5（空間介入整合性, 24 介入 × 20 配置 × 16 hold-out seeds, 10,000 permutation）**: `damage_avoided` について `#7` は ρ = `+0.8285`（符号一致 87.5%）を示し、対照 (a) 空間シャッフル（ρ = `-0.033`, `p = 0.0002`）および対照 (b) 他地形マップ流用（ρ = `0.000`, `p = 0.0001`）を統計的に有意に上回った。`speed_neg_ticks` は ρ = `+0.5074`（符号一致 75.0%）で対照 (b) に有意（`p = 0.0054`）、対照 (a) には非有意（`p = 0.1498`）。

---

## 2. 凍結実験設定（Phase 1・Phase 2）

- **問題規模**: 2 対 2 固定ユニット構成、片側 25 セル離散配置グリッド（候補数 90,000 通り）、`max_ticks = 80`, `stalemate_ticks = 25`。
- **選定 2 目的対**: `(damage_avoided, speed_neg_ticks)`（予備データ Spearman ρ = `-0.4975`、非劣解数 10）。
- **参照点・正規化**: HV 参照点 `(-112.2000, -87.2833)`、H3 非劣性マージン δ = `0.015814`（予備実験 `#5` IGD+ 標準偏差 `0.031629` の 0.5 倍）。
- **Primary 構成**: `uncertainty_aware` infill（Deep Ensemble $M=5$, bottleneck 幅 $K=8$）＋ `candidate_heavy`（150 候補 × 4 CRN seeds = 600 trials/run、初期 DoE 30、batch 10、12 iteration）、36 runs/条件。最終候補（探索上非劣解、最大 20 点）は未使用の 64 hold-out combat seeds で厳密再評価。
- **パラメータ数統制（§8.3）**: `#5 direct_spatial_cnn` = 91,826 params vs `#7 learned_value_map` = 92,290 params（相対差 `0.50%` ≤ 10%）。
- **地形族分割**:
  - 確定 4 地形: `hills_cover` (train), `ridge_flank` (train), `asymmetric_highground` (validation), `valley_scattered_cover` (test)
  - OOD 2 地形: `chokepoint_ood`, `terraced_fortress_ood`
- **生成済みデータ**: オフラインデータセット 9,600 候補 / 76,800 trials（`validate_export` 0 件エラー）、6 評価地形 × 64 hold-out seeds 近似参照 Pareto front。

---

## 3. Phase 4 Primary 36-run 本番結果

実行実績: 全 1,944 runs（36 runs × 9 手法 × 6 地形）、所要時間 49,734.13 秒（13 時間 49 分）。
元データ: `artifacts/surrogate_v1/phase4_saea_v1/statistical_summary.json`

### 3.1 全 6 地形平均の記述統計（hold-out 64 seeds 再評価）

| 手法 | Mean HV (↑) | Mean IGD+ (↓) | Mean Regret (↓) | Mean Diversity (↑) |
|---|---:|---:|---:|---:|
| `#1 random_search` | **8106.9** | 0.0544 | **0.0303** | **0.596** |
| `#2 true_nsga2` | 8081.1 | 0.0535 | 0.0315 | 0.582 |
| `#5 direct_spatial_cnn` | 8061.6 | 0.0428 | 0.0308 | 0.473 |
| `#8 shuffled_value_map` | 8061.5 | 0.0510 | 0.0318 | 0.532 |
| `#6 analytical_value_map` | 8059.3 | **0.0419** | 0.0307 | 0.482 |
| `#4 aggregate_mlp` | 8025.6 | 0.0490 | 0.0336 | 0.525 |
| `#9 unconstrained_bottleneck` | 8013.3 | 0.0439 | 0.0331 | 0.433 |
| `#7 learned_value_map` | 7973.4 | 0.0462 | 0.0357 | 0.455 |
| `#3 parego_gp` | 7902.3 | 0.0541 | 0.0399 | 0.450 |

### 3.2 地形別の検証的検定結果（全 20 検定, Holm 補正 α = 0.05）

| 地形 | 仮説 | 比較 | 中央値差 | A12 | `p_raw` | `p_holm` | 採択 |
|---|---|---|---:|---:|---:|---:|:---:|
| `hills_cover` | H1 | `#7 > #5` (HV) | +28.59 | 0.479 | 0.7834 | 1.0000 | No |
| `hills_cover` | H1b | `#7 > #6` (HV) | -0.07 | 0.505 | 0.9937 | 1.0000 | No |
| `hills_cover` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.520 (div) | 0.5349 | 1.0000 | No |
| `ridge_flank` | H1 | `#7 > #5` (HV) | -37.95 | 0.491 | 0.4461 | 1.0000 | No |
| `ridge_flank` | H1b | `#7 > #6` (HV) | -12.38 | 0.468 | 0.6543 | 1.0000 | No |
| `ridge_flank` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.439 (div) | 0.3261 | 1.0000 | No |
| `asymmetric_highground` | H1 | `#7 > #5` (HV) | -46.19 | 0.462 | 0.2482 | 1.0000 | No |
| `asymmetric_highground` | H1b | `#7 > #6` (HV) | +87.29 | 0.587 | 0.1108 | 1.0000 | No |
| `asymmetric_highground` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.355 (div) | 0.0173* | 0.3461 | No |
| `valley_scattered_cover` | H1 | `#7 > #5` (HV) | -147.85 | 0.443 | 0.4368 | 1.0000 | No |
| `valley_scattered_cover` | H1b | `#7 > #6` (HV) | -327.30 | 0.367 | 0.0523 | 0.9423 | No |
| `valley_scattered_cover` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.587 (div) | 0.2175 | 1.0000 | No |
| `chokepoint_ood` | H4 HV | `#7 > #5` (HV) | +32.94 | 0.498 | 0.9727 | 1.0000 | No |
| `chokepoint_ood` | H4 Regret | `#7 < #5` (regret) | +0.0019 | 0.497 | 0.9455 | 1.0000 | No |
| `chokepoint_ood` | H1b | `#7 > #6` (HV) | -21.15 | 0.526 | 0.7474 | 1.0000 | No |
| `chokepoint_ood` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.505 (div) | 0.8108 | 1.0000 | No |
| `terraced_fortress_ood` | H4 HV | `#7 > #5` (HV) | +20.25 | 0.472 | 0.6096 | 1.0000 | No |
| `terraced_fortress_ood` | H4 Regret | `#7 < #5` (regret) | -0.0006 | 0.483 | 0.6887 | 1.0000 | No |
| `terraced_fortress_ood` | H1b | `#7 > #6` (HV) | -112.02 | 0.361 | 0.0205* | 0.3889 | No |
| `terraced_fortress_ood` | H3 IUT | IGD+ 非劣 & Div 優位 | — | 0.386 (div) | 0.0564 | 0.9583 | No |

`*` は補正前 `p_raw < 0.05` だが期待方向と逆（`#7` が劣る側）かつ Holm 補正後は非有意。

### 3.3 なぜスクラッチ SAEA で `#7` が伸びなかったか（構造的要因の考察）
- **単一地形オンライン学習の限界**: スクラッチ SAEA では 1 run 中に同一の地形 `t` しか観測されない。配置非依存エンコーダ $v_{\phi}(t)$ にとっては入力が定数であり、複数地形にまたがる空間価値表現を学習する信号が存在しない。
- **低 seed ノイズと多様性の低下**: 4 combat seeds の MC 推定ノイズ下では、NN 代理モデル（`#5, #6, #7, #9`）は IGD+（収束性）では `random_search` / `true_nsga2` を上回った（0.042–0.046 vs 0.054）ものの、多様性（0.43–0.48 vs 0.58–0.60）が低下し、結果として HV では `random_search` に及ばなかった。

---

## 4. H1c・warm-start 比較（`#5` vs `#6` vs `#7` vs `#1 random_search`）

複数地形オフラインデータ（`train` 分割: `hills_cover` + `ridge_flank`, N ∈ {100, 400, 1600}/地形）で事前学習した Deep Ensemble（40 epochs）から、オンライン SAEA の各 iteration で微調整（15 epochs, `lr = 3e-4`）する構成で `#5 direct_spatial_cnn`・`#6 analytical_value_map`・`#7 learned_value_map` を同一 CRN seed（36 runs × 3 水準 × 2 地形 = 648 runs）で比較し、Primary の `#1 random_search`（同一 36 run seeds）を基準として並置した。
元データ: `artifacts/surrogate_v1/phase4_h1c_v1/h1c_summary.json`

### 4.1 記述統計と `#1 random_search` 基準との比較

| 地形 (`#1 random` Mean HV) | N/地形 | `#6 Analytical` | `#5 Direct CNN` | `#7 Learned` | `#7 - #5` (`p_holm`) | `#7 - #6` (`p_holm`) | `#1` を有意に上回った手法 (`p_holm < 0.05`) |
|---|---:|---:|---:|---:|---|---|---|
| `valley_scattered_cover` (`7835.1`) | 100 | **8150.8** | 7474.0 | 7738.8 | +264.8 (0.248) | **-412.0** (0.0159*) | なし（`#6` `p_raw=0.021`） |
| `valley_scattered_cover` (`7835.1`) | 400 | 7321.6 | 7843.2 | **8035.8** | +192.5 (0.209) | **+714.1** (**0.0013**, 採択) | なし（`#7` `p_raw=0.118`） |
| `valley_scattered_cover` (`7835.1`) | 1600 | 7422.3 | 7774.4 | **7960.5** | +186.1 (0.275) | **+538.2** (**0.0090**, 採択) | なし（`#6` は `#1` より有意に低い `p_holm=0.027`） |
| `chokepoint_ood` (`7948.2`) | 100 | **8059.8** | 8045.1 | 7966.2 | -78.8 (0.122) | -93.5 (0.101) | なし |
| `chokepoint_ood` (`7948.2`) | 400 | 8005.8 | **8293.9** | 8229.0 | -64.9 (0.248) | +223.1 (0.401) | **`#5` (`6.2e-5`), `#7` (`0.0024`)** |
| `chokepoint_ood` (`7948.2`) | 1600 | 8177.9 | **8196.9** | 7953.7 | **-243.2** (0.0014*) | **-224.3** (0.0028*) | **`#5` (`0.0042`), `#6` (`0.0119`)** |

`*` は Holm 補正後に統計的有意だが期待方向と逆（`#7` が劣る側）。

- **H1c 収縮検定 `(HV_7 - HV_5)@N=100 > (HV_7 - HV_5)@N=1600`**:
  - `valley_scattered_cover`: 中央値縮小 `+97.3`, A12 = `0.529`, `p_raw = 0.8566`, `p_holm = 0.8566`（非採択）
  - `chokepoint_ood`: 中央値縮小 `+82.5`, A12 = `0.556`, `p_raw = 0.3581`, `p_holm = 0.7161`（非採択）
- **解釈（「地図そのものを学ぶ価値」の検証）**:
  - `valley_scattered_cover` の N=400・N=1600 で `#7 > #6` が有意となったのは、主として `#6` の下流予測器 $h_{\psi}$ が 2 訓練地形の解析特徴に過適合して `7321.6` / `7422.3` へ急落した影響が大きい。N=100 では `#6`（`8150.8`）が `#7` を有意に上回り、かつ全条件中最高の HV を記録している。
  - `chokepoint_ood` では `#5`（直接予測）が N=400・N=1600 の両方で `#1 random_search` を有意に上回る最も安定した性能を示し、N=1600 では `#6`・`#5` の双方が `#7` を有意に上回った。
  - 以上より、現行の 2 訓練地形 warm-start 設定では、**学習型価値マップ（`#7`）が探索性能でルール地図（`#6`）や直接予測（`#5`）を一貫して上回る証拠は確認されなかった**。

---

## 5. 感度分析（§8.4・§8.5、Holm 族外）

代表 2 地形（`valley_scattered_cover`, `chokepoint_ood`）× 主要 5 手法 × 36 runs（各 360 runs）。
元データ: `artifacts/surrogate_v1/phase4_sens_pred_only_v1/statistical_summary.json`, `artifacts/surrogate_v1/phase4_sens_seed_heavy_v1/statistical_summary.json`

| 条件 | 地形 | `#2 NSGA-II` | `#3 ParEGO` | `#5 Direct` | `#6 Analytical` | `#7 Learned` | `#7 vs #5` (`p_raw` / A12) | `#7 vs #6` (`p_raw` / A12) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Primary (`unc`, `150×4`) | `valley` | 7627.7 | 7527.1 | 7538.5 | 7705.9 | 7444.0 | 0.437 / 0.443 | 0.052 / 0.367 |
| Primary (`unc`, `150×4`) | `chokepoint` | 7936.1 | 7747.0 | 8094.4 | 8070.5 | 8016.0 | 0.973 / 0.498 | 0.747 / 0.526 |
| `prediction_only` (`150×4`) | `valley` | 7627.7 | 7565.6 | 7442.6 | **7660.4** | 7620.2 | 0.076 / 0.658 | 0.643 / 0.490 |
| `prediction_only` (`150×4`) | `chokepoint` | 7936.1 | 7822.0 | **8018.2** | 7935.7 | 7983.0 | 0.334 / 0.480 | 0.497 / 0.541 |
| `seed_heavy` (`50×12`) | `valley` | 7575.6 | 7831.4 | 7709.1 | 7907.4 | **7984.2** | 0.0505 / 0.623 | 0.844 / 0.520 |
| `seed_heavy` (`50×12`) | `chokepoint` | 7786.7 | 7750.4 | 7744.4 | 7792.2 | **7813.5** | 0.120 / 0.559 | 0.954 / 0.523 |

- **`seed_heavy`（評価ノイズ低減）での顕著な変化**: 1 候補あたり 12 seeds に増やすと、NN 系代理モデル（特に `#7` と `#6`）が `true_nsga2`（`7575.6`）を大きく上回り、`valley_scattered_cover` では `#7` が全手法中最高（`7984.2`、`#7 > #5` で `p_raw = 0.0505`, A12 = 0.623）となった。ただし `#6`（`7907.4`）との差は小さく非有意であった。

---

## 6. 探索的分析（H2・H5）

### 6.1 H2: オフライン精度指標とオンライン最適化性能の関係（Phase 3 + Phase 4）

元データ: `artifacts/surrogate_v1/phase3_offline_v1/phase3_offline_eval.json`

| モデル（N=1600） | test nRMSE (↓) | test Spearman (↑) | test Dom Acc (↑) | ood nRMSE (↓) | ood Spearman (↑) | Primary test HV | Primary OOD mean HV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `#4 aggregate_mlp` | 0.4713 | 0.083 | 0.497 | 3782.79 | 0.005 | 7707.6 | 7893.5 |
| `#5 direct_spatial_cnn` | 0.2840 | 0.157 | 0.505 | 0.3497 | **0.419** | 7538.5 | 8033.3 |
| `#6 analytical_value_map` | 0.3342 | 0.118 | 0.512 | 0.3625 | 0.195 | 7705.9 | **8122.7** |
| `#7 learned_value_map` | 0.3206 | 0.137 | 0.510 | **0.3388** | 0.290 | 7444.0 | 7969.3 |
| `#8 shuffled_value_map` | 0.3765 | 0.043 | 0.504 | 0.3512 | 0.081 | **7723.8** | 8021.2 |
| `#9 unconstrained_bottleneck` | **0.2615** | **0.188** | **0.515** | 0.3910 | 0.403 | 7561.6 | 7989.4 |

- 6 モデル間の Spearman 相関（N=1600 オフライン指標 vs Primary オンライン HV）:
  - `test`: `norm_rmse` ρ = `+0.714`, `spearman_mean` ρ = `-0.771`, `pairwise_dominance_acc` ρ = `-0.486`
  - `ood`: `norm_rmse` ρ = `-0.257`, `spearman_mean` ρ = `+0.371`, `pairwise_dominance_acc` ρ = `-0.257`
- オフラインの回帰精度が最も良い `#9` や `#7`（OOD nRMSE 最良 `0.3388`）が必ずしもスクラッチ SAEA の最高 HV を達成せず、逆にオフライン精度の低い `#8` や `#4` が高い多様性を通じて同等以上の HV を得る事例が確認された。

### 6.2 H5: 空間介入整合性の内部妥当性検査（Phase 5）

元データ: `artifacts/surrogate_v1/phase5_h5_v1/h5_intervention_results.json`（24 局所介入 × 20 配置 × 16 hold-out seeds, 10,000 permutation; 有限 seed MC ノイズによる減衰バイアスの下界として報告）。

| 目的量 | `#7` Spearman ρ | `#7` 符号一致率 | 対照 (a) シャッフル ρ (`p`) | 対照 (a) 符号 (`p`) | 対照 (b) 他地形 ρ (`p`) | 対照 (b) 符号 (`p`) |
|---|---:|---:|---:|---:|---:|---:|
| `damage_avoided` | **+0.8285** | **87.5%** | -0.033 (`0.0002`) | 41.7% (`0.0047`) | 0.000 (`0.0001`) | 0.0% (`0.0014`) |
| `speed_neg_ticks` | +0.5074 | 75.0% | +0.299 (`0.1498`) | 54.2% (`0.0552`) | 0.000 (`0.0054`) | 0.0% (`0.0054`) |

- `damage_avoided` においては、`#7` の価値マップが両対照条件を統計的に有意に上回る介入整合性を持つことが確認された。

---

## 7. 計画からの逸脱記録（§9.4）

1. **Primary Holm 検定族サイズ**: 予備実験の検出力試算では族サイズ 17（必要 run 数 31）としていたが、`run_phase4_saea.py` の実装では OOD 2 地形にも H1b・H3_IUT を含めたため族サイズは 20 となった（run 数 36 は引き続き十分な余裕を持つ。また全検定で `p_raw` 段階から非採択であり結論への影響はない）。
2. **H1c の分離実行**: オンライン単一地形スクラッチ SAEA にはオフライン学習データ量 N の軸が存在しないため、H1c は `run_phase4_h1c.py` として複数地形オフラインデータ（N=100/400/1600）からの warm-start SAEA として分離実装・実行し、代表 2 地形（`valley_scattered_cover`, `chokepoint_ood`）× `#5/#7` で評価した。
3. **感度分析の範囲**: 計算資源の制約から、`prediction_only` および `seed_heavy` の感度分析は全 6 地形 × 9 手法ではなく、代表 2 地形（`valley_scattered_cover`, `chokepoint_ood`）× 主要 5 手法（`#2, #3, #5, #6, #7`）で実施した（§9 により感度分析は Holm 族外）。

---

## 8. 今後の研究課題（次段階への示唆）

1. **訓練地形族数の拡充と warm-start 主構成化**: 単一地形スクラッチでは $v_{\phi}(t)$ が学習できず、2 訓練地形のみでは N=1600 で OOD 過適合が起きた。10 族以上の多様な訓練地形での事前学習＋オンライン微調整が価値マップ型の本来の評価土俵となる。
2. **評価ノイズ制御（`seed_heavy` / 適応的 seed 配分）**: `seed_heavy`（12 seeds）で代理モデルの優位性が明確に向上したことから、探索初期の MC ノイズ低減や候補ごとの適応的 seed 配分が有望である。
3. **解析的価値マップ（`#6`）とのハイブリッド化**: `#6` はパラメータ数が少なく単一地形・低データ領域で安定して高性能（特に IGD+ 全手法最良 `0.0419`）であった。解析的チャネルに学習残差を加える構造（residual value map）は有望な次段階の仮説となる。
