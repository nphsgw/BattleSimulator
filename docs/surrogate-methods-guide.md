# 代理モデル・検証手法アーキテクチャ解説（`learned_value_map` 等）

本書は、BattleSimulator の代理モデル研究（v1・v2・v2.1）で比較・検証されている **9 つの最適化・代理モデル手法（`#1`〜`#9`）**、**SAEA 探索ループ**、**評価指標**、および **統計的検定・空間介入検証（H5）** の仕組みを、実装コードと対応づけて解説するリファレンスである。

---

## 1. 既存ドキュメントとの位置づけ・コード対応

| 資料 / コード | 役割 |
|---|---|
| [research-background-and-hypotheses.md](research-background-and-hypotheses.md) | 研究背景、仮説（H1, H1b, H1c, H2, H3, H4, H5）、統制原則、統計検定計画の正本 |
| [surrogate-v1-report.md](surrogate-v1-report.md) | v1 実験（`rules 1.1` / 2v2 / 25 セル）の結果レポート |
| [surrogate-v2-design.md](surrogate-v2-design.md) / [surrogate-v2-report.md](surrogate-v2-report.md) | v2 実験（`rules 1.2` / 3v3 味方のみ / 2 固定敵布陣）の設計と結果 |
| [surrogate-v2.1-design.md](surrogate-v2.1-design.md) / [surrogate-v2.1-report.md](surrogate-v2.1-report.md) | v2.1 実験（6 訓練地形族からの warm-start 転移）の設計と結果 |
| [experiments/surrogate_v1/models_torch.py](../experiments/surrogate_v1/models_torch.py) | v1 の NN モデル群 `#4`〜`#9`、Deep Ensemble 学習・微調整 |
| [experiments/surrogate_v1/analytical_value_map.py](../experiments/surrogate_v1/analytical_value_map.py) | `raw_terrain` (3ch) と `#6` 用 `analytical_vmap` (8ch) の計算 |
| [experiments/surrogate_v1/features.py](../experiments/surrogate_v1/features.py) | v1 用の入力テンソル・集約特徴ベクトル生成 |
| [experiments/surrogate_v1/saea.py](../experiments/surrogate_v1/saea.py) / [nsga2.py](../experiments/surrogate_v1/nsga2.py) / [metrics.py](../experiments/surrogate_v1/metrics.py) | v1 SAEA ループ、`#3` ParEGO-GP、NSGA-II、最適化品質・代理精度・統計検定指標 |
| [experiments/surrogate_v1/terrains.py](../experiments/surrogate_v1/terrains.py) | 地形インスタンス生成と H5 用 24 局所介入（`build_h5_interventions`, `apply_intervention`） |
| [experiments/surrogate_v2/models_torch.py](../experiments/surrogate_v2/models_torch.py) / [features.py](../experiments/surrogate_v2/features.py) / [saea.py](../experiments/surrogate_v2/saea.py) | v2/v2.1 用の 9ch デュアル敵布陣対応モデル・特徴・SAEA ループ |
| [experiments/surrogate_v2/scripts/run_phase4_saea.py](../experiments/surrogate_v2/scripts/run_phase4_saea.py) / [run_v21_warmstart_saea.py](../experiments/surrogate_v2/scripts/run_v21_warmstart_saea.py) | 本番 SAEA 実行、対応あり Wilcoxon + Holm 補正集計 |
| [experiments/surrogate_v2/scripts/run_phase5_h5_interventions.py](../experiments/surrogate_v2/scripts/run_phase5_h5_interventions.py) | v2 の H5 空間介入整合性・10,000 回 Permutation Test |

---

## 2. モデルに渡される 4 種類の入力表現

空間グリッドは v1・v2・v2.1 共通で `bounds = (0.0, 10.0, 0.0, 10.0)`、`terrain_resolution = 0.25` の **`40×40` 格子** を用いる。各候補配置に対して以下の 4 種の入力が生成される（モデル種別ごとに必要なものだけを参照する）。

1. **`raw_terrain` — 生の地形テンソル `(3, 40, 40)`**（`encode_raw_terrain`）
   - `ch0`: 標高 $Z(x, y)$
   - `ch1`: カバー命中軽減率 `1.0 - hit_multiplier`（各カバー円の半径内における最大値、外は `0.0`）
   - `ch2`: objective 占有領域マスク（いずれかの objective 円の半径内なら `1.0`、外は `0.0`）
2. **`placement_grid` — ワンホット配置グリッド**
   - **v1** `(4, 40, 40)`: 味方 2 体（`a_vanguard`, `a_marksman`）＋ 敵 2 体（`b_vanguard`, `b_marksman`）の各座標を最近傍セルに `1.0` として符号化。
   - **v2 / v2.1** `(9, 40, 40)`: 味方 3 体（`vanguard`, `marksman`, `flanker`）＋ 北側固定敵布陣（Pattern A）3 体 ＋ 南側固定敵布陣（Pattern B）3 体。
3. **`analytical_vmap` — 解析的価値マップ `(8, 40, 40)`**（`compute_analytical_value_map`）
   - `#6 analytical_value_map` 専用の配置非依存 8 チャネル表現（値域 `[0, 1]`）。定義は §3.4 を参照。
4. **`agg_features` — 非空間の固定長ベクトル**（`#3 parego_gp` と `#4 aggregate_mlp` 専用）
   - **v1（24 次元）**: 地形統計 6（標高の平均・標準偏差・最大値、カバー数、カバー総面積、objective 数）＋ 4 体座標 8 ＋ ユニット間ペア距離 6 ＋ 両陣営重心 4。
   - **v2 / v2.1（36 次元）**: 地形統計 6 ＋ 味方 3 体・北敵 3 体・南敵 3 体の座標 18 ＋ 味方ペア距離 3 ＋ 味方重心 2 ＋ 味方各体から北/南敵重心までの距離 6 ＋ 味方配置セルの平均標高 1。
   - **定数列標準化の退避**: v2.1（および v2 修正版）では `float64` 精度で平均・標準偏差を計算し、`std < 1e-6` の定数列は `std = 1.0` へ退避する（`float32` 丸め誤差による未知地形での外挿発散を防ぐため）。

---

## 3. 9 つの比較手法（`#1`〜`#9`）の仕組み

### 3.1 一覧表

| # | 手法名 (`method`) | 分類 | 使用入力 | 構造の要点 | パラメータ数 (v1 / v2) | 実験上の役割 |
|---|---|---|---|---|---:|---|
| `#1` | `random_search` | 非代理 | — | 重複なし一様ランダム探索 | — | 下限基準 |
| `#2` | `true_nsga2` | 非代理 | — | 真評価アーカイブ上で NSGA-II の交叉・突然変異のみ | — | 代理モデルなし進化基準 |
| `#3` | `parego_gp` | 古典 SAEA | `agg_features` | ランダムチェビシェフ重みスカラー化 + Matérn 2.5 GP + UCB | — | GP ベース標準 SAEA 基準 |
| `#4` | `aggregate_mlp` | 非空間 NN | `agg_features` | 4 層 MLP（`128 → 128 → 64 → 2`） | 28,098 / 29,634 | 空間入力なしの軽量 NN 基準 |
| `#5` | `direct_spatial_cnn` | 空間 NN | `raw_terrain` + `placement_grid` | $g_\theta(x, t)$: 結合入力を 3 層 CNN + ユニット点特徴抽出で直接予測 | 91,826 / 94,406 | **主要対照**（H1, H4、`#7` と ±10% 統制） |
| `#6` | `analytical_value_map` | 価値マップ (固定) | `analytical_vmap` + `placement_grid` | 手作り 8ch 価値マップ $V_{\text{ana}}(t) \to$ 共通 $h_\psi(x, V)$ | 77,538 / 81,538 | **H1b 主張ゲート**（学習マップの必要性判定） |
| `#7` | `learned_value_map` | 価値マップ (提案) | `raw_terrain` + `placement_grid` | $v_\phi(t)$（`sigmoid` 制約 + TV 正則化）$\to$ 8ch $V \to$ 共通 $h_\psi(x, V)$ | 92,290 / 96,290 | **提案モデル** |
| `#8` | `shuffled_value_map` | アブレーション | `raw_terrain` + `placement_grid` | `#7` の中間マップ $V$ の 1,600 セルを固定ランダム置換して $h_\psi$ へ渡す | 92,290 / 96,290 | 空間位置対応の破壊対照 |
| `#9` | `unconstrained_bottleneck` | アブレーション | `raw_terrain` + `placement_grid` | `#7` から `sigmoid` と TV 正則化を外した自由 8ch ボトルネック | 92,290 / 96,290 | ボトルネック幅 $K=8$ と構造制約の切り分け |

> パラメータ数統制（§8.3）: `#5` と `#7` の学習可能パラメータ数差は v1 で `0.50%`（91,826 vs 92,290）、v2 で `1.96%`（94,406 vs 96,290）であり、いずれも `±10%` 以内に揃えられている。また `#6`・`#7`・`#8`・`#9` は下流予測器 $h_\psi$ の構造・パラメータ数およびボトルネック幅 $K=8$ を完全に共有する。

### 3.2 NN 系モデル（`#4`〜`#9`）のデータフロー比較

```mermaid
flowchart LR
    T["raw_terrain (3,40,40)"]
    P["placement_grid (4 or 9,40,40)"]
    A["analytical_vmap (8,40,40)"]
    F["agg_features (24 or 36 D)"]

    F --> M4["#4 aggregate_mlp: 4-layer MLP"] --> Y["y_hat (2D objectives)"]

    T --> M5["#5 direct_spatial_cnn: g_theta(x, t)"] --> Y
    P --> M5

    A --> H6["#6 shared h_psi(x, V_ana)"] --> Y
    P --> H6

    T --> V7["ValueMapEncoderV v_phi(t): 14,752 params"]
    V7 -->|"#7 constrained: sigmoid + TV"| H7["shared h_psi(x, V)"] --> Y
    V7 -->|"#8 + fixed spatial_perm"| H7
    V7 -->|"#9 unconstrained: no sigmoid/TV"| H7
    P --> H7
```

### 3.3 非空間・直接予測手法（`#1`〜`#5`）

- **`#1 random_search`**: 既に評価済みの配置集合 `seen_keys` と重複しない実行可能配置を一様サンプリングし、真評価予算をすべて費やす下限基準。
- **`#2 true_nsga2`**: 代理モデルを一切使わず、真評価済みアーカイブから `nsga2_select`（非優越ランク → 混雑距離）で最大 40 体を親選択し、2 値トーナメント選択 → 一様交叉 → 離散セル突然変異（`mutation_rate = 0.25`）→ 決定論的修復 `repair_placement` で生成した子世代をそのまま真評価する。
- **`#3 parego_gp`**: `agg_features` 上でガウス過程回帰（`ConstantKernel * Matern(nu=2.5) + WhiteKernel`）を行う古典的 SAEA。各反復でランダム重み $w = (w_0, 1 - w_0)$ をサンプルし、正規化した 2 目的値を理想点 $[1, 1]$ からの拡張チェビシェフ距離（$\rho = 0.05$）の負値へスカラー化する：
  $$y_{\text{scalar}} = -\left(\max_{m \in \{0,1\}} w_m \max(1 - \tilde{y}_m, 0) + 0.05 \sum_{m=0}^{1} \max(1 - \tilde{y}_m, 0)\right)$$
  候補プール上の事後平均・標準偏差 $(\mu, \sigma)$ から UCB（$\mu + \beta\sigma$、Primary は $\beta=1.0$）の上位 `batch_k` 件を選ぶ。
- **`#4 aggregate_mlp`**: `agg_features` を入力とする `Linear(in_dim, 128) → ReLU → 128 → ReLU → 64 → ReLU → 2` の MLP。単一地形スクラッチでは地形が定数のため低次元座標回帰として高速に適合するが、未知地形への空間外挿能力は持たない。
- **`#5 direct_spatial_cnn` ($g_\theta(x, t)$)**: `concat(placement_grid, raw_terrain)`（v1: 7ch, v2: 12ch）を 3 層畳み込み（36→72→72ch、`kernel_size=3, padding=1`、`MaxPool2d(2)`×2、`AdaptiveAvgPool2d((2, 2))` → 288 次元）へ通すとともに、`extract_unit_point_features` により各ユニット配置セル位置の `raw_terrain` 値（v1: `4×3=12` 次元、v2: `9×3=27` 次元）を `einsum` で直接抽出して結合し、`Linear(→64) → ReLU → Linear(64→2)` で予測する。

### 3.4 価値マップ型モデル群（`#6`〜`#9`）と共通予測器 $h_\psi$

#### 共通の下流予測器 $h_\psi(x, V)$（`DownstreamPredictorH` / `DownstreamPredictorHV2`）

`#6`, `#7`, `#8`, `#9` はいずれも $40 \times 40 \times K$（$K=8$）の空間表現 $V$ と配置 `placement_grid` を受け取る **同一構造の $h_\psi(x, V)$** を使用する：

1. **空間相互作用畳み込みブランチ**: `concat(placement_grid, V)`（v1: 12ch, v2: 17ch）→ `Conv(→32) → ReLU → MaxPool(2) → Conv(32→64) → ReLU → MaxPool(2) → Conv(64→64) → ReLU → AdaptiveAvgPool2d((2, 2))` → 平坦化 `256` 次元。
2. **ユニット配置点サンプリングブランチ**（`extract_unit_point_features`）: `placement_grid` の各ユニットチャネルを正規化重みとして $V$ との空間内積 `torch.einsum("buhw,bchw->buc", weights, V)` を計算し、各ユニットが置かれたセルの 8 チャネル価値を直接取り出す（v1: `4×8=32` 次元、v2: `9×8=72` 次元）。
3. **予測ヘッド**: 上記 256 次元と配置点特徴を結合 → `Linear(→64) → ReLU → Linear(64→2)`。

#### `#6 analytical_value_map`（解析的価値マップ）

地形から配置非依存で物理・戦闘ルールに沿って厳密計算される $K=8$ チャネル（値域 `[0, 1]`）を $V$ として $h_\psi$ へ入力する：

| ch | 名称 | 定義の要点 |
|---:|---|---|
| 0–3 | `mobility_pos_x`, `mobility_neg_x`, `mobility_pos_y`, `mobility_neg_y` | 4 方向（$\pm x, \pm y$）の隣接セル標高差 $\Delta z$ に対する異方性移動容易度 $1 / (1 + \max(\Delta z, 0))$（上りのみ減速するシミュレーター規則に一致） |
| 4 | `visibility_los` | 内側 $6 \times 6 = 36$ アンカー点に対し、視点 `+0.05`・12 等分レイサンプリングで LOS が通る割合 |
| 5 | `elevation_advantage` | 標高の標準化値に対するロジスティック変換 $\sigma\bigl((Z - \bar{Z}) / \max(\text{std}(Z), 0.1)\bigr)$ |
| 6 | `cover_value` | カバー半径内は命中軽減率 $1 - \text{hit\_multiplier}$、半径外は $\exp\bigl(-((d - r)/0.8)^2\bigr)$ でガウス減衰させた最大値 |
| 7 | `objective_reachability` | objective 半径内は `1.0`、半径外は $\exp\bigl(-(d - r)/(2r)\bigr)$ で指数減衰させた最大値 |

#### `#7 learned_value_map`（提案モデル）

配置を入力に含めないエンコーダ **`ValueMapEncoderV` ($v_\phi(t)$)** が `raw_terrain` `(3, 40, 40)` のみから価値マップ $V$ `(8, 40, 40)` を生成する：

- **エンコーダ構造**（14,752 params）:
  `Conv2d(3→24, k=3, pad=1) → ReLU → Conv2d(24→32, k=3, pad=1) → ReLU → Conv2d(32→24, k=3, pad=1) → ReLU → Conv2d(24→8, k=1)`
- **値域制約と空間平滑化**:
  - 出力に `torch.sigmoid` を適用して `[0, 1]` に制限（`constrained=True`）。
  - 訓練損失には目的値の標準化 MSE に加え、空間方向の Total Variation (TV) 正則化項を加算する：
    $$\mathcal{L} = \text{MSE}(\hat{y}_{\text{norm}}, y_{\text{norm}}) + \lambda_{\text{TV}} \left(\overline{|V_{:,:,1:,:} - V_{:,:,:-1,:}|} + \overline{|V_{:,:,:,1:} - V_{:,:,:,:-1}|}\right)$$
    （オンライン SAEA・v1・v2.1 微調整時は $\lambda_{\text{TV}} = 10^{-3}$、v2 オフライン事前学習の既定は `0.01`）。
- **補助教師なし（§8.2）**: event log などのシミュレーター内部状態は一切教師信号に使わず、最終 2 目的値のみから $v_\phi$ と $h_\psi$ を end-to-end 学習する。
- **単一地形スクラッチでの特性**: 1 回の単一地形スクラッチ run 中は `raw_terrain` が完全に定数となるため、$v_\phi$ が複数地形にまたがる空間表現を学習する勾配信号は乏しくなる。これが H1c および v2.1 の多地形 warm-start 実験を導入した主因である。

#### `#8 shuffled_value_map`・`#9 unconstrained_bottleneck`（アブレーション）

- **`#8 shuffled_value_map`**: `#7` と同一の $v_\phi, h_\psi$ および `sigmoid` + TV 正則化を持つが、`compute_value_map` 内で $40 \times 40 = 1,600$ セルを固定ランダム順列 `spatial_perm` で並べ替えてから $h_\psi$ へ渡す。これにより $V$ の各セル位置が実際の配置座標と対応しなくなり、空間構造が寄与しているかを検証する。
- **`#9 unconstrained_bottleneck`**: `#7` と同一のネットワーク・ボトルネック幅 $K=8$ だが、`constrained=False` とし `sigmoid` と TV 正則化を外す。制約ではなく「幅 $K=8$ のボトルネック自体」の効果を切り分ける。

---

## 4. SAEA 探索ループ・Deep Ensemble・Warm-Start の仕組み

### 4.1 探索ループ全体像

```mermaid
flowchart TD
    S["1. 初期 DoE 抽出: 全手法同一 (terrain, run_seed) + CRN 真評価"] --> L
    L{"残評価予算 > 0 ?"} -->|Yes| P["2a. アーカイブ上位40体(NSGA-II)から進化生成80 + ランダム40 = 候補プール120件"]
    P --> E["2b. Deep Ensemble (M=5) をアーカイブ全体で学習(または微調整)"]
    E --> A["2c. 獲得値 acq = mu + beta * sigma を計算し nsga2_select で上位 batch_k 件を選択"]
    A --> SIM["2d. バッチ候補を CRN seeds で真シミュレーション評価しアーカイブへ追加"]
    SIM --> L
    L -->|No| F["3. アーカイブ非劣解から NSGA-II で最大20点を選択"]
    F --> HO["4. 未使用 64 hold-out seeds で厳密再評価し HV / IGD+ / Regret 等を算出"]
```

### 4.2 Deep Ensemble と Infill 規則（§8.4）

- **Deep Ensemble ($M=5$)**: 同一アーキテクチャの 5 メンバーを異なる重み初期化・ミニバッチ順で独立に `AdamW`（`weight_decay = 1e-4`）学習し、推論時に元の目的値スケールへ戻した上で平均 $\mu$ と標準偏差 $\sigma$ を算出する。
- **Infill 規則**:
  - `uncertainty_aware`（Primary）: $\text{acq} = \mu + 1.0 \cdot \sigma$（楽観的上側信頼限界を 2 目的それぞれに適用し、2 目的 `nsga2_select` で非劣かつ混雑距離の大きい `batch_k` 点を選択）。
  - `prediction_only`（感度分析）: $\beta = 0.0$（予測平均 $\mu$ のみで選択）。

### 4.3 スクラッチ SAEA vs Warm-Start SAEA（H1c / v2.1）

| 学習モード | 初期化 | オンライン更新（各 iteration） | 標準化の扱い |
|---|---|---|---|
| **スクラッチ SAEA**（v1 Primary / v2 Primary） | 毎反復ランダム初期化 | 全アーカイブで `25 epochs`, `lr = 1e-3`（batch 32） | 現在のアーカイブ統計量で毎回正規化 |
| **Warm-Start SAEA**（v1 H1c / v2.1） | 複数訓練地形のオフラインデータで事前学習済み（40〜50 epochs）の Deep Ensemble をコピー | 事前学習チェックポイントから `15 epochs`, `lr = 3e-4`（batch 32）で微調整 | **事前学習時の `y_mean, y_std, agg_mean, agg_std` を固定維持**し、予測ヘッドの校正を保つ |

### 4.4 CRN と予算配分（§8.5）

- **CRN（共通乱数）**: 同一 `(terrain, run_seed)` において、初期 DoE の候補集合および各候補を評価する `train_combat_seeds` を比較手法間で共有し、モデル間の比較分散を抑える。
- **予算配分の対比**: 候補数重視 `candidate_heavy`（Primary）と評価 seed 数重視 `seed_heavy`（感度分析：1 候補あたり seed 数を増やしてモンテカルロ推定ノイズを下げる）を用意している。

---

## 5. 評価指標の仕組み

### 5.1 オンライン最適化品質（64 hold-out seeds 再評価、§9.3・§10）

探索で得た最終候補（最大 20 点）を未使用の 64 hold-out seeds で再評価し、その非劣解集合 $A$ と高密度近似された参照 Pareto front $R$ を比較する。

- **Hypervolume (`holdout_hypervolume`, ↑)**: 事前に凍結した参照点 $r_{\text{ref}}$ を下限として、$A$ が目的空間上で支配する領域の面積（厳密 2D 階段積分で計算）。`hv_gap = max(ref_hv - hv, 0.0)`。
- **IGD+ (`holdout_igd_plus`, ↓)**: Ishibuchi et al. (2015) による修正逆世代距離。各参照点 $z \in R$ から最も近い獲得解 $a \in A$ までの不足分（最大化問題なので正規化空間で $\max(z - a, 0)$ のユークリッド距離）の平均。収束性と被覆性を同時に測る。
- **Additive Epsilon Indicator (`holdout_epsilon`, ↓)**: すべての参照点 $z \in R$ を支配する（$a + \varepsilon \ge z$）ために $A$ へ加える必要がある最小の正規化加算量 $\varepsilon$。
- **Pareto Regret (`holdout_pareto_regret`, ↓)**: 21 本の均等重みベクトル $w \in \{(0,1), (0.05, 0.95), \dots, (1,0)\}$ ごとに正規化理想点 $[1,1]$ からの拡張チェビシェフ距離（$\rho = 0.05$）の最小値を $A$ と $R$ で求め、その差 $\max(\text{best}_A(w) - \text{best}_R(w), 0)$ を重み平均した値。
- **Objective Diversity Spread (`holdout_diversity`, ↑)**: 正規化空間における $A$ の非劣解の端から端までのスパン $\lVert a_{\max} - a_{\min} \rVert_2$ に、隣接点間距離の均一性係数 $1 / (1 + \text{std}(\text{step\_lengths}))$ を掛けた値（H3 用指標）。

### 5.2 オフライン代理モデル品質（Phase 3 / H2）

- **nRMSE (↓)**: 固定の正規化幅で割った 2 目的の合算 RMSE（`norm_rmse`）。
- **Spearman $\rho$ (↑)**: 目的値ごとの順位相関係数。
- **Pairwise Dominance Accuracy (↑)**: 任意の 2 候補 $(i, j)$ について、真の目的空間での Pareto 優越関係（$i \succ j$, $j \succ i$, 非比較）とモデル予測上の優越関係が一致した割合。
- **Top-k Recall (↑)**: 正規化 2 目的平均スコアの上位 $k=20$ 件のうち、予測上位 $k$ 件と重なった割合。
- **Local nRMSE (↓)**: 真の非劣解集合上の候補のみに限定した nRMSE。

---

## 6. 統計的検定・仮説体系・H5 空間介入検証

### 6.1 検証的仮説と探索的分析

- **検証的仮説（事前登録・多重比較補正対象）**:
  - **H1**（確定地形, `#7 > #5`, HV）: 空間ボトルネック構造が直接空間 CNN を上回るか。
  - **H1b**（全評価地形, `#7 > #6`, HV）: **主張ゲート**。学習型価値マップが手作り解析的価値マップを上回るか。未採択なら学習型価値マップの探索優位性は主張しない。
  - **H1c**（v1 H1c, `#7 - #5` 差のデータ量 $N$ 依存）: $N \in \{100, 400, 1600\}$ の増加に伴いボトルネック優位差が縮小するか。
  - **H3 IUT**（全評価地形, `#7` vs `#5`）: (i) IGD+ 非劣 かつ (ii) Diversity 優位が同時に成立するか。
  - **H4**（OOD 地形, `#7` vs `#5`, HV および Pareto Regret）: 未知地形族への汎化性能。
  - **v2.1 転移検定**（未知 3 地形 × 4 比較: `#7_warm > #5_warm`, `#6_warm`, `#4_warm`, `#4_scratch`, 計 12 検定）。
- **探索的分析（検定族外）**:
  - **H2**: オフライン予測精度指標とオンライン最適化 HV の相関構造。
  - **H5**: 局所地形介入に対する `#7` の予測変化の整合性検査（内部妥当性）。

### 6.2 検定手法の仕組み（§9）

- **対応あり Wilcoxon 符号順位検定**（`wilcoxon_signed_rank_two_sided`）: 同一 `(terrain, run_seed)` の CRN で対応づく `36 runs` ペアの差に対して両側検定を実施（タイ補正付き正規近似、連続性補正 `-0.5`）。採択には `p_holm < 0.05` **かつ** 期待方向への差（`median_diff > 0`）の双方を要求し、逆方向の有意差も隠さず報告する。
- **Holm-Bonferroni ステップダウン補正**（`holm_adjust`）: 検定族内の $m$ 個の $p_{\text{raw}}$ を昇順に並べ、順位 $r$（1 始まり）に対し $\min(1, \max_{k \le r} (m - k + 1) p_{(k)})$ で調整 $p_{\text{holm}}$ を算出する（v1/v2 Primary は $m=20$、v2.1 は $m=12$）。
- **効果量 Vargha-Delaney $A_{12}$**（`vargha_delaney_a12`）: $P(X > Y) + 0.5\,P(X = Y)$。`0.5` が無差、`0.71` 付近が検出力計算で目標とした中〜大の効果量。
- **H3 Intersection-Union Test (IUT)**:
  - 成分 (i) 非劣性検定: $\text{IGD+}_{\#5} + \delta$ と $\text{IGD+}_{\#7}$ の差で検定（マージン $\delta = 0.5 \times \text{SD}(\text{IGD+}_{\#5,\text{pilot}})$）。
  - 成分 (ii) 多様性優越性検定: $\text{Div}_{\#7}$ vs $\text{Div}_{\#5}$。
  - 合接判定: $p_{\text{IUT}} = \max(p_{\text{NI}}, p_{\text{div}})$。両成分が期待方向に有意でない限り採択されないため、$\alpha$ の 2 分割は不要。

### 6.3 H5 空間介入整合性の内部妥当性検査（Phase 5）

「`#7 learned_value_map` の中間表現が地形の物理的変化を適切に反映しているか」を目的値レベルで検証する仕組み：

1. **24 件の局所介入**（`build_h5_interventions`）: 3 種類 × 追加・除去 × 各 4 座標 ＝ 計 24 通りの地形改変 $\Delta t_j$（`cover`［半径 1.1, `hit_multiplier=0.45`］、`high_ground`［ガウス山 $\sigma=1.3$, 高さ `1.2`］、`rough_slope`［高周波凹凸 $\sigma=1.4$, 振幅 `1.6` / 平坦化］）。
2. **真の変化量 $\Delta f_j$ とモデル予測変化量 $\Delta \hat{y}_j$**: 20 個の配置に対して、介入前後の真シミュレーション平均（16 hold-out seeds）の差 $\Delta f_j$ と、学習済み `#7` アンサンブルの平均予測差 $\Delta \hat{y}_j$ を 24 介入分算出する。
3. **整合性指標と 2 種類の対照条件**: 24 介入にわたる $(\Delta f_j, \Delta \hat{y}_j)$ の **Spearman $\rho$** および **符号一致率** を計測し、以下 2 つの対照と比較する。
   - **対照 (a) 空間シャッフル (`control_a_shuffled`)**: 推論時に $v_\phi(t)$ 出力の 1,600 セルをランダム置換し、`override_vmap` として $h_\psi$ に渡す。
   - **対照 (b) 他地形マップ流用 (`control_b_foreign`)**: 対象地形とは無関係な `terraced_fortress_ood` から計算した $v_\phi$ 出力を固定流用して $h_\psi$ に渡す（$\Delta \hat{y}_j \equiv 0$ に近い基準）。
4. **10,000 回 Permutation Test**（`_permutation_test_diff`）: 24 介入の $\Delta f_j$ の並びを 10,000 回ランダム置換し、観測された指標差 `metric(true, proposed) - metric(true, control)` 以上になる割合を $p$ 値とする（減衰バイアスの下界として報告）。

---

## 7. v1・v2・v2.1 実験設定の横断比較

| 項目 | v1 (`surrogate_v1`) | v2 (`surrogate_v2`) | v2.1 (`surrogate_v21`) |
|---|---|---|---|
| ルール版 | `rules version 1.1` | `rules version 1.2`（LOS 遮蔽時 1 歩再配置） | `rules version 1.2` |
| ユニット編成 | 2v2（`vanguard`, `marksman`） | 3v3（`vanguard`, `marksman`, `flanker`［`hit_and_run`］） | 同左 |
| 配置グリッド | 片側 5×5 = 25 セル（`min_sep=0.70`） | 片側 6×6 = 36 セル（`min_sep=0.60`） | 同左 |
| 決定変数（探索空間） | 味方 2 体 + 敵 2 体（90,000 通り） | 味方 3 体のみ（42,840 通り） | 同左 |
| 敵配置条件 | 最適化変数 | 地形適応型の 2 固定敵布陣（Pattern A 北 / B 南） | 同左 |
| 2 目的対 | `(damage_avoided, speed_neg_ticks)` | `(net_durability_margin_vs_north, ..._vs_south)` | 同左 |
| `placement_grid` / `agg_features` | `(4, 40, 40)` / 24 次元 | `(9, 40, 40)` / 36 次元 | 同左 |
| オンライン予算 (Primary) | `150 × 4 seeds` = 600 trials（DoE 30 + batch 10×12） | `100 × 12 trials` [北6+南6] = 1,200 trials（DoE 25 + batch 10×7 + 5） | `40 × 12 trials` = 480 trials（DoE 10 + batch 10×3） |
| 事前学習 / 転移データ | H1c: 2 訓練地形族 × 各 1 インスタンス（N∈{100,400,1600}） | Phase 3: 2 訓練族 × 4 インスタンス（オンラインはスクラッチ） | 6 訓練専用族 × 4 インスタンス = 4,800 候補 → 完全未知 3 族へ転移 |
| 主な検証対象 | 6 地形（確定 4 + OOD 2）× 9 手法 × 36 runs | 同左（`#4`〜`#9` + `#1`〜`#3`） | 未知 3 地形 × 6 手法（`#1`, `#4_scratch`, `#4/#5/#6/#7_warm`）× 36 runs |
