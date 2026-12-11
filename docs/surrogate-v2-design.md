# Surrogate Model Experiment Design (v2)

本書は、v1 実験（[surrogate-v1-report.md](surrogate-v1-report.md)）および原因診断（Step 1・Step 2）で特定された 3 つの構造的課題を解消するための、代理モデル実験 v2（`experiments/surrogate_v2/`）の問題設定・仕様・パイロット検証ゲートを定める。

基本仮説・統計検定規則（H1, H1b, H1c, H3 IUT, H4, H2, H5、Holm 補正、対応あり Wilcoxon、Vargha-Delaney A12、Deep Ensemble、パラメータ数統制 ±10%）は [research-background-and-hypotheses.md](research-background-and-hypotheses.md)（改訂版 v3）を継承し、以下を v2 の変更点として固定する。

---

## 1. v1 からの変更点（3 つの原因診断への対応）

| 項目 | v1 (`rules 1.1`) | v2 (`rules 1.2`) | 変更根拠 |
|---|---|---|---|
| シミュレーター | `rules version 1.1` | **`rules version 1.2`** | `chokepoint_ood`（未決着 86.1%）/`ridge_flank`（73.4%）の LOS 遮蔽膠着を 1 ステップ視線再配置で解消 |
| 決定変数 | 味方 2 体＋敵 2 体（計 4 体） | **味方（Team 0）3 体のみ** | 敵を不利位置へ押し込む自明解を排除し、`random_search` による容易な飽和（96.8〜100%）を解消 |
| 編成・グリッド | 2v2 × 片側 25 セル (5×5) | **3v3 × 片側 36 セル (6×6)** | 探索空間 $36 \times 35 \times 34 = 42,840$ 通りを確保しつつ参照 Pareto front 近似可能性を維持 |
| 敵（Team 1）配置 | 最適化変数 | **地形適応型の 2 固定敵布陣（Pattern A: 北側防御 / Pattern B: 南側防御）** | 1 候補に対して 2 つの対立する敵布陣へ同時最適化し、自然な空間トレードオフと探索難易度を確保 |
| 目的対 | `(damage_avoided, speed_neg_ticks)` | **`(net_durability_margin_vs_north, net_durability_margin_vs_south)`** | 無傷敗北・速敗解を構造的に排除し、天井張り付きのない連続かつ高安定な 2 目的 Pareto front を形成 |
| 評価 seed 数 | Primary `k = 4` (`150×4`) | **Primary `k = 6` seeds / 布陣（計 12 trials/候補、`100×12` = 1,200 trials/run）** | `net_durability_margin` は `k = 6〜8` で対 64-seed $\rho \ge 0.90〜0.95$ と高安定 |
| 訓練地形多様性 | train 2 族 × 各 1 インスタンス | **train 2 族 × 各 4 インスタンス（計 8 地形インスタンス）** | v1 レポート §8 の知見を反映し、warm-start / 空間表現学習時の過適合を抑制 |
| H5 介入整合性 | `valley_scattered_cover` 1 地形 | **3 地形（`valley_scattered_cover`, `ridge_flank`, `chokepoint_ood`）** | 膠着解消後の複数地形で空間介入整合性を検証 |

---

## 2. 3v3 固定ユニット構成（両陣営対称）

各陣営は役割の異なる 3 ユニットを編成する（`vanguard`, `marksman`, `flanker`）。

| ロール | HP | Armor | Damage | Acc | Miss | Speed | Range | Interval | Radius | `init_ai` / `rolling_ai` / `decision_ai` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vanguard` | 55 | 10 | 18 | 78 | 10 | 1.35 | 1.7 | 1.0 | 0.35 | `nearest` / `close_weak` / `aggressive` |
| `marksman` | 32 | 4 | 22 | 76 | 12 | 1.10 | 4.3 | 1.5 | 0.30 | `weakest` / `weakest` / `aggressive` |
| `flanker` | 40 | 5 | 17 | 78 | 16 | 1.70 | 2.6 | 1.1 | 0.30 | `highest_threat` / `close_weak` / `hit_and_run` |

- `flanker` は `vanguard` に対して速度・射程とも厳密に優位であるため、`rules version 1.2` の `hit_and_run` が発動し、3 ロール間の戦術的相性（前衛の壁・高所射手・側面遊撃）が成立する。
- ユニット合計耐久力（1 陣営あたり）: `initial_durability = (55+10) + (32+4) + (40+5) = 146.0`。

---

## 3. 離散配置グリッドと固定敵守備布陣

- 戦場範囲: `bounds = (0.0, 10.0, 0.0, 10.0)`, `terrain_resolution = 0.25`（40×40 グリッド）。
- 配置可能セル（各陣営 6×6 = 36 セル、`min_unit_separation = 0.65`）:
  - Team 0（味方・決定変数）: `x ∈ {0.8, 1.44, 2.08, 2.72, 3.36, 4.0}`, `y ∈ {1.0, 2.6, 4.2, 5.8, 7.4, 9.0}`
  - Team 1（敵・固定条件）: `x ∈ {6.0, 6.64, 7.28, 7.92, 8.56, 9.2}`, `y ∈ {1.0, 2.6, 4.2, 5.8, 7.4, 9.0}`
- 候補表現: `Team0Placement(vanguard_idx, marksman_idx, flanker_idx)`（互いに異なる 3 セル、空間サイズ 42,840）。
- **2 つの固定敵守備布陣（決定論的・地形適応型）**:
  各地形インスタンスの `team1_cells` を北側（`y > 5.0`、Pattern A）と南側（`y < 5.0`、Pattern B）に分け、各側で重複なく 3 セルを割り当てる（同点は最小 cell index）:
  1. `b_marksman`: `z(cell) + 0.5 * in_cover(cell)` が最大のセル（高所・カバー優先）
  2. `b_vanguard`: 未占有セルのうち、`x + 0.3 * |y - (5.0 ± 2.0)|` が最小のセル（前方防衛）
  3. `b_flanker`: 未占有セルのうち、`0.5 * in_cover(cell) + 0.2 * |y - 5.0| - 0.1 * |x - 7.0|` が最大のセル（側面カバー・遊撃）

---

## 4. 確定 2 目的対（敗北・非決着非優遇・連続・高安定）

単一敵布陣に対する勝利条件付き目的（`decisive_speed`, `victory_preservation` 等）は予備診断で `win_rate` と $\rho = 0.89 \sim 0.99$ の強正相関を示し Pareto front が 1〜2 点へ縮退した。一方、2 固定敵布陣（Pattern A 北側防御 / Pattern B 南側防御）に対する **`net_durability_margin`** は全 4 ゲートを通過したため、v2 の確定目的対として採用する（すべて最大化方向）：

1. **`net_durability_margin_vs_north`**:
   Pattern A（北側敵布陣）との CRN 戦闘における `(味方残存HP+Armor - 敵残存HP+Armor) / initial_durability` の seed 平均。
2. **`net_durability_margin_vs_south`**:
   Pattern B（南側敵布陣）との CRN 戦闘における `(味方残存HP+Armor - 敵残存HP+Armor) / initial_durability` の seed 平均。

- 味方が圧倒的に勝つほど `+1.0` に近づき、敗北は負値、無傷の objective 敗北でも `<= 0.0` に抑えられるため縮退端点は発生しない。
- 最終再評価および参照 Pareto front 近似には、探索・学習と完全に分離した **64 hold-out combat seeds（各布陣 32 seeds）** を用いる。

---

## 5. Phase 1 パイロット検証ゲート

本実験（Phase 2〜5）へ進む前に、パイロット実験（`max_ticks = 80`, `stalemate_ticks = 25`）で以下を実測し、全ゲートの合否を記録する：

1. **Gate 1（膠着解消）**: 6 地形（確定 4 + OOD 2）すべてで `stalemate` 率 ≤ 15%、平均未決着率 ≤ 20%。
2. **Gate 2（縮退解排除）**: 選定目的対の Pareto front 上で、敗北率 > 50% の解が端点を占有しないこと。
3. **Gate 3（探索難易度）**: ランダムサーチ（100 候補）の平均 HV 到達率が、パイロット母集団（400 候補）HV の 95% 未満であること（v1 の 96.8〜100% からの明確な難化）。
4. **Gate 4（seed 安定性）**: 選定目的対の両目的について、64-seed 真値に対する `k ∈ {4, 8, 12}` の Spearman $\rho$ を計測し、`k = 8` または `k = 12` で $\rho \ge 0.85$ を達成する最小 `k` を Primary 予算配分へ凍結する。
