# Dataset Raw Export Design (実装済み)

このメモは、代理モデル用datasetの入力表現を「集約特徴量」から「損失なく復元できる
生データ」へ改めた際の設計記録である。現行の契約は `docs/dataset-contract.md` を正とし、
以降の節は判断の経緯として残す(「提案」「未決事項」の記述は当時のもの)。

## 決定(2026-11-06、ユーザー確認済み)

1. `input_*` と `scenario_features` をdataset行から削除し、dataset schemaを `2.0` にする。
   `BattleResult.scenario_features` は公開APIとして残し、result schemaは `1.0` のままとする。
2. 地形配列は `<output>.terrain.npz` に `trial_id` をキーとして保存する。
3. イベントログは任意とし、既定では出力しない(`include_events=True`)。
4. team IDの割り当て(unit DBの行順)は変えず、`scenario_json` に `team_id` を記録して
   `scenario_id` に含める。rules versionは `1.1` のまま、baselineは動かない。

## 実装時に判明し、決めたこと(ユーザー確認済み)

- **`scenario_id` がseedで変わっていた**: 配置がboundsを広げると、広げた後のboundsが
  IDに入っていた(既定配置の8 seedで6種類)。設定時のboundsを使う形へ改め、trialで
  実際に使った値は `resolved_bounds` に記録する。
- **`trial_id` に `resolved_bounds` を含める**: 同じ `Battle` で再実行した際に
  拡張後の範囲により結果が変わる場合でも `trial_id` が衝突しないよう、`trial_id` の
  入力に `resolved_bounds` を含める。
- **`scenario_id` の定義**: `scenario_json` のSHA-256にした。そのためrules versionは
  `scenario_id` に含まれない(`trial_id` には含まれる)。`rules.version` は入力として
  受け付けない方針(`docs/current-spec.md`)を維持する。
- **復元可能な範囲**: `scenario_json` と `seed` での再現を保証するのは `replayable` が
  真の行だけで、`simulate_k` の行は対象外とする。根拠は `docs/dataset-contract.md`。
- **DB非依存の復元**: 能力値を行に持つため、scenario入力へ `units` を追加した。
- **非正方形の地形が非決定的だった**: `smooth_noise` が `dim_y > dim_x` の配列の外を読み、
  同じseedでも値が変わり、NaNにもなっていた。読み取りを配列内へ循環させて修正した。
  配列内に収まっていた読み取りの値は変わらない(正方形と `dim_x > dim_y`)ため、
  rules versionは `1.1` のままとする。行と列の取り違え自体は、地形の値が変わるので残している。
- **地形の型**: 本書の見積りのfloat32ではなく、実際はfloat64で、shapeはtrialごとに変わりうる。

## 背景

`docs/dataset-contract.md` (dataset schema `1.0`) の入力列は、全unit・全チームを
混ぜた平均だけである。例: `mean_hp`, `mean_damage`, `mean_range`。実装は
`Battle._scenario_features()` ([battlesim/_battle.py](../battlesim/_battle.py)) と
`result_to_record()` ([battlesim/dataset.py](../battlesim/dataset.py)) の
`input_*` 列である。

## 問題

1. **非対称性が消える(実行で確認済み)**: HPを team A=200 / team B=50 と
   team A=50 / team B=200 で入れ替えた2つのscenarioは、`mean_hp` が同じ 125.0 に
   なり、勝者は逆になる。同じ入力特徴量に正反対のラベルが付き、`input_*` からは
   勝者を学習できない。
2. **入力を復元できない**: 行に入るのは `scenario_id` (SHA-256) と上記の平均だけで、
   ハッシュから入力は復元できない。結果と入力が対応づかない。
3. **乱数で決まった入力が残らない**: `simulate_k(randomize=...)` や `run_batch` では
   配置と地形がseedの関数になる。再実行すれば得られるが、学習のたびにsimulatorを
   回す必要がある。実際に使われた配置座標と地形高さ配列は記録されない。
4. `docs/research-background-and-hypotheses.md` §12.2 は、地形高さ配列、初期配置座標、
   cover、objectiveの生データをdatasetへ保存する機能を「新規に必要」としている。

## 方針(ユーザーの意見と合意済み)

- 特徴量化は代理モデルを作る側が設計する。simulatorは、出せるデータを損失なく
  出すことに責任を持つ。
- simulatorは、順序・座標系・単位・来歴の契約を保証する。生データが出ても、
  並びが登録順などで不安定だと、代理モデルが順序の影響を学習してしまうため、
  これは特徴量設計ではなく決定論性の契約に属する。

## 提案(合意前の案。確認が必要)

### 1. 入力(必須、損失なし)
- 行に、正規化したscenario全体のcanonical JSON(armies、unitの能力値、doctrine、
  bounds、rules、cover、objective、地形のform・解像度・seed関連)を保存する。
  `scenario_id` はこのJSONから決まる値として残す。
- その trial で実際に使われた、unitごとの初期配置座標を保存する。
- その trial で実際に使われた地形高さ配列を保存する。配列は大きい
  (100x100 float32で約40KB)ため、行に埋め込まず別ファイルに置き、`trial_id` で参照する。

### 2. 出力(生データ)
- チーム別結果は現状どおり `team_results` JSON に保存する。
- イベントログは任意で出力できるようにする(標準で出すかは未決)。
  `Battle.simulate_k()` は現在 `record_events=False` で走る。

### 3. 派生特徴量
- simulatorは持たない。現在の `input_*` (全体平均)は誤解を招くため削除する。
  `scenario_features` JSON も、上記1に置き換えるか整理する。

### 4. 順序と座標系の契約
- unit・チームの並びは stable ID で固定し、登録順・配列順に依存させない。
- 座標系・単位(1 tick = 1秒、距離は一貫した任意単位)を契約に明記する。

## 未決事項(ユーザーに確認する)

1. 上の3区分でよいか。特に全体平均の `input_*` を削除し、正規化scenario JSONと、
   地形・配置の別ファイルへ置き換える方針でよいか。
2. 地形配列の別ファイルの形式(`npz` か Parquet か)と、イベントログを標準で出すか。
3. dataset schemaを `2.0` に上げるか、追加のみで旧列を非推奨にするか。
   (リポジトリ外に生成済みdatasetは無いと確認済みなので、`2.0` で整理する案が自然。)
   `DATASET_SCHEMA_VERSION` と `RESULT_SCHEMA_VERSION` ([battlesim/contracts.py](../battlesim/contracts.py))
   のどちらを上げるか、結果schemaも変えるかを決める。

## 実装前に確認が必要な既知の論点

- **team ID の割り当て規則**: `allegiance_int` は
  `pd.factorize(df["Allegiance"])` ([battlesim/_utils.py](../battlesim/_utils.py)) で作られ、
  unit DBの**行の並び**で決まる。DBの行順を変えるとチームIDが入れ替わる。
  生データの出力順をteam IDに依存させるなら、この規則を契約に明記するか、
  ラベル順など順序に依存しないキーを使うかを決める。
- **Compositeの正規順序**: `_scenario_id` と unit識別子の序数は
  `Battle._canonical_group_order()` ([battlesim/_battle.py](../battlesim/_battle.py))で
  決まる(陣営、unit名、明示配置、配置分布、AI、doctrine weights、unit数)。解決済み。
  正規化scenario JSONを出力するときは、同じ順序を使うこと。
  なお、独自の `PositionSampler` は `repr()` が実行ごとに同じ文字列を返す必要がある。
- 地形の再現: `Terrain.generate(rng=streams.generator("terrain"))` で生成される。
  生成関数やnoiseのパラメータがscenario JSONに十分入っているか確認する。
- `Battle.simulate_k()` / `run_batch()` で、trialごとにresolved配置と地形を
  どう取得・保持するか(メモリと速度)。

## 受け入れ基準(案)

テストの期待値は、手計算または独立したreferenceから導出する
(`docs/validation-plan.md`)。

- **復元**: 行のscenario JSONから `BattleScenario.from_mapping()` で再構成し、
  同じseedで実行すると、同じ `trial_id` と結果になる。
- **非対称性**: HPを入れ替えた2つのscenarioのexport入力が異なり、チーム別に
  読み取れる(今回の問題の再発防止)。
- **順序中立**: Composite登録順を入れ替えても、exportされる入力・出力が同一
  (並びを含む)。unit DBの行順の扱いは上記の論点で決めた規則に従う。
- **resolved入力の一致**: 保存した配置座標と地形配列が、そのtrialで実際に使われた値
  と一致する(isolated micro scenarioで手計算できる配置を用いる)。
- **整合**: 別ファイルの地形が `trial_id` で引け、欠損・重複があれば
  `validate_results` 相当の検査で検出される。現行の `validate_results` が見るのは
  結果単位の `trial_id` の重複までで、地形ファイルの欠損・重複を見る検出コードはない。
  検出コードを広げるか別の検査にするかは、raw exportの実装時に決める。
- 既存の `make check` が通り、`docs/dataset-contract.md` / `docs/model-contract.md` の
  更新が同じ変更に含まれる。

## 非目標

- 特徴量(集約・正規化・ラベル対称化・自陣営と相手陣営の相対表現)の設計。
- 離散配置グリッドや配置可能セル集合(`research-background` §12.2 の別項目)。
- 地形参照とLOSの高速化。衝突解決は最適化済みで、200 unitの1 tickは約0.04秒
  (`docs/validation-plan.md` の実測性能を参照)。大規模dataset生成の前に再度検討する。
