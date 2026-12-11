# Simulation Rules

## Purpose
このファイルは、戦闘シミュレーションの独自仕様を定義する正本とする。
現行実装の詳細仕様は `docs/current-spec.md` を参照する。

## Current Rule Baseline
- rules version `1.2` は、2 次元、離散時間、unit 単位の agent-based model とする
- 1 tick は 1 秒、距離は任意の一貫した距離単位、速度は距離/tick とする
- 攻撃は hitscan とし、弾丸の飛翔時間と弾薬は扱わない
- 本書の「legacy」は、`Battle` が使わない低レベル API
  `simulation.simulate_battle` の旧挙動を指す。rules version の識別子ではない
- 独自仕様を追加したら、このファイルに明記する

## Current Explicit Rules
- `Terrain(form=None)` は「地形なし」を意味し、高低差補正のないフラット地形として扱う
- グループ単位の初期ターゲット割り当てでは、ターゲットは敵配列内の相対位置ではなく `M` 全体の unit index を保持する
- 選択した陣営の内部 ID が 0 始まりの連番でなくても、ターゲット探索と戦闘を実行できる
- 現在のターゲットが死亡した場合は、その時点で生存している敵だけから再選択し、同じ tick の行動には新しいターゲットへの距離と高低差を使う
- `Composite.init_ai` は初期ターゲット選択に、`Composite.rolling_ai` は対象死亡後の再選択に使用する
- rules version `1.1` の実効射程はunitの `Range` とし、legacy AIだけ
  `range * ((z^2 / 3) + 1)` を維持する
- 射程内の命中率は `acc * (1 - dodge) * (1 - 0.5 * distance / effective_range)` とし、距離係数は射手直上で 1、射程限界で 0.5 とする
- legacy `aggressive` の5%前進判定と命中判定には独立乱数を使う。
  rules version `1.1` に5%強制前進はない
- データベース列 `Miss` は後方互換のため名前を維持するが、意味はそのユニット自身のミス率ではなく、攻撃対象になったときの回避率 `dodge` とする
- legacy の各 tick は unit index 昇順の逐次解決とする
- rules version `1.1` の各 tick は開始時 snapshot から判断し、移動後に攻撃を
  予約して tick 終了時に一括反映する。相打ちは有効とする
- 同距離時の target tie-break に配列 index を使用せず、stable unit IDを使う。
  `random` doctrineだけtargeting subsystem seedを使う
- rules version `1.1` の `hit_and_run` は、現在のtargetに対し速度と射程がともに
  厳密に大きい場合だけ後退・横移動を行い、そうでなければ `aggressive` と同じ動作とする
  (詳細は `docs/current-spec.md` の `hit_and_run`)
- `hit_and_run` が境界で直接後退できないときの横移動は、2つの候補のうち敵から
  遠い方を選び、同距離なら `x`、次に `y` が大きい方を選ぶ
- 敵へ接近するときは射程境界を移動上限とし、移動線分の交差判定で
  高速unit同士の通り抜けも防ぐ
- rules version `1.2` で `line_of_sight` が有効なとき、現在targetが射程内かつ
  通常の移動意図が無い(後退も射程外接近もしない)にもかかわらず、tick開始時
  snapshot で target への line-of-sight が遮蔽されている場合、unit は視線を
  確保するための 1 ステップ再配置を試みる:
  - target 方向単位ベクトル $\hat{d}$ と直交単位ベクトル $\hat{n} = (-\hat{d}_y, \hat{d}_x)$
    から、前進 $\hat{d}$、斜め前 $(\hat{d} \pm \hat{n}) / \sqrt{2}$、横 $\pm \hat{n}$ の
    5 方向を候補とし、速度・上り勾配補正(`slope_movement`)・戦場 `bounds` クリップを
    適用した移動先を得る(実移動量が `1e-9` 以下の候補は除外)
  - 各位置の最大遮蔽超過量 `max_obstruction` を、line-of-sight と同じ標本点列における
    `max(0.0, max_k (terrain_z(p_k) - sight_z(p_k)))` と定義する
  - 振動を防ぐため、有効候補は (a) 移動後に射程内かつ LOS が通る、または
    (b) `(max_obstruction, distance_to_target)` が現在位置より辞書順で厳密に改善する
    候補に限定する(同点許容差は `rtol=1e-7, atol=1e-9`)。有効候補が無ければ移動しない
  - 有効候補の中から、(1) 射程内かつ LOS が通る、(2) `max_obstruction` が最小、
    (3) `distance_to_target` が最小、(4) 方向ランク(前進 > 斜め前 > 横)、
    (5) 左右対称ペアの同点は `stable_id & 1 == 0` なら $+\hat{n}$ 側、そうでなければ
    $-\hat{n}$ 側、の辞書順で 1 つを選ぶ
- 返却フレームは初期状態を frame 0 とし、各 tick の解決後の状態を追加する。最大 tick 到達時も最後の更新結果を含める
- 命中時のダメージは `damage * (((z_i - z_j) / 2) + 1)` とする。`z_i` は
  攻撃者、`z_j` は対象の地形高さで、rules version `1.1` では結果を 0 未満にしない
  (下限 0)。legacy は下限を設けない。同じ tick の複数命中は合算して適用する
- 装甲がダメージを吸収した後の `armor` は 0 未満にせず、超過ダメージだけを HP に適用する
- ユーザー指定の戦場 bounds は最小範囲として維持し、初期配置が外側にある場合だけ該当方向へ拡張して警告する
- scenarioでunitごとの `initial_positions` を明示した場合は分布からの配置生成を
  行わず、指定座標をframe 0へ使用する。明示配置はunit数と同数、有限値、かつ
  scenario bounds内でなければシミュレーション開始前に拒否する
- 明示配置はscenario IDへ含め、placement乱数の対象として記録しない
- 戦場座標から地形配列の tile index へ変換するときは、両端の座標を有効な index 範囲へ対応させる
- 関数から生成した一定高の地形は、正規化後のフラット地形として扱い、`NaN` を生成しない
- `close_weak` は候補敵間で距離と残存耐久力 (`max(hp, 0) + max(armor, 0)`) をそれぞれ 0..1 に正規化してから重み付けする
- ユニット数値は有限値とし、`HP > 0`, `Armor >= 0`, `Damage >= 0`, `Accuracy` と `Miss` は 0..100、`Movement Speed >= 0`, `Range > 0`,
  `Attack Interval >= 1`, `Radius > 0` を満たす
- 戦闘開始時の初期ターゲット選択と、対象死亡後の再選択は、`close_weak` と
  `highest_threat` で同じscoreを使う(正規化は線形距離。二乗距離では正規化しない)
- 同点とは、score同士が相対 `1e-7` かつ絶対 `1e-9` 以内(`numpy.isclose`)で
  等しいことをいい、初期選択と再選択で同じ許容差を使う。同点はstable unit IDで決める
- `highest_threat` のscoreは、各doctrine weightを合計で割って正規化してから
  distance、durability、expected damage、objective importanceに掛ける。
  objective importanceはobjectiveが無ければ0で、初期選択にも同じ式を使う
- threat scoreはdistance、durability、expected damage、objective importanceを
  0..1へ正規化し、Compositeの非負doctrine weightsで合成する
- 既存データセットでの基本シミュレーションは継続して動作することを優先する

## Planned Next Rules
- 独自ユニットを追加するときは、既存ステータス列で表せる範囲から始める
- 独自 AI を追加するときは、既存 AI と同じ入力契約を維持する
- 将来 initiative を追加する場合は明示的な入力特徴量とし、配列順を使わない
- 可視化とアニメーションの詳細方針は `docs/visualization-rules.md` に分離して記録する

## Rules to Record Here
- 本書に未記録の規則が見つかった場合はここへ列挙し、記録後に上の節へ移す
- ランダム性の扱いのうち、subsystem 名と trial ID は `docs/model-contract.md` に
  記録済み。本書にはそれ以外の規則を追加する

## Version History
- `1.1` → `1.2`(意味変更あり。`1.1` と `1.2` の結果・dataset行を混ぜない):
  - `line_of_sight` 有効時に、射程内で現在targetへの視線が遮蔽されているunitが
    その場で膠着せず、5方向候補から視線確保・遮蔽超過量最小化・距離短縮の辞書順で
    1ステップ再配置するルールを追加した(`stable_id` ベースの決定論的左右タイブレーク)
  - `1.1` の結果はLOS遮蔽が発生しない場合も `1.2` の `trial_id` と一致しない
    (`rules.version` を含むため)。意図した区別である
- `1.0` → `1.1`(意味変更あり。`1.0` と `1.1` の結果・dataset行を混ぜない):
  - `hit_and_run` は、現在のtargetに対し速度と射程がともに厳密に大きい場合だけ
    後退・横移動を行い、そうでなければ `aggressive` と同じ動作になった
    (`1.0` は優位でなくても後退していた)
  - 戦闘開始時の初期ターゲット選択の `close_weak` は、距離の二乗ではなく線形距離を
    正規化する。`highest_threat` はobjective項を含み、doctrine weightsを合計で
    正規化する(`1.0` は欠いていた)
  - `1.0` の結果は上記の経路を使わない場合も `1.1` の `scenario_id` /
    `trial_id` と一致しない(`rules.version` を含むため)。意図した区別である
  - `BattleRules.cover_hit_multiplier` を削除した(計算に使われていなかった)
  - 同じ陣営・unit名・配置でAI(`init_ai` / `rolling_ai` / `decision_ai`)や
    doctrine weightsだけが違うCompositeを登録順で入れ替えても、`scenario_id`、
    unitの識別子と乱数キー、結果が変わらない。Compositeの正規順序は陣営、unit名、
    明示配置、配置分布、AI、doctrine weights、unit数の順で決める。
    チーム別のHP・armor合計と空間的分散は、stable ID順に集計する
    (float32の加算順が配列位置に依存しないようにするため)
  - 重なりの補正(soft separation)は、unit対をstable ID順に訪れて加算する。
    密集配置で1 unitが複数と同時に重なるとき、加算順が配列位置(登録順)に依存して
    1 ulp単位で位置が変わっていたため、`move` イベントの順序、陣営別の移動量合計、
    `scenario_features` の平均もstable ID順に計算する。結果の差は浮動小数点の丸めのみ
  - 初期ターゲット選択の同点許容差を、`numpy.isclose` の既定値(相対 `1e-5`)から
    戦闘中の再選択と同じ相対 `1e-7`・絶対 `1e-9` に揃えた
  - 開発中、`1.1` へ更新する前のコミット(e04e522〜d0a9521)は `1.0` を名乗りつつ
    `hit_and_run` と初期ターゲットが `1.1` の意味だった。外部datasetは無いため影響しない

## Change Policy
- シミュレーション結果が変わる変更は、実装前または同時にここを更新する
- 後方互換を壊す場合は、その理由を記録する
- `Battle.simulate()` の frame 戻り値と `Battle.simulate_k()` の DataFrame 戻り値は
  rules version 1.2 でも維持し、構造化結果は `Battle.result_` へ追加する
- 再現性の保証範囲は、同一 battlesim、Python、NumPy の版と同一 platform 上とする
  platform や依存ライブラリをまたぐ bit 単位一致は保証しない

## Termination And Outcome

- `objective`: 単独陣営が objective zone を連続 `capture_ticks` tick 以上占有した
  (ちょうど `capture_ticks` tickで成立する)
- `mutual_destruction`: 生存陣営が0になった
- `elimination`: 生存陣営が1つになった
- `stalemate`: HP、armor、位置、objective progress に変化が無い連続tick数が
  `stalemate_ticks` 以上になった(ちょうど `stalemate_ticks` tickで成立する)
- `timeout`: `max_ticks` に達した
- 同じ tick で複数の条件を満たす場合は、上の列挙順(`objective` が最優先、
  `timeout` が最後)で判定する
- winner は team ID の tuple とする。未決着・相打ちは空、同tickに別objectiveを
  達成した場合は複数を許す(複数になりうるのは `objective` のみ)。複雑な同盟はrules version 1.2では扱わない

## Spatial Rules Version 1

- 移動補正は移動元から移動先への標高勾配で計算する
- line-of-sight は attacker と target の間を地形上で標本化し、線形補間した
  視線より地形が高い場合に遮蔽とする
- unit は `Radius` を持ち、移動線分の接触時刻で停止した後、残る重なりを
  soft separationで解消する
- armor は rules version 1.2 では damage を先に吸収する追加耐久値として維持する
- objective は円形 zone とし、単独陣営が占有して必要 tick を満たした場合に勝利する
