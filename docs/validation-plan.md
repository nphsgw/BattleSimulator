# 妥当性検証計画

Rules version 1は、決定論的検査、metamorphic検査、統計検査、性能検査の
すべてに合格した場合にのみ受け入れる。

- 入力検査: 厳密なscalar型、必須・未知field、有限float、正のunit数・解像度・
  半径、正しく並んだbounds、閉じたenum値、cross-field不変条件
- 厳密一致検査: 同一入力・seed・version、状態量の範囲、終了理由、
  result schema、event schema
- Metamorphic検査: Composite登録順、team label交換、world全体の平行移動、
  一貫して尺度変更したflat micro scenario
- 統計検査: 固定seed集合で結果が退化しないこと、Wilson信頼区間、
  scenario family単位のpartition、保存したbaseline分布
- 戦術micro検査: 孤立したduelでのdamage単調性、cooldown周期、相打ち、
  line-of-sight、cover、collision、objective占有

baselineは2種ある。`tactical-v1.json` は配置固定のduel(32 seed。B1側の射撃を
ほとんど通さないため範囲が狭い)、`tactical-v1-stochastic.json` は対称な3v3
(`Red`(陣営A)3体と `Blue`(陣営B)3体、HP 30、damage 10、accuracy 60、miss 20、range 3、
speed 1、radius 0.3、bounds (-10,10,-10,10)、一様配置 [-8,-2]/[2,8]、`max_ticks=40`、
seed 0..31)である。
`tactical-v1-stochastic.json` のseed 0..31は、対称なscenarioなのに team 0 が7勝、team 1 が14勝
(未決着11)である。同じscenarioを400 seed (0..399) で実行すると team 0 が141勝、team 1 が
169勝、未決着90で、両側二項検定 p=0.125 (勝敗が決した310件を対象)となり、有意な順序・
陣営バイアスは見られなかった。32 seedの偏りは標本の揺らぎとして扱う。
いずれも勝敗・未決着・終了理由の件数は完全一致、`mean_ticks` は `np.isclose` の
既定許容差で照合する。再生成は、意図した意味変更でrules versionを更新した後に、
`tests/test_tactical.py` の該当テストと同じ手順でseed 0..31を実行して値を書き換える。
`tests/baselines/` 配下のbaselineは変更検出器であり、モデルが現実を表現する
証拠ではない。意図した意味変更によってbaselineが動く場合はrules versionを
更新する。

reference Python kernelでは、200-unit battleを含む完全なテストスイートについて、
CIの初期性能予算を30秒とする。この予算を超えるdataset workloadでは、並列実行や
kernel最適化を追加する前にbenchmarkを行う。

### reference kernelの実測性能(2026-11-03)

最適化の前に現状を記録する。単一run、プロファイラなしの壁時計時間であり、
マシン負荷で変動する目安である(Python 3.14.4, NumPy 2.4.3, WSL2 Linux, 単一スレッド)。
条件: 各陣営 n unit、位置は一様分布、`max_ticks=50`、`stalemate_ticks=50`、
line_of_sight・collision・slope_movementは既定の有効、全unit同一能力。

| 総unit数 | 実行tick | 合計(秒) | 1 tickあたり(ms) |
|---|---|---|---|
| 10 | 50 | 0.12 | 2.5 |
| 20 | 50 | 0.37 | 7.3 |
| 50 | 50 | 1.09 | 21.7 |
| 100 | 50 | 3.36 | 67.2 |
| 200 | 50 | 10.78 | 215.7 |

- 1 tickあたりの時間はunit数のほぼ2乗で増える(10→200unitで約86倍)
- 200 unit(各陣営100)をcProfileで見ると、約85%が `_resolve_collisions`
  (unit対のPython二重ループ)である。次が `_height` と `_has_line_of_sight`
- 外挿(最適化前、未測定): 200 unitが100 tick続くと1 trial約22秒、1万trialで約60時間
  (1 tick 0.216秒 x 100 tick x 10,000 trial)

衝突解決の最適化後(同じ条件・同じマシン。結果は最適化前とビット単位で同一。ただし相対変位が1 tickあたり約 `1e6` 未満の範囲で、
それを超えると元の二重ループ自体が `b*b - 4ac` の桁落ちで不安定になり、枝刈り版と
食い違うことがある):

| 総unit数 | 実行tick | 合計(秒) | 1 tickあたり(ms) |
|---|---|---|---|
| 10 | 50 | 0.11 | 2.2 |
| 20 | 50 | 0.20 | 4.0 |
| 50 | 50 | 0.44 | 8.8 |
| 100 | 50 | 0.87 | 17.4 |
| 200 | 50 | 2.01 | 40.2 |

- 200 unitで約5.4倍になった。`_resolve_collisions` は、衝突・重なりが起こり得ない組を
  ベクトル演算で除き、残る組に元のスカラー式を元の順序で適用する。結果が変わらないことは、
  元の実装を参照として残した `tests/test_collision_equivalence.py` で検査する
- 最適化後の200 unitプロファイルでは、`_height` と `_has_line_of_sight` が支配的で、
  衝突解決は全体の約13%である。外挿(未測定): 200 unitが100 tick続くと1 trial約4秒、
  1万trialで約11時間。次の高速化は、地形の高さ参照とLOS標本化が対象になる
- この記録は最適化の根拠であり、`collision=False` での性能は測っていない

現在、外部calibration dataは利用できない。代理モデルの予測を現実世界の推定値と
解釈する前に、明示的なcalibration dataset、provenance、測定誤差、許容parameter
範囲、holdout基準を追加する。それまでは、代理モデルをrules version 1の
emulatorとして記述し、現実の戦闘について妥当性確認済みのモデルとは扱わない。

代理モデルの評価と報告では、次を守る。

- 代理モデルの性能は、保持したscenario family（OOD partitionを含む）で報告し、
  学習に使ったseedや同一familyの結果だけで汎化を主張しない
- 代理モデルの予測を採用する前に、適用範囲内の代表scenarioで元のsimulatorを
  再実行して再評価する。適用範囲外の入力は、外挿であることを明示する
- 実装不具合と統計的な揺らぎを区別する。試行・seed・scenario familyを
  結果の良し悪しで選別せず、除外する場合は基準を事前に固定して記録する
- 図表には単位、sample数、信頼区間または分散、比較条件を示す

静的型検査と入力検証は欠陥検出器であり、モデル妥当性の証拠ではない。上記の
決定論的検査、metamorphic検査、統計検査、baseline検査、外部calibration検査を
置き換えるものではない。

## テストの妥当性と証拠

テストスイートが成功することは必要条件だが、それだけでは新しいテストが妥当で
あることを示さない。挙動変更またはバグ修正のために追加する各テストは、次の
いずれかへ追跡可能でなければならない。

- `docs/` に記載されたruleまたはcontract
- 最小再現ケースを伴う、過去に観測されたfailure
- 適用条件が文書化された、明示的な不変条件

実装前に変更作成者は、検証する主張、その主張の根拠、テストが拒否すべき代表的な
誤実装を1件以上、関連する非対象を示す。仕様の大部分を重複して記載することなく、
テスト名、近接コメント、または変更説明によってこの追跡可能性を維持する。

期待値は、検査対象のproduction pathから独立させる。小さなscenarioから手計算した
値、固定したcontract例、または独立したreference実装を優先する。同じproduction
helperを呼び出したり、テスト内に同じ制御フローを再現したりして期待値を計算しては
ならない。mockとfixtureによって、正しさを主張する対象の挙動そのものを置き換えては
ならない。

バグ修正では、まず不正な挙動に対して再発防止テストが失敗し、修正後に成功する
ことを示す。それ以外の重要な挙動変更では、実行可能な場合、焦点を絞った
fault injectionまたはmutationを1件以上用いて検出能力を示す。適切なsimulation
mutationには、seedの無視、登録順の反転、境界比較の変更、非有限値の受理、
subsystem間でのrandom-number generator共有、終了理由またはversion fieldの欠落が
含まれる。一時的なmutationは必ず元へ戻し、commitしてはならない。

Mutation scoreとlineまたはbranch coverageは診断指標であり、モデル妥当性の
合格基準ではない。生存したmutationは分類し、意味のあるものには不足している
テストを追加する。同値なmutationまたは主張の対象外である場合は、その理由を
文書化する。完全なmutation analysisは初期の30秒テスト予算へ含めず、必要に応じて
対象を限定したjobまたはscheduled jobとして実行する。

## テストレビュー記録

重要なテスト変更のレビュー記録では、次の問いに回答する。

1. どの挙動を主張し、それはどこに規定されているか
2. 期待結果をどのように独立して導出したか
3. どの境界値、不正入力、または不変条件を検査するか
4. どの代表的な誤実装によってテストが失敗することを確認したか
5. 統計テストでは、どの固定seed、sample数、統計量、許容差を使用し、
   その根拠は何か
6. このテストが意図的に保証しない挙動は何か

現在の実装をそのままsnapshot化するだけのテスト、実行が完了したことだけを
assertするテスト、検査対象を過剰にmockするテスト、test orderまたはglobal random
stateへ依存するテスト、failureを消すためだけにassertionを弱めたテストは
レビューで拒否する。

最新のリポジトリ全体の棚卸し、対象を限定したmutation結果、mutation toolの判断は
`docs/test-validity-audit.md` に記録する。
