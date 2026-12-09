# 時間スケール棚卸し(#487 第1段)

基準: `rebuild/develop` @ 81e7907。パス:行は上記コミット時点。コードは変えていない(観測と文書のみ)。
この表の定数と「呼び出し元がない」という主張は `tests/test_timescale_inventory.py` が固定している。
そのテストが落ちたら、表が古くなった合図なので、定数または呼び出し元と一緒にこの表を直す。

PHILOSOPHY §10 の区別: この文書は「いまどうなっているか」の台帳であり、人間の認知に近づける設計の主張ではない。
動的な安定化(第2段)はここに含まれない。

## 読み方

- 分類: **速い** = 秒〜数ターン、**中間** = 数ターン〜数日、**遅い** = 数週間以上、または更新が人間/運用者の操作で起きるもの。
- 「動く経路」= `suzka/` 内の本番コードに呼び出し元があるか。**呼び出し元なし**は、定数は存在するが本番では発火しないという意味
  (テスト・scripts・frontend は見ていない。`suzka/` の grep のみ)。
- 「未確認」は確かめていない点。推測で埋めていない。

## 棚卸し表

| Domain | 更新の仕組み | レート・減衰・上限 | 動く経路 | 分類 |
|---|---|---|---|---|
| Emotion: valence / arousal | Chat 1 ターンごとに appraisal へ近づく(`update_from_appraisal`)。時間経過で休止値へ指数回復(`advance_to`) | 応答率 0.4/ターン(`body/emotion_engine.py:106`、既定 `config/schema.py:147`)。回復率 valence 0.01 / arousal 0.02 **毎秒**(`emotion_engine.py:109-110`, 式 `:234-235`)= 時定数 100 秒 / 50 秒。休止値 0 | Chat 内で `advance_to()`(`runtime/main_loop.py:1342`)→ `update_from_appraisal`(`:1350`)。アイドル回復タイマーは `emotion.timer_enabled`(既定 False、`config/schema.py:145`、`api/server.py:1610`)。本番設定の写しにも指定なし(未確認: 実機) | 速い |
| Emotion: optimal_loss | 測定ターンごとの指数移動平均 | 率 `emotion.decay_rate` = 0.05(`config.yaml:22`、`main_loop.py:480`)。名前は decay だが回復ではなく適応率 | Chat 内 | 中間 |
| Appraisal 較正(surprisal の基準) | Welford 法の平均・分散。重みは 1/n で、窓も忘却もない | 件数上限 2^63-1(`limits.py:7`、`cognition/surprisal_calculator.py:240-`)。経験が増えるほど基準が動かなくなる(暗黙の減速) | Chat 内で毎ターン | 中間→遅い |
| Attention | 候補ごとの habituation / inhibition / 連続回数。時間ではなく refresh 回数で動く | habituation +0.05(注目)/ −0.025(非注目)/回(`attention/policy.py:123-124`, `:221`)。inhibition は回復のみ −0.025/回(`:125`, `:237`)。最大ペナルティ 0.15 / 0.5(`:121-122`)。注目上限 16 | Chat 内 refresh(`main_loop.py:1830`、`attention/system.py:436-437`)。**inhibition を増やす経路は `suzka/` に見つからない**(初期 0 で回復しか呼ばれない)ので、0.5 の上限は発火しない | 速い |
| Working Memory | 参照項目の活性。毎ターン減衰し、閾値未満は忘れる。再想起で加算 | 減衰 0.15/ターン、忘却 <0.1(`runtime/working_memory.py:194` の既定値)。再活性 +0.2(`:40`)。容量 32(`config.yaml:34`)。検索のたびに activation=1.0 で入る(`main_loop.py:1390` 付近) | Chat 内 `working_memory.advance()`(`main_loop.py:1379`) | 速い(再想起なしなら約 6〜7 ターン) |
| ConversationTrace(#417) | 直近ターンの参照。R=exp(−Δt/S)(実時間)。驚きと再想起で安定度 S が増える | S 基準 1 時間、上限 168 時間、驚き係数 2.0、再想起 0.5、二重再想起 2.0、忘却 R<0.2、原文表示 R≥0.5、1 Context 20 件(`runtime/conversation_trace.py:66-`、既定 `config/schema.py:198-`)。`enabled` の既定は False(リポジトリの `config.yaml`)。本番設定の写しでは true(`~/suzka-exp/prod-config.yaml:156-157`。実機は未確認) | 有効時は Chat 内 | 中間(時間〜1 週間) |
| Memory: Episodic / Semantic(DB1/DB2) | 追記。検索は類似度 top-k(DB1 5 / DB2 5、`config.yaml:28-29`) | **減衰・忘却なし**。`archived` を立てる `_archive_episodic`(`memory/dual_memory_system.py:614`)の呼び出しは旧 `consolidate_to_legacy_semantic`(`:607`)だけで、本番の呼び出し元は見つからない(未確認: テスト以外の参照は上記 2 箇所のみ) | 追記は Chat 内 | 遅い(固定) |
| Journal(証拠の保管) | 古い区間をアーカイブへ移す | 30 日(`runtime/journal_compaction.py:30`、`config.yaml:96`)。これは**保管上限であって忘却ではない**(#381) | 運用 | 遅い |
| Experience | 追記専用。revision で再評価・訂正・置換・撤回の意図を持てる | revision 上限 32(`experience/records.py:29`)。salience は新奇性と感情変化から決定論的(`:445`) | 作成は Chat 内。revision の発行元は、`ExperienceRevisionIntent` を作る箇所が復元用のデコーダ 1 つ(`memory/experience_participant.py:242`)のみで、**新規の再評価を起こす呼び出し元は見つからない** | 遅い(固定) |
| Motivation | 証拠で作成・強化(`apply_evidence`)。時間減衰・満足・レビュー・撤回は別メソッド | 強化: 1 証拠の gain = 重み(Experience 0.30 等、`motivation/system.py:101`)×salience×confidence、上限 0.35(`:1627`)。persistence 増分上限 0.2(`:1688`)。減衰尺度 30 日×(1+9×persistence)、persistence は 365 日(`:90-91`, `:1836`)。満足 0.25 / レビュー 0.25 | `apply_evidence` は R16 の source owner だけ(`r16/source_owner.py:257`。R16 ドライバが本番で有効かは未確認)。**`decay` / `satiate` / `review` / `retire` に本番の呼び出し元はない**(`:1807`, `:1890` ほか)。つまり本番では時間減衰が発火せず、強さは証拠で上がる一方 | 遅い(名目)。実際は単調増加 |
| Goal / Commitment | 離散のライフサイクル。期限(deadline)を持つ | 数値のレートなし。1 領域 32 件(`motivation/common.py:65` 付近、R13_MAX_RECORDS_PER_DOMAIN)。revision 履歴 8 | R16 の goal_owner / commitment_owner 経由で、人間のレビューを伴う(詳細は未確認) | 遅い(離散) |
| Value | 1 回の更新量の上限 `allowed_update_rate×(1−stability)×(1−protectedness)×negotiability`、1 イベント合計 0.10、極性反転は反対証拠 3+ceil(3×protectedness)回 | 式 `identity/value_system.py:1567-1574`。イベント予算 `:140`。反転閾値 `:1588`。`config.yaml` の seed では care = 0.05×0.2 = **0.01/回**、honesty = 0.04×0.15 = **0.006/回** | **この式を使う `apply_updates` / `apply_update` / `admit_self_value` に本番の呼び出し元はない**(下記「Value の呼び出し元」)。本番で Value を動かすのは運用者 API の freeze / unfreeze / rollback / origin-review / seed-adopt だけ | 遅い。本番ではほぼ静的 |
| Belief | 提案・採択・訂正・置換・撤回・失効のメソッドはある | **更新レートの概念自体がない**。confidence は record ごとの固定値。revision 上限 32(`belief/records.py:83`)、record 上限 256(`belief/system.py:38`) | `suzka/` で Belief を変更する呼び出しは見つからない(`belief/system.py` 内の定義のみ。`main_loop` / `agent_state` は検証と復元だけ) | 遅い。本番では静的 |
| 自己モデル / 物語 / 関係(R15) | 離散のイベント。物語は S1→S2 の 1 回だけ。二度目は拒否(#463) | 数値のレートなし。物語の revision は 1 か 2 のみ(`r15/continuity_state.py:104`)。上限: 自己主張 32、物語主張 32、episode 64、revision 64(`r15/common.py:22-30`) | 関係は Chat 内の scoped 観測(`main_loop.py:1370`)。自己モデル・物語は境界レビュー経由。R15 が本番で有効かは未確認 | 遅い(離散) |
| Adapter / 学習 | 採択・学習・評価・承認・有効化・rollback は人間の CLI | 評価閾値: 能力 −0.10、質問率 +0.50、境界 0、privacy 0(`learning/adapter_evaluation.py:91-99`)。旧 SLEEP の選別: arousal>0.7 または \|valence\|>0.6(`learning/sleep_consolidation.py:245`)。`qlora.dry_run: true`(`config.yaml`) | SLEEP は API 手動実行のみ(`api/routes/sleep.py:23`。タイマー呼び出しは見つからない)。有効化は人間のみ | 最も遅い(離散・人間起点) |

## Value の呼び出し元(確認した内容)

`suzka/` 全体を grep した結果(2026-12-09、`rebuild/develop` @ 81e7907):

- 上限式を含む `ValueSystem._candidate_delta`(`identity/value_system.py:1567`)の呼び出しは `apply_updates`(`:1673`)の中だけ。
- `apply_updates`(`:1617`)を呼ぶのは `apply_update`(`:1748`)、それを呼ぶのは `update`(`:1755`)だけ。`admit_self_value` ← `admit_value` / `admit`(`:1556`, `:1564`)も同様に `value_system.py` の中で閉じている。
- `ValueSelfAdmission`(これを作らないと `apply_updates` は呼べない)を `suzka/` で構築する場所は `identity/value_system.py` の外にない(`identity/__init__.py` は再エクスポートのみ)。構築しているのは `tests/` の 9 箇所。
- 本番で Value に触れる経路は `runtime/main_loop.py:1176-1223` の `freeze` / `unfreeze` / `rollback` / `adopt_seed` / `review_origin` で、呼び出し元は運用者 API の `api/routes/values.py`(freeze / unfreeze / rollback / origin-review / config-seeds adopt)。
  これらは更新レート上限を使わない運用者の操作(一部は strength を直接変える可能性があるが、未確認)。
- 結論: **更新量上限式は存在するが、本番の Chat・自己採択の経路からは到達できない**。本番の Value の strength は、運用者が操作しない限り動かない(「ほぼ 0 の変動」が基準値になるはず)。
  `tests/test_timescale_inventory.py::test_no_production_caller_of_value_update_path` がこの状態を固定している。呼び出し元が現れたら失敗する。

Belief と Motivation の時間減衰も同じ形で固定している(`test_no_production_caller_of_belief_mutation` / `test_motivation_time_decay_has_no_production_caller`)。
この grep は `suzka/` の `.py` だけで、動的な呼び出し(getattr 等)は見ていない。

## 計測 CLI

```
python -m suzka.runtime.timescale_report --state-dir <.suzka のコピー> [--json]
python -m suzka.runtime.timescale_report --wal-dir <state_wal のコピー>
```

- 必ず**コピー**に対して実行する。読み取り専用(ファイルを書かず、chmod もせず、ハッシュ連鎖の検証もしない。コピーの計測であって復旧ではない)。
- 入力は StateWAL の保持世代(`private/state_wal/generations/*.jsonl`)。各 transition は 1 イベント後の AgentState 全体を持つので、連続する 2 つのスナップショットの差が「そのイベントが動かした量」になる。
- 出力は件数と大きさ(絶対変化量の平均・最大・変化した回数)のみ。id も文章も出さない。イベント種別(chat / emotion_tick / その他)ごとに集計する。
- 計測できる Domain: Emotion、Working Memory、ConversationTrace(V11)、Appraisal 較正、Attention、Motivation、Goal、Commitment、Value、Belief、関係・物語・自己モデル(R15 は revision と件数のみ)。
  スナップショットのスキーマに無い Domain は「not in these snapshots」と出し、0 とは区別する。
- **計測できない Domain**(AgentState の外にあり、新しい計装なしには変動を測れない):
  Episodic / Semantic(Chroma)、Experience ストア、Journal、Adapter レジストリ。これらは本 CLI の対象外で、計装も足していない
  (想起の記録は別担当の想起台帳の仕事)。
- 窓は短い。WAL は 32 transition **または** 8 MiB(`DEFAULT_ROLLOVER_BYTES`)のどちらか先に達した時点で世代を切り替え(`runtime/wal_rollover.py:35-36`)、保持は最大 3 世代。したがって「およそ最近 64〜96 イベント」は**上限**で、transition が大きいと実際はもっと短い。保持世代には、連続していない boot-anchor 世代が含まれることがある(その境目は `discontinuities` に数え、直前のスナップショットとの差は取らず、その世代の baseline から測り直す)。
- イベント間の経過時間(`elapsed_seconds`)は直前の transition の `created_at` からの差。連続する世代の境目をまたぐ最初の 1 ステップも、前の世代の最後の transition から測る。窓の最初のステップと、不連続(boot-anchor)の直後の最初のステップは、直前の transition がなく、baseline の `created_at` は世代を開いた時刻で前のイベントの時刻ではない(使うと間隔を短く見積もる)ので、**経過時間の統計から除外**し、`unmeasured_elapsed`(text 出力では「steps without elapsed time」)に件数を出す。その 1 ステップの Domain の変化量は測る。
  「ターンあたり」は Chat イベントの集計で、アイドルの emotion_tick は別の群になる。世代の境目でスキーマが変わる(V7→V11 など)と、
  その 1 ステップは追加された項目が「added」に数えられる。
- 合成フィクスチャでのみテスト済み(`tests/test_timescale_report.py`)。実データでの分布は未取得。

## 未確認

- 本番の設定・状態(`/opt`、`/etc`、本番の `.suzka`)は読んでいない。表の「本番」は `config.yaml` と、設計ダイジェスト時点の設定の写し(`~/suzka-exp/prod-config.yaml`)に基づく。
- R15 / R16 ドライバが本番で有効かどうか。Goal / Commitment / 自己モデル / 物語の実際の更新頻度。
- 運用者 API の `adopt_seed` / `rollback` が strength をどう変えるか(レート上限の対象外であることまでは確認)。
- テスト・scripts・frontend 内の呼び出し(grep は `suzka/` のみ)。
