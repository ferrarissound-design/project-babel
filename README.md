# PROJECT BABEL

架空文明の未知言語を、限られた証拠からどこまで妥当に解読できるかを調べる研究システム。
高得点を演出することではなく、**再現可能な証拠で「どこまで分かり、どこから分からないか」を示す**ことが目的。

- 研究ダッシュボード（GitHub Pages）: `docs/` を公開する（下の「公開方法」参照）
- 研究計画（実装前に事前登録）: [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)
- 研究報告書（結果から自動生成）: [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md)
- 発見した問題と対応: [docs/ISSUES.md](docs/ISSUES.md)
- 初見言語の投入方法: [external/README.md](external/README.md)
- API不要の画像→記号候補・反復パターン解析: [docs/VISION.md](docs/VISION.md)
- 画像認識の定量評価・正解転写の作り方: [docs/VISION_EVAL.md](docs/VISION_EVAL.md)（v1）、[docs/VISION_EVAL_V2.md](docs/VISION_EVAL_V2.md)（v2）、[docs/VISION_EVAL_V3.md](docs/VISION_EVAL_V3.md)（v3: 行の過剰分割の原因と improved-v3）、[docs/GROUND_TRUTH.md](docs/GROUND_TRUTH.md)
- 実画像の評価手順（画像を受け取ったら）: [docs/REAL_IMAGE_STUDY.md](docs/REAL_IMAGE_STUDY.md)
- 実在言語（UD を換字）での評価: [docs/REAL_LANGUAGES_RESULTS.md](docs/REAL_LANGUAGES_RESULTS.md)、動詞のクラスの探索: [docs/VERB_CLASS_STUDY.md](docs/VERB_CLASS_STUDY.md)、対訳があるときの実在言語の評価: [docs/REAL_PARALLEL_RESULTS.md](docs/REAL_PARALLEL_RESULTS.md)
- v1.2〜v1.8 のまとめ（自分を疑う関門の重ね方、外部データで分かったこと・分からないこと）: [docs/SYNTHESIS_v1.2-v1.8.md](docs/SYNTHESIS_v1.2-v1.8.md)
- 対訳照合で正しい主語・述語・目的語が候補から落ちる段階の診断: [docs/CANDIDATE_AUDIT.md](docs/CANDIDATE_AUDIT.md)
- 次期A〜E方式の比較・採用判定・独立検証の状況: [実験計画](docs/PREREG_ROLE_RECOVERY.md)、[結果](docs/ROLE_RECOVERY_RESULTS.md)、[凍結後の再現手順](docs/ROLE_RECOVERY_REPRODUCTION.md)
- 本当にある構造と、認識の誤りが作った構造の区別（認識方式をまたぐ検証、転写の比較）: [docs/ROBUST_STRUCTURE.md](docs/ROBUST_STRUCTURE.md)
- 意味を使わない構造発見（反復・境界・文法的な規則の仮説）: [docs/STRUCTURE.md](docs/STRUCTURE.md)、評価結果: [docs/STRUCTURE_RESULTS.md](docs/STRUCTURE_RESULTS.md)

## 重要な注意

生成器と解読器は同じAIが設計した。内部テストの成績は、完全な未知言語への一般化を証明しない。
独立初見テストは正解公開前の初回予測を対象に、内部評価と別に集計する。得点と対象は研究報告書に記載する。

## 構成

```
babel/generator/    言語と記録文の生成（正解を保持）
babel/decipher/     解読器（generator / evaluate を import しない。テストで強制）
babel/evaluate/     採点（予測と正解を比較する唯一の場所）
babel/experiments/  実験ランナーと採点表
babel/report/       ダッシュボード用 JSON と報告書の生成
babel/structure/    構造発見（意味・辞書・対訳を使わない。翻訳しない。generator / evaluate を import しない）
babel/structure_eval/ 構造発見の評価（生成器・正解・母集団オラクル。解析器には記号列だけを渡す）
babel/vision/       画像→記号候補（既存の方式 baseline と比較用の方式）、正解転写の形式、評価器、アノテーション UI
babel/vision_eval/  画像認識の評価（人工画像と正解、方式の比較、構造解析への影響の実験。認識器には画像のパスだけを渡す）
babel/external.py   初見コーパスの予測台帳（上書き禁止）
docs/               静的サイト（HTML/CSS/JS が docs/data/*.json を表示）
external/           投入コーパス・予測・台帳・正解・採点
research/           問題記録・限界・検証記録（サイトと報告書の元データ）
results/            実験結果
tests/              テスト
```

コアの解読器は Python 標準ライブラリのみで動く（外部API・LLM不要）。オプションの画像解析のみ OpenCV/NumPy をローカルにインストールする。

## v5.0 実験版　証拠の連鎖・反証・撤回

```bash
python -m babel chain examples/v5/target.json --reference examples/v5/source.json --out out/knowledge.json
```

[研究報告と使い方](docs/CHAIN_V5.md) · [事前登録](docs/V5_PROTOCOL.md) · [研究画面](docs/chain.html)

親の検証文書を子の検証から除き、根拠が失われた仮説を再計算する。最終試験では意味正解数の改善が確認できず、従来のコマンドは維持した。

### v5.1 追加試験　文書対応と競合語の検査

`chain --contrast` で資料群ごとの偶然の共起と競合候補の差を検査できる。新しい19書338章では v5.0 と同じ意味11正解・2誤答・34保留。誤対応4試行も両版で検出ゼロのため既定は変更していない。

[試験結果と再現方法](docs/CONTRAST_V51.md) · [事前登録](docs/V51_PROTOCOL.md) · [比較画面](docs/chain.html#contrast)

### v5.2 追加試験　異綴りと文字欠損の照合

`chain --witnesses` は同言語の別版で支持された綴りを注記する。最終22書では別版との不一致3,259箇所のうち1,178箇所を説明できた。新たな語義の発見は0件。原文と辞書は維持する。

[照合の条件・結果・使い方](docs/WITNESS_V52.md) · [事前登録](docs/V52_PROTOCOL.md) · [研究画面](docs/chain.html#witness)

### v5.3　写しの照合と行ずれの復元

`python -m babel realign examples/v53/source.json examples/v53/copy.json --out out/links.json` で、共通の記号列から文書対応と行の分割・結合・隣接交換を調べる。人工的な欠落や入れ替えを含む最終試験で2,334組のうち2,332組を復元。語義の評価とは分けている。

[使い方・実験結果](docs/REALIGN_V53.md) · [事前登録](docs/V53_PROTOCOL.md) · [研究画面](docs/chain.html#realign)

### v5.4　文字を共有しない言語間での文書照合

`python -m babel cross-language examples/v54/left.json examples/v54/right.json --out out/pairs.json` で各行の長さから文書を照合する。日本語・スペイン語の最終試験は359章中164正解、1誤採用、194保留。行の境界と順序が保存されている資料が対象。

[使い方と限界](docs/CROSS_V54.md) · [事前登録](docs/V54_PROTOCOL.md) · [誤対応の比較画面](docs/chain.html#cross)

### v7.5　別記事の対訳で行の伸ばしすぎを検査する

新しいニュース対訳1,200記事の加工2,400例で、提案1,775件を維持。v6.8と比べて完全一致が1,027件から1,240件に増え、5語形以上のずれは62件から58件に減った。同じ資料でv7.4と比べると、完全一致も大きなずれも減った。事前の条件を満たした方式を `cross-language` の任意指定 `--guard-cuts C.json D.json E.json` に追加。既定の動作と `--pair-cuts` は維持する。

[使い方と結果](docs/GUARD_V75.md) · [事前登録](docs/V75_PROTOCOL.md) · [伸ばした行の検証](docs/chain.html#guard)

### v7.4　前後2語形で切れ目を選び直す

新しいニュース対訳1,440記事の加工2,880例で、提案2,120件を維持し、切れ目の完全一致が1,133件から1,509件に増えた。5語形以上のずれも67件から69件に増えたため、事前の採用条件に従って研究画面に限定した。

[結果と失敗分析](docs/LOCAL_V74.md) · [事前登録](docs/V74_PROTOCOL.md) · [位置の変更を確認](docs/chain.html#local)

### v7.3　移動する語は前後どちらの行に対応するか

ニュース対訳1,620記事で、別の記事から学んだ語の対応を使って保留を再検証した。加工例で正しい修正5件が復活した一方、誤答も139件復活した。うち105件は方向が合っていて正解から1〜2語形ずれていた。両方式とも採用条件を満たさず、利用者向けの判定は維持した。

[結果と事例](docs/MOVED_V73.md) · [事前登録](docs/V73_PROTOCOL.md) · [移動する語の検証](docs/chain.html#moved)

### v7.2　文学30作品で修正の保留を再検証する

OPUS Booksの英語と4言語の対訳1,486区間で、第1案比較は未加工への誤提案を54件から40件に減らした。加工2,972例の完全一致は686件から679件に減った。誤提案の削減率25.9%は事前基準の30%に届かず、利用者向けの判定は維持した。別にロシア語・ノルウェー語の聖書352章でも検証した。

[結果と出典](docs/BOOKS_V72.md) · [事前登録](docs/V72_PROTOCOL.md) · [作品ごとの比較](docs/chain.html#books)

### v7.1　元の切れ目を維持する仮説を検証する

別の書が元の位置を強く支持した場合、修正を保留する。両案と比較する方式で未加工347例への誤提案が4件から2件になり、加工694例の完全一致155件を全て維持した。一方で正解に近い提案も6件失った。誤提案の削減が事前条件の3件に届かず、利用者向けの変更は見送った。

[結果と失敗例](docs/PRESERVE_V71.md) · [事前登録](docs/V71_PROTOCOL.md) · [修正の必要性](docs/chain.html#preserve)

### v7.0　切れ目の第2候補を別の書で絞る

最終582例で、第1候補の正解は139件。別の書でも支持された第2候補を219件残すと、正解が候補に含まれる例は260件になった。追加した誤候補は98件。候補数と未加工資料への誤提案が上限を超えたため、実験結果を研究画面に掲載し、利用者向けの判定はv6.8を維持した。

[結果と失敗例](docs/ALTERNATIVE_V70.md) · [事前登録](docs/V70_PROTOCOL.md) · [第2候補の検証](docs/chain.html#alternative)

### v6.9　別の資料で切れ目を再検証する

別の書でも行頭・行末の傾向が再現し、変更幅が2語形以内のときに切れ目を変更した。新しい694例で完全一致は207件から287件に増えたが、正解から±2語形以内の例は399件から390件に減った。事前基準を満たさず、利用者向けの判定はv6.8を維持した。

[結果と失敗例](docs/REPLICA_V69.md) · [事前登録](docs/V69_PROTOCOL.md) · [切れ目の再検証](docs/chain.html#replica)

### v6.8　句読点のない資料で行の切れ目を再推定する

語間の空白だけを残した696例で、行内の隣接語を使うと完全一致が202件から230件に増えた。行頭・行末の頻度も併用すると334件に増えたが、±2語形以内が減ったため採用を見送った。任意指定の `--check-boundaries all --pair-cuts` で新旧の候補と出現回数を確認できる。

[結果と使い方](docs/LEXICAL_V68.md) · [事前登録](docs/V68_PROTOCOL.md) · [語の反復と改行](docs/chain.html#lexical)

### v6.7　行の切れ目を再推定する

参照資料で学んだ表記を使い、切れ目の完全一致が同じ696例で186件から469件に増えた。記号と数字を除き小文字に統一すると186件に戻る。表記が残る資料で `--check-boundaries all --refine-cuts` を指定すると、以前の候補と変更理由を確認できる。

[結果と使い方](docs/CUT_V67.md) · [事前登録](docs/V67_PROTOCOL.md) · [切れ目の比較](docs/chain.html#cut)

### v6.6　行の区切りと並べ替えを比較する

境界をずらした700例で、不要な行移動の提案28件中26件を取り消した。対象の行と修正方向は594例で正解し、切れ目まで一致したのは207例。`--check-boundaries all` または `moves` で候補と以前の診断を確認できる。本文は自動修正しない。

[結果と使い方](docs/BOUNDARY_V66.md) · [事前登録](docs/V66_PROTOCOL.md) · [区切りの比較](docs/chain.html#boundary)

### v6.5　別の資料で行の位置を再検証する

検出済みの乱れに限り、別の10書で再検証すると最終351章中の完全一致が297章から307章に増えた。追加28行の誤答は0件。未検出の章まで広げると誤答も増えたため、限定版だけを `--confirm-pairs` で試せる。既定動作は維持した。

[比較と失敗例](docs/CONFIRM_V65.md) · [事前登録](docs/V65_PROTOCOL.md) · [行ごとの判定履歴](docs/chain.html#confirm)

### v6.4　複雑に乱れた6行の順番を復元する

`--context-pairs` と `--restore-order` で、確かな位置だけを出し、6行とも対応が得られた場合に読む順序を提示する。最終538章で完全一致443件、誤った完全回答1件、部分回答50件、無回答44件。区間の両端の検査は正解を8件失ったため採用しなかった。

[結果と再現手順](docs/RESTORE_V64.md) · [事前登録](docs/V64_PROTOCOL.md) · [行ごとの得点差と保留](docs/chain.html#restore)

### v6.3　隣接交換と複数行の移動を区別する

`--context-pairs` と `--block-moves` で後続6行の720通りの並びを比較する。最終557章で区間移動の始点・長さ・移動量まで407件が一致した。全体を2行ずらした対照を隣接交換と誤認したのは31件から5件に減った。未加工の誤検出は3件から5件に増えた。

[結果と再現手順](docs/BLOCKS_V63.md) · [事前登録と追加登録](docs/V63_PROTOCOL.md) · [実際の加工と診断](docs/chain.html#blocks)

### v6.2　未加工と判定した行の交換を再検査する

`--context-pairs` に `--recover-swaps` を加えると、v6.1 の検査に続いて後続6行を総当たりで照合する。最終556章で交換位置の正解は463件から495件に増え、回答率は93.17%を維持した。無作為化での交換誤検出は13件から14件に増えた。

[結果と再現手順](docs/RECOVERY_V62.md) · [事前登録](docs/V62_PROTOCOL.md) · [36通りの対応を比較](docs/chain.html#recovery)

### v6.1　交換の反証を調べて保留に戻す

`--context-pairs` に `--review-swaps` を加えると、交換候補の2行と周囲の行を分けて再検査する。新しい2言語対551章で交換位置の正解320件を維持し、行順を無作為化した対照の交換誤検出は13件から4件に減った。交換の回答率は77.3%から76.8%になった。

[結果と再現手順](docs/CONFLICT_V61.md) · [事前登録](docs/V61_PROTOCOL.md) · [反証と判断履歴](docs/chain.html#conflict)

### v6.0　文脈を使って行の交換位置を診断する

`cross-language --line-audit` に `--local-context` で文書内の反復、または `--context-pairs` で別資料の行対も加える。最終373章で交換位置の正解は v5.9 の171件から319件に増えた。語順なしでは321件。行順を無作為化した対照の誤検出が6件から12件に増えたため、追加診断は任意。文書対応や辞書は変更しない。

[結果と再現手順](docs/CONTEXT_V60.md) · [事前登録](docs/V60_PROTOCOL.md) · [判定を変えた根拠](docs/chain.html#context)

### v5.9　行の破損を診断する

`cross-language --line-audit` で、右側の1行欠損・分割・結合・隣接交換の候補を調べる。元の文書対応は変更しない。最終の加工488件で種類と位置が一致したのは302件、誤答45件、保留141件。交換の誤答は44件あった。

[使い方と失敗例](docs/DAMAGE_V59.md) · [事前登録](docs/V59_PROTOCOL.md) · [診断と実際の加工](docs/chain.html#damage)

### v5.8　代わりの相手がなくても誤対応を保留に戻す

`cross-language --withdraw` は v5.7 の再検査後、後続行に複数の反証が残る組を撤回する。相手を除いた人工試験で誤答84件中30件を撤回し、正解397件を維持。新しい部分対応試験で残った自然誤答1件は撤回できなかった。既定の動作は変えず、選択式で提供する。

[結果と再現手順](docs/WITHDRAWAL_V58.md) · [事前登録](docs/V58_PROTOCOL.md) · [撤回と保持の根拠](docs/chain.html#withdrawal)

### v5.7　短い続きで文書の取り違えを見直す

`cross-language --short-recheck` は、初回12行と後続最大6行で採用済みの対応を再検査する。最終2群716章で自然誤答1件を訂正し、正解は541件から542件、保留は174件。似た文書を交換した別試験では誤答81件中48件を訂正した。自然例は1件に限られるため、任意の研究用機能として提供する。

[実験と再現手順](docs/SHORT_REVIEW_V57.md) · [事前登録](docs/V57_PROTOCOL.md) · [行の長さと訂正の根拠](docs/chain.html#short)

### v5.6　採用済みの文書対応を後続行で再検査

`cross-language --recheck` で初回の対応を見直し、変更や撤回を記録する。独露363章の初回採用274組に自然誤答がなく、訂正力の判定は保留。人工的に交換した41組では27組を訂正、6組を保留に戻し、誤答8組が残った。実験機能で、既定の照合は変更しない。

[結果と実行手順](docs/RECHECK_V56.md) · [事前登録](docs/V56_PROTOCOL.md) · [変更履歴](docs/chain.html#recheck)

### v5.5　短い文書の反復位置

`python -m babel cross-language examples/v55/left.json examples/v55/right.json --recurrence --out out/pairs.json` で、各言語内の反復位置を使って保留文書を再照合する。同じ12行断片373組で v5.4 の57正解から261正解に増加。誤採用2組は残った。

[照合方法と限界](docs/RECURRENCE_V55.md) · [事前登録](docs/V55_PROTOCOL.md) · [反復分布の比較](docs/chain.html#repeat)

## v4.4 対応する文書から2言語の語を照合する

```bash
python -m babel transfer examples/v4/transfer-source.json examples/v4/transfer-target.json --out out/transfer.json
```

同じ内容の文書に共通のIDを付けて、語順の比較と分類候補の提示を行う。[入力条件と14言語の検証結果](docs/TRANSFER_V44.md) · [照合例](examples/v4/transfer-report.md)

## v4.3 新しい文書で分類仮説を再検証する

```bash
python -m babel review examples/v4/review.json --after 2 --out out/review.json
```

先頭2文書から作った規則を後続の文書で検証し、全資料での再計算と照合する。[判断の履歴](examples/v4/review-report.md) · [候補の絞り込みと検証結果](docs/REVIEW_V43.md)

## v4.2 帳簿の数詞・周期・人名や地名の候補を調べる

```bash
python -m babel discover examples/v4/discover.json --out out/discover.json
```

[入力と検証結果](docs/DISCOVER_V42.md) · [出力例](examples/v4/discover-report.md)。分類には既知語の例を使う。周期は暦を調べる手がかりとして表示する。

## v4 対訳なしで欠けた1語を復元する

```bash
python -m babel restore examples/v4/corpus.json --out out/restore.json
```

他の文書で両隣が一致する用例を探し、反例があれば候補を撤回する。[出典と判断の履歴](examples/v4/report.md)と[入力形式・11言語での検証](docs/RESTORE_V4.md)を参照。

v4.1 では、直前と直後の2語ずつから追加候補を探し、共通の文脈を持つ語を分類できる。[例と限界](docs/RESTORE_V4.md#v41前後の文脈から追加候補と語の分類を調べる) · [出力例](examples/v4/context-report.md)

```bash
python -m babel restore examples/v4/context.json --extended --relations --out out/context.json
```

## v3 統合判定を試す

Python 3.11 以上でリポジトリのルートから実行する。外部APIは不要。

```bash
python -m babel decode examples/v3/corpus.json --v3 --out out/demo.json
```

`out/demo.md` の冒頭に統合結果、食い違いで保留した文、前後2文から推定した語義候補が出る。全件は `out/demo.json` の `v3` に保存する。
[出力例](examples/v3/report.md)も確認できる。同梱データは仕組みを試すための単純な人工言語。自分のコーパスでは入力ファイルを差し替える。
[判定方法・実在言語での成績と限界](docs/DECODE_V3.md)も参照。

## 解読エンジン v2（`python -m babel decode`）

未知言語のコーパス（任意で構造化対訳）から、語境界・接辞・役割ごとの手がかり・語彙・主語/述語/目的語・語順を推定し、
根拠・確信度・判定不能の理由つきの JSON と Markdown を書く。設計と性能: [docs/DECODE_ENGINE.md](docs/DECODE_ENGINE.md)、
旧方式との比較: [docs/DECODE_V2_RESULTS.md](docs/DECODE_V2_RESULTS.md)、事前登録: [docs/PREREG_DECODE_V2.md](docs/PREREG_DECODE_V2.md)。

```bash
export PYTHONHASHSEED=0
python -m babel generate --family KES --seed 0 --level A --out data
python -m babel decode data/KES-0-A/public/corpus.json --out out/kes.json      # out/kes.json と out/kes.md
python -m babel decode corpus.json --out out/review.json --review-anchors  # 保留文の候補を照合できた役割とともに優先順で別記（JSON の anchor_review と Markdown）
python -m babel decode corpus.json --out out/x.json --no-anchors --threshold 0.7  # アンカーなし・より厳しく
# 実在言語（PUD を換字）での再現: 開発側の測定 → 比較表
python -m babel.experiments.decode_eval --phase dev --seeds 0,1,2 --mismatch both --tag dev --out results/decode_v2/dev.json
python -m babel.experiments.decode_compare --phase dev --new v2=results/decode_v2/dev.json
```

入力は既存の public 形式（`documents[].sentences` と任意の `parallel[]`）。対訳のない文には、対訳つきの文で学んだ構造の手がかりだけで
**構造仮説**（`basis: "structure"`、意味は主張しない）を出し、対訳つきの文の結果（`basis: "translation"`）と区別する。
対訳が 20 文未満なら役割は主張しない。

組全体を保留した文でも、文字対応や反復する語彙から役割を絞れる場合は、Markdown の「保留文の手がかり」と JSON の `role_hints` に個別候補を表示する。
出現例の少ない文法特徴の影響を抑えて試すには `python -m babel decode corpus.json --smooth-grammar --out out/result.json` を使う。
[候補の読み方と8言語での検証結果](docs/ROLE_HINTS.md)

単語の末尾に役割の目印が付く場合は `--suffix-hints` で[語尾から主語・目的語の候補を探す](docs/SUFFIX_HINTS.md)。

語順を指定せずに試すには `python -m babel decode corpus.json --discover-order --no-anchors --out out/order.json` を使う。[6通りの語順と前後の目印の探索・5言語での検証](docs/ORDER_PATTERNS.md)

主語と目的語の直後にそれぞれ特有の記号が繰り返し現れる言語では、`--case-patterns --no-anchors` で[語順の追加候補](docs/CASE_PATTERNS.md)を確認できる。

固有名詞や借用語の誤対応を抑えたい場合は `decode` に `--strict-anchors` を追加する。
文字対応の学習後、事後確率が 0.99 以上の対応だけを役割推定に使う。正しい候補も減る可能性がある。
この値は文全体の正解率を表さない。`--no-anchors` とは併用できない。
[スペイン語・フランス語の開発データでの比較](docs/ANCHORS_DEV.md)では、厳格設定で誤答と正解がともに減った。

## 実行方法

```bash
export PYTHONHASHSEED=0
python -m pytest                              # 基本テスト
python -m babel generate --family KES --seed 0 --level A --out data
python -m babel decipher data/KES-0-A/public/corpus.json --out pred.json
python -m babel evaluate pred.json data/KES-0-A/secret/answer.json --public data/KES-0-A/public/corpus.json
python -m babel experiment --mode quick       # 開発シード3個（約1分）
python -m babel experiment --mode full        # 評価シード20個
python -m babel report                        # docs/data と報告書を生成
python -m babel external predict              # external/inbox のコーパスを予測
python -m babel analyze corpus.json --out analysis.json   # 構造発見（analysis.md も書く）
python -m babel structure-benchmark --split eval          # 構造発見の評価（約30分、results/structure/）
python -m babel annotate page.png --gt page.gt.json --report v/glyph-report.json   # 正解転写を作る UI
python -m babel vision-eval v/glyph-report.json page.gt.json  # 認識結果を正解転写と比べる
python -m babel vision-benchmark --split test            # 人工画像で認識方式を比べる（results/vision/）
python -m babel image-study prepare study --image IMG.png # 実画像の評価（prepare → annotate → status → evaluate → structure）
python -m babel robust-structure IMG.png --out study/robust.json   # 複数の認識方式で転写し、方式をまたいで再現する行の組を出す
python -m babel transcription-compare a.json b.json --out cmp.json # 同じ画像の2つの転写を、クラス番号に頼らずに突き合わせる
```

## GitHub Actions

| ワークフロー | 内容 | 起動 |
|---|---|---|
| `ci.yml` | 静的検査、テスト、予測台帳の改竄検査 | push / PR / 手動 |
| `experiment.yml` | コーパス生成と実験（quick / full） | push / 手動 |
| `evaluate.yml` | 評価シードでの採点表とベースライン比較 | push / 手動 |
| `report.yml` | 実験を再実行してサイトを生成し Pages に公開 | main への push / 手動 |
| `external.yml` | 初見コーパスの予測・採点を記録してコミット | `external/` への push / 手動 |

手動実行（workflow_dispatch）は、ワークフローが既定ブランチ（main）に入った後に使える。

## 公開方法（スマートフォンから可能）

1. Pull Request をマージする。
2. リポジトリの Settings → Pages → Source を **GitHub Actions** にする（`report.yml` が公開する）。
   または **Deploy from a branch** で `main` / `docs` を選ぶ（コミット済みの `docs/` をそのまま公開する）。

Pages の有効化はリポジトリ設定の操作なので、AI からは実行できない。

## シードの役割

- 開発シード 0〜4: 解読器の調整に使用
- 評価シード 100〜119: 最終報告専用
