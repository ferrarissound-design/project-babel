"""コマンドライン入口:  python -m babel <command>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="babel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="コーパスを生成（public と secret を別ディレクトリに書く）")
    g.add_argument("--family", default="KES")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--level", default="A")
    g.add_argument("--docs", type=int, default=130)
    g.add_argument("--out", default="data")
    d = sub.add_parser("decipher", help="public コーパスだけを読んで予測 JSON を書く")
    d.add_argument("public")
    d.add_argument("--out", required=True)
    lengths_cmd = sub.add_parser("cross-language", help="行ごとの長さから、文字を共有しない言語間の文書を照合")
    lengths_cmd.add_argument("source")
    lengths_cmd.add_argument("copy")
    lengths_cmd.add_argument("--recurrence", action="store_true", help="8〜14行の未対応文書で資料内の文字列反復を追加照合")
    checks = lengths_cmd.add_mutually_exclusive_group()
    checks.add_argument("--recheck", nargs=2, metavar=("LEFT", "RIGHT"),
                             help="初回の反復照合結果を両側の未使用行で再検査（同じ文書ID）")
    checks.add_argument("--short-recheck", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="初回12行の組を後続の最大6行で再検査（実験用）")
    checks.add_argument("--withdraw", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="短い続きで再検査し、代替先がなくても強い反証があれば保留に戻す")
    checks.add_argument("--line-audit", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="採用した組の後続行の欠損・分割・結合・交換を診断。対応は変更しない")
    context = lengths_cmd.add_mutually_exclusive_group()
    context.add_argument("--context-pairs", help="--line-audit で参照する別資料の対応行 JSON")
    context.add_argument("--local-context", action="store_true", help="--line-audit で文書内の反復だけを追加")
    lengths_cmd.add_argument("--ignore-order", action="store_true", help="--context-pairs で語順制約を外す")
    lengths_cmd.add_argument("--review-swaps", action="store_true", help="--context-pairs で交換の反証と周囲の対応を検査")
    lengths_cmd.add_argument("--recover-swaps", action="store_true", help="--review-swaps を含め、未加工判定でも交換の見落としを検査")
    lengths_cmd.add_argument("--block-moves", action="store_true", help="--recover-swaps を含め、区間移動と複雑な乱れを検査")
    lengths_cmd.add_argument("--restore-order", action="store_true", help="--block-moves を含め、複雑な乱れの確かな行対応と復元順を出す")
    lengths_cmd.add_argument("--confirm-pairs", help="--restore-order を含め、別資料の対応行 JSON で検出済みの乱れだけ再検査（実験）")
    lengths_cmd.add_argument("--check-boundaries", choices=("all", "moves"),
                             help="--confirm-pairs と併用し、行の区切りを全候補または行移動案だけで検証")
    cuts = lengths_cmd.add_mutually_exclusive_group()
    cuts.add_argument("--pair-cuts", action="store_true", help="--check-boundaries の切れ目を資料Aの隣接語から再推定")
    cuts.add_argument("--guard-cuts", nargs=3, metavar=("C", "D", "E"),
                      help="--check-boundaries の位置を別資料C・D・Eの対応行 JSON で再検証（v7.5）")
    cuts.add_argument("--refine-cuts", action="store_true", help="--check-boundaries の切れ目を資料Aの表記から再推定")
    lengths_cmd.add_argument("--prior-links", help="--withdraw または --line-audit の初回対応 JSON")
    lengths_cmd.add_argument("--out", required=True)
    align_cmd = sub.add_parser("realign", help="共通の記号列から写しと原資料の対応候補を検査")
    align_cmd.add_argument("source")
    align_cmd.add_argument("copy")
    align_cmd.add_argument("--out", required=True)
    chain_cmd = sub.add_parser("chain", help="v5 仮説の連鎖・独立検証・撤回履歴を JSON に保存")
    chain_cmd.add_argument("public")
    chain_cmd.add_argument("--reference", help="文書IDが対応する参照側 JSON")
    chain_cmd.add_argument("--previous", help="比較する前回の知識 JSON")
    chain_cmd.add_argument("--witnesses", help="試験対象とは別の同言語の校合資料 JSON。原綴りを保ち別版の候補を注記")
    chain_cmd.add_argument("--contrast", action="store_true", help="v5.1 文書群ごとの偶然の重なりと競合の差を検査")
    chain_cmd.add_argument("--out", required=True)
    transfer_cmd = sub.add_parser("transfer", help="共通の文書IDを手がかりに2言語の語形を照合し分類候補を出す")
    transfer_cmd.add_argument("reference", help="既知の分類がある言語の JSON")
    transfer_cmd.add_argument("public", help="調査する言語の JSON")
    transfer_cmd.add_argument("--out", required=True)
    review_cmd = sub.add_parser("review", help="先頭の文書で分類規則を固定し、続く文書で仮説を再検証")
    review_cmd.add_argument("public")
    review_cmd.add_argument("--after", type=int, required=True, help="規則の作成に使う先頭の文書数")
    review_cmd.add_argument("--checked-only", action="store_true", help="追加文書の票がすべて再計算と一致した分類だけ採用")
    review_cmd.add_argument("--out", required=True)
    discover_cmd = sub.add_parser("discover", help="帳簿の数詞・周期・人名や地名などの分類候補を調べる")
    discover_cmd.add_argument("public")
    discover_cmd.add_argument("--out", required=True)
    restore_cmd = sub.add_parser("restore", help="v4: 対訳なしで他文書の用例から [MASK] を復元")
    restore_cmd.add_argument("public")
    restore_cmd.add_argument("--out", required=True, help="出力 JSON（同名の .md も書く）")
    restore_cmd.add_argument("--extended", action="store_true", help="左右2語ずつで一致した追加候補を別記")
    restore_cmd.add_argument("--relations", action="store_true", help="共通の文脈を持つ語の組と分類候補を表示")
    restore_cmd.add_argument("--minimum", type=int, default=2, help="必要な支持文書数（2以上）")
    dc = sub.add_parser("decode", help="解読エンジン v2: 語境界・形態・役割（主語/述語/目的語）・語彙を推定し JSON と Markdown を書く")
    dc.add_argument("public", help="public コーパス JSON（documents[, parallel]）")
    dc.add_argument("--out", required=True, help="出力 JSON（同名の .md も書く）")
    dc.add_argument("--threshold", type=float, help="主張する確信度の下限（既定は較正器の設定、未較正時は0.5）")
    dc.add_argument("--v3", action="store_true", help="文法設定2種と語順の規則を照合し、前後2文の語義候補を併記")
    dc.add_argument("--suffix-hints", action="store_true", help="語幹が共通する語尾と役割推定が一致した主語・目的語候補を別記")
    dc.add_argument("--discover-order", action="store_true", help="6通りの語順と前後の目印を比較して候補を別記")
    dc.add_argument("--case-patterns", action="store_true", help="役割の直後に反復する記号から主語・目的語・述語の順の候補を別記")
    dc.add_argument("--smooth-grammar", action="store_true", help="出現例の少ない文法特徴の影響を抑える（対訳の判定閾値0.5）")
    anchors = dc.add_mutually_exclusive_group()
    anchors.add_argument("--review-anchors", action="store_true", help="照合の重みを増やして再推定し、保留文の確認候補を別記する")
    anchors.add_argument("--strict-anchors", action="store_true", help="事後確率が0.99以上のアンカーだけを使う")
    anchors.add_argument("--no-anchors", action="store_true", help="固有名詞・借用語のアンカーを使わない")
    dc.add_argument("--no-calibration", action="store_true", help="較正器を使わず生の事後確率で判定する")
    dc.add_argument("--no-hypotheses", action="store_true", help="対訳のない文に構造仮説を出さない")
    dc.add_argument("--restarts", default="1,2,3", help="EM の再起動（処理順のシード、カンマ区切り）")
    e = sub.add_parser("evaluate", help="予測と正解を比較")
    e.add_argument("pred")
    e.add_argument("gold")
    e.add_argument("--public")
    x = sub.add_parser("experiment", help="実験一式を実行")
    x.add_argument("--mode", choices=["quick", "full"], default="quick")
    x.add_argument("--seeds", help="カンマ区切り。省略時は quick=開発シード, full=評価シード")
    x.add_argument("--jobs", type=int)
    x.add_argument("--only", help="実験IDをカンマ区切りで（例: E1_main,E2_baseline）")
    x.add_argument("--out", default="results/latest.json")
    r = sub.add_parser("report", help="ダッシュボード用 JSON と採点表を生成")
    r.add_argument("--results", default="results/latest.json")
    r.add_argument("--no-showcase", action="store_true")
    t = sub.add_parser("external", help="初見コーパスの予測・採点・台帳検証")
    t.add_argument("action", choices=["predict", "score", "verify"])
    v = sub.add_parser("vision", help="API不要: 画像から記号候補・反復パターンを抽出")
    v.add_argument("image", help="入力画像のパス")
    v.add_argument("--out-dir", default="vision-output", help="分析結果の保存先")
    v.add_argument("--region", action="append", default=[], metavar="ID:X1,Y1,X2,Y2",
                   help="画像の文字領域を指定（複数指定可、右下座標は含まない）")
    v.add_argument("--threshold", type=int, help="二値化のしきい値（省略すると自動）")
    v.add_argument("--similarity", type=float, default=0.7, help="同一形状とみなすIoU閾値")
    v.add_argument("--keep-rules", action="store_true",
                   help="罫線除去をしない（文字の線が切り出し領域の大部分を占める場合）")
    v.add_argument("--method", default="baseline",
                   help="認識の方式（baseline = 従来、improved など。babel/vision/recognizers.py の METHODS）。"
                        "baseline 以外は --threshold / --similarity を使わない（--region は使う）")
    an = sub.add_parser("annotate", help="正解転写を作る・直すローカルの UI（127.0.0.1 のみ）")
    an.add_argument("image")
    an.add_argument("--gt", required=True, help="正解転写 JSON（babel-glyph-gt-v1）。なければ作る")
    an.add_argument("--report", help="下書きに使う glyph-report.json（すべて未確認・label なしで取り込む）")
    an.add_argument("--port", type=int, default=8765)
    an.add_argument("--open", action="store_true", help="ブラウザを開く")
    ve = sub.add_parser("vision-eval", help="認識結果（glyph-report）と正解転写を比べる")
    ve.add_argument("report")
    ve.add_argument("gt")
    ve.add_argument("--iou", type=float, default=0.5)
    ve.add_argument("--out")
    st = sub.add_parser("image-study", help="実画像の評価（両方式で認識 → 人が正解転写を作る → 評価 → 構造解析の比較）")
    st.add_argument("action", choices=["prepare", "status", "evaluate", "structure"])
    st.add_argument("study", help="研究のディレクトリ（画像はここに複写しない）")
    st.add_argument("--image", help="prepare のときの画像")
    st.add_argument("--region", action="append", default=[], metavar="ID:X1,Y1,X2,Y2", help="prepare のときの文字領域")
    st.add_argument("--permutations", type=int, help="structure のときの置換回数（既定 999）")
    vb = sub.add_parser("vision-benchmark", help="人工画像で認識方式を比べる（results/vision/）")
    vb.add_argument("--split", choices=["dev", "val", "test"], default="dev")
    vb.add_argument("--methods", help="カンマ区切り（省略時はすべて）")
    vb.add_argument("--out")
    rs = sub.add_parser("robust-structure", help="画像を複数の認識方式で転写し、行の組の類似が方式をまたいで再現するかを調べる")
    rs.add_argument("image")
    rs.add_argument("--out", required=True, help="結果 JSON（同じ名前の .md も書く）")
    rs.add_argument("--region", action="append", default=[], metavar="ID:X1,Y1,X2,Y2", help="文字領域（複数可）")
    rs.add_argument("--permutations", type=int, default=4999)
    tc = sub.add_parser("transcription-compare", help="同じ画像の2つの転写を、クラス番号に頼らずに突き合わせる（画像は不要）")
    tc.add_argument("a")
    tc.add_argument("b")
    tc.add_argument("--extra", action="append", default=[], help="行の分け方が違う転写（単独の検定だけ。複数可）")
    tc.add_argument("--out", required=True, help="結果 JSON（同じ名前の .md も書く）")
    tc.add_argument("--name-a", default="A")
    tc.add_argument("--name-b", default="B")
    tc.add_argument("--permutations", type=int, default=4999)
    s = sub.add_parser("analyze", help="意味を使わない構造発見（反復・境界・文法的な規則の仮説）。翻訳はしない")
    s.add_argument("corpus", help="BABEL コーパス JSON / glyph-report.json / .txt / 画像（画像なら vision を内部で実行）")
    s.add_argument("--out", required=True, help="解析結果 JSON（同じ名前の .md も書く）")
    s.add_argument("--md", help="Markdown レポートの保存先（省略時は --out の拡張子を .md に）")
    s.add_argument("--corrections", help="人間による転写の訂正 JSON（babel/structure/corpus.py の apply_corrections 参照）")
    s.add_argument("--alt", action="append", default=[], help="別の転写候補（複数可）。仮説が転写の違いで変わるかを比べる")
    s.add_argument("--similarity", default="0.7", help="画像入力のとき: 形状の類似度の閾値。カンマ区切りで複数指定すると、"
                                                     "先頭を主、残りを別の転写候補として比べる（例: 0.7,0.6,0.8）")
    s.add_argument("--region", action="append", default=[], metavar="ID:X1,Y1,X2,Y2", help="画像入力のとき: 文字領域")
    s.add_argument("--image", help="glyph-report を入力したとき、根拠の位置を描く元画像")
    s.add_argument("--permutations", type=int, help="置換回数（省略時はコーパスの大きさで自動）")
    s.add_argument("--subsamples", type=int, help="部分標本の数（標本の揺れ）")
    s.add_argument("--perturbations", type=int, help="転写の攪乱の回数（0 で無効）")
    s.add_argument("--perturbation-rate", type=float, help="攪乱の割合（既定 0.05）")
    s.add_argument("--seed", type=int, default=0)
    sb = sub.add_parser("structure-benchmark", help="構造解析の評価（人工・外部・実データ）。結果は results/structure/")
    sb.add_argument("--split", choices=["dev", "eval"], default="dev", help="dev: 調整用シード / eval: 最終評価用シード")
    sb.add_argument("--seeds", help="カンマ区切りで上書き")
    sb.add_argument("--sizes", default="5,13,30,100")
    sb.add_argument("--jobs", type=int)
    sb.add_argument("--out", help="結果 JSON（省略時は results/structure/benchmark-<split>.json）")
    sb.add_argument("--quick", action="store_true", help="置換回数を減らした簡易版（テスト用）")
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        from babel.generator.corpus import build_corpus
        pub, sec = build_corpus(a.family, a.seed, a.level, n_docs=a.docs)
        base = Path(a.out) / f"{a.family}-{a.seed}-{a.level}"
        (base / "public").mkdir(parents=True, exist_ok=True)
        (base / "secret").mkdir(parents=True, exist_ok=True)
        (base / "public" / "corpus.json").write_text(json.dumps(pub, ensure_ascii=False), encoding="utf-8")
        (base / "secret" / "answer.json").write_text(json.dumps(sec, ensure_ascii=False), encoding="utf-8")
        n = sum(len(x["sentences"]) for x in pub["documents"])
        print(f"{base}: {len(pub['documents'])} 文書, {n} 文")
    elif a.cmd == "decipher":
        from babel.decipher.engine import decipher
        pred = decipher(json.loads(Path(a.public).read_text(encoding="utf-8")))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"verdict": pred["verdict"]["text"], **pred["summary"]}, ensure_ascii=False))
    elif a.cmd in ("chain", "realign", "cross-language"):
        from babel.chain import run
        from babel.chain.cross_language import retrieve
        from babel.chain.realign import realign
        from babel.chain.recurrence import extend
        out = Path(a.out)
        def load(path):
            if path is None:
                return None
            if Path(path).resolve() == out.resolve():
                ap.error("入力と履歴を上書きしない出力先を指定してください")
            return json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            if a.cmd == "cross-language":
                if (a.context_pairs or a.local_context) and not a.line_audit:
                    ap.error("文脈の指定には --line-audit が必要です")
                if a.guard_cuts and not a.check_boundaries:
                    ap.error("--guard-cuts には --check-boundaries が必要です")
                if a.pair_cuts and not a.check_boundaries:
                    ap.error("--pair-cuts には --check-boundaries が必要です")
                if a.refine_cuts and not a.check_boundaries:
                    ap.error("--refine-cuts には --check-boundaries が必要です")
                if a.check_boundaries and not a.confirm_pairs:
                    ap.error("--check-boundaries には --confirm-pairs が必要です")
                if a.confirm_pairs and not a.context_pairs:
                    ap.error("--confirm-pairs には --context-pairs が必要です")
                if a.restore_order and not a.context_pairs:
                    ap.error("--restore-order には --context-pairs が必要です")
                if a.block_moves and not a.context_pairs:
                    ap.error("--block-moves には --context-pairs が必要です")
                if a.recover_swaps and not a.context_pairs:
                    ap.error("--recover-swaps には --context-pairs が必要です")
                if a.review_swaps and not a.context_pairs:
                    ap.error("--review-swaps には --context-pairs が必要です")
                if a.ignore_order and not a.context_pairs:
                    ap.error("--ignore-order は --context-pairs と組み合わせてください")
                if a.prior_links and not (a.withdraw or a.line_audit):
                    ap.error("--prior-links は --withdraw または --line-audit と組み合わせてください")
                extra = a.recheck or a.short_recheck or a.withdraw or a.line_audit
                if extra:
                    from babel.chain.damage import audit
                    from babel.chain.recheck import review
                    from babel.chain.short_review import short_review
                    from babel.chain.withdrawal import withdraw
                    initial = load(a.source), load(a.copy)
                    if a.prior_links:
                        saved = load(a.prior_links)
                        prior = saved.get("matches") if isinstance(saved, dict) else None
                        if not isinstance(prior, list) or not all(
                            isinstance(m, dict) and all(isinstance(m.get(k), str) for k in ("left", "right")) for m in prior
                        ):
                            ap.error("matches に left と right の文書IDが必要です")
                    elif a.line_audit and not a.recurrence:
                        prior = retrieve(*initial)["matches"]
                    else:
                        prior = extend(*initial)["matches"]
                    followup = tuple(load(p) for p in extra)
                    if a.context_pairs or a.local_context:
                        from babel.chain.context_audit import context_audit
                        data = load(a.context_pairs) if a.context_pairs else {"parallel": []}
                        if not isinstance(data, dict) or "parallel" not in data:
                            ap.error("parallel に対応行の配列が必要です")
                        second = load(a.confirm_pairs) if a.confirm_pairs else {"parallel": []}
                        if not isinstance(second, dict) or not isinstance(second.get("parallel"), list):
                            ap.error("--confirm-pairs の parallel に対応行の配列が必要です")
                        if a.confirm_pairs and data.get("source") and data["source"] == second.get("source"):
                            ap.error("異なる出典の対応行を指定してください")
                        guard_pairs = None
                        if a.guard_cuts:
                            paths = [a.context_pairs, a.confirm_pairs, *a.guard_cuts]
                            panels = [data, second, *map(load, a.guard_cuts)]
                            if any(not isinstance(v, dict) or not isinstance(v.get("parallel"), list) for v in panels):
                                ap.error("各資料の parallel に対応行の配列が必要です")
                            sources = [v["source"] for v in panels if v.get("source")]
                            if (len({Path(p).resolve() for p in paths}) != len(paths)
                                    or any(src in sources[:i] for i, src in enumerate(sources))):
                                ap.error("資料A〜Eは異なる出典を指定してください")
                            guard_pairs = [v["parallel"] for v in panels[2:]]
                        res = context_audit(initial, followup, prior, data["parallel"], ordered=not a.ignore_order,
                                            review_swaps=a.review_swaps, recover_swaps=a.recover_swaps, block_moves=a.block_moves,
                                            restore_order=a.restore_order, confirm_pairs=second["parallel"] if a.confirm_pairs else None,
                                            check_boundaries=a.check_boundaries, refine_cuts=a.refine_cuts,
                                            pair_cuts=a.pair_cuts, guard_pairs=guard_pairs)
                    elif a.line_audit:
                        res = audit(initial, followup, prior)
                    else:
                        method = withdraw if a.withdraw else short_review if a.short_recheck else review
                        res = method(initial, followup, prior)
                else:
                    match = extend if a.recurrence else retrieve
                    res = match(load(a.source), load(a.copy))
            elif a.cmd == "realign":
                res = realign(load(a.source), load(a.copy))
            else:
                res = run(load(a.public), load(a.reference), load(a.previous), contrast=a.contrast, witnesses=load(a.witnesses))
        except ValueError as error:
            ap.error(str(error))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res["summary"] if a.cmd == "chain" else {"paired": len(res["matches"])}))
    elif a.cmd in ("discover", "restore", "review", "transfer"):
        out = Path(a.out)
        source = Path(a.public)
        inputs = {source.resolve()}
        if a.cmd == "transfer":
            inputs.add(Path(a.reference).resolve())
        if out.suffix != ".json" or inputs.intersection((out.resolve(), out.with_suffix(".md").resolve())):
            ap.error("入力と異なる .json を出力先に指定してください")
        try:
            public = json.loads(source.read_text(encoding="utf-8"))
            if a.cmd == "transfer":
                from babel.transfer import render, transfer
                res = transfer(json.loads(Path(a.reference).read_text(encoding="utf-8")), public)
            elif a.cmd == "review":
                from babel.review import render, review
                res = review(public, a.after, checked_only=a.checked_only)
            elif a.cmd == "discover":
                from babel.discover import discover, render
                res = discover(public)
            else:
                from babel.restore import render, restore
                res = restore(public, a.minimum, extended=a.extended, relations=a.relations)
        except ValueError as error:
            ap.error(str(error))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(render(res), encoding="utf-8")
        print(json.dumps(res["summary"]))
    elif a.cmd == "decode":
        from babel.decode.engine import decode
        from babel.decode.report import render
        cfg = {"restarts": tuple(int(x) for x in a.restarts.split(","))}
        if a.v3:
            cfg["v3"] = True
        if a.suffix_hints:
            cfg["suffix_hints"] = True
        if a.discover_order:
            cfg["discover_order"] = True
        if a.case_patterns:
            cfg["case_patterns"] = True
        if a.smooth_grammar:
            cfg.update(feature_smoothing=100.0, claim_threshold=0.5)
        if a.threshold is not None:
            cfg["claim_threshold"] = cfg["hypothesis_threshold"] = a.threshold
        if a.review_anchors:
            cfg["review_anchors"] = True
        if a.strict_anchors:
            cfg["strict_anchors"] = True
        if a.no_anchors:
            cfg["use_anchors"] = False
        if a.no_calibration:
            cfg["calibration"] = "off"
        res = decode(json.loads(Path(a.public).read_text(encoding="utf-8")), cfg, hypotheses=not a.no_hypotheses)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        out.with_suffix(".md").write_text(render(res), encoding="utf-8")
        summary = dict(res["summary"])
        if "v3" in res:
            summary["v3"] = res["v3"]["summary"]
        print(json.dumps(summary, ensure_ascii=False))
    elif a.cmd == "evaluate":
        from babel.evaluate.score import score
        pub = json.loads(Path(a.public).read_text(encoding="utf-8")) if a.public else None
        res = score(json.loads(Path(a.pred).read_text(encoding="utf-8")),
                    json.loads(Path(a.gold).read_text(encoding="utf-8")), pub)
        res.pop("calibration", None)
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.cmd == "experiment":
        from babel.experiments.run import run_all
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
        res = run_all(a.mode, seeds, a.jobs, set(a.only.split(",")) if a.only else None)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        m = res["meta"]
        with Path("results/history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: m[k] for k in ("started_utc", "commit", "mode", "seeds", "seed_role", "environment",
                                                   "run_id", "total_runs", "failed_runs", "seconds", "engine_version")},
                               ensure_ascii=False) + "\n")
        print(json.dumps({**{k: m[k] for k in ("commit", "mode", "seed_role", "total_runs", "failed_runs", "seconds")},
                          "repro_digest": res["reproducibility"]["digests"][0],
                          "repro_identical": res["reproducibility"]["identical"]}, ensure_ascii=False))
        for c in res["conditions"]:
            if c["experiment"] == "E1_main":
                mm = c["metrics"]
                print(c["label"], {k: mm[k]["mean"] for k in ("seg_f1", "pos_accuracy", "numeral_accuracy",
                                                              "lexicon_precision", "gloss_correct", "gloss_wrong")})
        if m["failed_runs"]:
            print(f"失敗した実行が {m['failed_runs']} 件ある", file=sys.stderr)
            return 1
    elif a.cmd == "report":
        from babel.report.build import build
        card = build(a.results, with_showcase=not a.no_showcase)
        print(f"内部テスト: {card['internal_points']} / {card['evaluated_max']} 点（未評価 {card['unevaluated_max']} 点分）")
        for i in card["items"]:
            print(f"  {i['name']}: {i['points']} / {i['max']} [{i['status']}]")
    elif a.cmd == "vision":
        from babel.vision import save_analysis
        regions = []
        for spec in a.region:
            try:
                name, coords = spec.split(":", 1)
                if not name:
                    raise ValueError("empty id")
                box = [int(t) for t in coords.split(",")]
                if len(box) != 4:
                    raise ValueError("expected four integers")
            except ValueError:
                ap.error("--region は ID:X1,Y1,X2,Y2 の形式で指定してください")
            regions.append({"id": name, "box": box})
        if a.method == "baseline":
            data = save_analysis(a.image, a.out_dir, regions=regions or None,
                                 threshold=a.threshold, similarity=a.similarity,
                                 remove_rules=not a.keep_rules)
        else:
            from babel.vision.glyphs import _corpus
            from babel.vision.recognizers import recognize
            data = recognize(a.image, a.method, regions=regions or None)
            out = Path(a.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "glyph-report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for spaced, fn in ((False, "corpus-continuous.json"), (True, "corpus-glyph-tokens.json")):
                (out / fn).write_text(json.dumps(_corpus(data, spaced), ensure_ascii=False,
                                                 indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"out_dir": a.out_dir, **data["stats"]}, ensure_ascii=False))
    elif a.cmd == "annotate":
        from babel.vision.annotate import serve
        serve(a.image, a.gt, report=a.report, port=a.port, open_browser=a.open)
    elif a.cmd == "vision-eval":
        from babel.vision.evaluate import evaluate
        from babel.vision.groundtruth import load
        res = evaluate(json.loads(Path(a.report).read_text(encoding="utf-8")), load(a.gt), iou_thr=a.iou)
        text = json.dumps(res, ensure_ascii=False, indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif a.cmd == "image-study":
        from babel.vision import study as S
        try:
            if a.action == "prepare":
                if not a.image:
                    ap.error("prepare には --image が必要")
                res = S.prepare(a.image, a.study, regions=_parse_regions(a.region, ap))
                print(json.dumps({"gt": res["gt"], "gt_created": res["gt_created"], "methods": res["methods"]}, ensure_ascii=False, indent=1))
            elif a.action == "status":
                print(json.dumps(S.status(a.study), ensure_ascii=False, indent=1))
            elif a.action == "evaluate":
                res = S.evaluate_study(a.study)
                print(json.dumps({m: {k: v.get(k) for k in ("status", "detection", "classes", "lines")} for m, v in res["methods"].items()},
                                 ensure_ascii=False, indent=1))
            else:
                res = S.structure_study(a.study, {"permutations": a.permutations} if a.permutations else None)
                print(json.dumps({"status": res["status"], "reason": res.get("reason"),
                                  "comparison": {k: {x: (len(v[x]) if isinstance(v.get(x), list) else v.get(x))
                                                     for x in ("A_hypotheses", "auto_hypotheses", "reproduced_from_A", "missed_from_A",
                                                               "only_in_auto")} for k, v in res.get("comparison", {}).items()
                                                 if "error" not in v}}, ensure_ascii=False, indent=1))
        except S.StudyImageMismatch as e:
            ap.exit(2, f"babel image-study: {e}\n")
    elif a.cmd == "vision-benchmark":
        from babel.vision_eval.benchmark import run as vrun
        res = vrun(a.split, a.methods.split(",") if a.methods else None, out=a.out or f"results/vision/methods-{a.split}.json")
        print(json.dumps(res["meta"], ensure_ascii=False))
    elif a.cmd == "analyze":
        return _analyze(a, ap)
    elif a.cmd in ("robust-structure", "transcription-compare") and a.permutations < 999:
        # 置換が少ないと、標準化の作りのために誤って有意とする率が名目を超える（199 回で 0.07 前後。docs/ISSUES.md #81）
        ap.exit(2, f"babel {a.cmd}: --permutations は 999 以上にしてください（少ないと誤報告が増える。docs/ISSUES.md #81）\n")
    elif a.cmd == "robust-structure":
        from babel.robust import compare as rc
        from babel.robust import ensemble
        res = ensemble.analyze_image(a.image, regions=_parse_regions(a.region, ap), cfg={"permutations": a.permutations})
        rc.write(res, a.out, rc.image_markdown(res))
        print(json.dumps({"votes": res["votes"], "out": a.out}, ensure_ascii=False, indent=1))
    elif a.cmd == "transcription-compare":
        from babel.robust import compare as rc
        try:
            res = rc.compare(a.a, a.b, extra=a.extra, cfg={"permutations": a.permutations})
        except ValueError as e:
            ap.exit(2, f"babel transcription-compare: {e}\n")
        rc.write(res, a.out, rc.compare_markdown(res, a.name_a, a.name_b))
        print(json.dumps({"verdicts": res["verdicts"], "out": a.out}, ensure_ascii=False, indent=1))
    elif a.cmd == "structure-benchmark":
        from babel.structure_eval.benchmark import run
        res = run(a.split, [int(x) for x in a.seeds.split(",")] if a.seeds else None,
                  [int(x) for x in a.sizes.split(",")], jobs=a.jobs, quick=a.quick, out=a.out)
        print(json.dumps(res["summary_line"], ensure_ascii=False))
    elif a.cmd == "external":
        from babel import external
        from babel.experiments.run import git_commit
        if a.action == "predict":
            for e in external.predict(commit=git_commit()):
                print("予測を保存:", e["file"], e["sha256"][:12])
        elif a.action == "score":
            for s in external.score_all():
                print("採点:", s["attempt"]["name"], s["attempt"]["attempt"], s.get("lexicon"), s.get("structure"))
        problems = external.verify()
        for p in problems:
            print("台帳の問題:", p, file=sys.stderr)
        return 1 if problems else 0
    return 0


def _parse_regions(specs, ap):
    regions = []
    for spec in specs:
        try:
            name, coords = spec.split(":", 1)
            box = [int(t) for t in coords.split(",")]
            if not name or len(box) != 4:
                raise ValueError
        except ValueError:
            ap.error("--region は ID:X1,Y1,X2,Y2 の形式で指定してください")
        regions.append({"id": name, "box": box})
    return regions or None


def _analyze(a, ap):
    from babel.structure import corpus as sc
    from babel.structure import transcription
    from babel.structure.analyze import analyze
    from babel.structure.report import markdown
    cfg = {"seed": a.seed}
    for k, v in (("permutations", a.permutations), ("subsamples", a.subsamples), ("perturbations", a.perturbations),
                 ("perturbation_rate", a.perturbation_rate)):
        if v is not None:
            cfg[k] = v
    corr = json.loads(Path(a.corrections).read_text(encoding="utf-8")) if a.corrections else None
    src = Path(a.corpus)
    image = a.image
    alts = []
    if src.suffix.lower() in transcription.IMAGE_SUFFIXES:
        sims = [float(x) for x in a.similarity.split(",")]
        reps = transcription.vision_variants(src, sims, regions=_parse_regions(a.region, ap),
                                             out_dir=Path(a.out).parent / "transcriptions")
        main_corpus = sc.from_glyph_report(reps[0][1])
        alts = [(n, sc.from_glyph_report(r)) for n, r in reps[1:]]
        image = image or str(src)
    else:
        main_corpus = sc.load(src)
    alts += [(p, sc.load(p)) for p in a.alt]
    if corr:
        main_corpus = sc.apply_corrections(main_corpus, corr)
    res = analyze(main_corpus, cfg)
    if alts:
        alt_cfg = dict(cfg, subsamples=0, perturbations=0)
        res["transcription_comparison"] = transcription.compare(res, [(n, analyze(c, alt_cfg)) for n, c in alts])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = Path(a.md) if a.md else out.with_suffix(".md")
    md.write_text(markdown(res), encoding="utf-8")
    if image and main_corpus.boxes:
        transcription.annotate(image, res, out.with_suffix(".png"))
    print(json.dumps({"verdict": res["verdict"]["code"], "hypotheses": len(res["hypotheses"]),
                      "stable": res["verdict"]["stable_hypotheses"], "json": str(out), "markdown": str(md)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
