"""Human-readable Markdown report for a decode result (schema babel-decode-v2)."""
from __future__ import annotations

REASONS = {"incomplete_translation": "対訳に主語か目的語が無い", "below_threshold": "確信度が閾値未満",
           "no_triple": "完全な組の候補が無い", "no_model": "対訳が少なくモデル未学習", "no_posterior": "事後確率なし"}


def _fmt_role(rec, name):
    if rec["status"] == "claimed":
        position = rec["triple"][name]
        return f"`{rec['tokens'][position]}`@{position}"
    role = (rec.get("roles") or {}).get(name) or {}
    if role.get("absent_in_translation"):
        return "（対訳に無し）"
    c = role.get("candidates") or []
    if not c:
        return "—"
    top = c[0]
    extra = f"、非表出 {role['p_not_expressed']:.2f}" if "p_not_expressed" in role else ""
    return f"`{top['token']}`@{top['position']}（{top['p']:.2f}{extra}）"


def _fusion_lines(result, limit):
    layer = result["v3"]
    summary = layer["summary"]
    rows = layer["decisions"]
    reasons = summary["reasons"]
    conflicts = [r for r in rows if r["reason"] in ("model_conflict", "rule_conflict")]
    lines = ["## v3 統合結果", "",
             f"3役の対訳がある{summary['eligible']}文のうち、採用{summary['claimed']}文、保留{summary['abstain']}文。",
             f"2設定の一致で{reasons.get('agreement', 0)}文、反復記号の規則で{reasons.get('marker_pair', 0)}文を採用しました。",
             "数値は各設定のスコアです。規則による採用には共通の確信度を付けていません。", "",
             "| 文 | 主語 | 述語 | 目的語 | 根拠 |", "|---|---|---|---|---|"]
    for r in [r for r in rows if r["selected"]][:limit]:
        group = " | ".join(f"`{w}`@{i}" for w, i in zip(r["words"], r["selected"], strict=True))
        reason = "反復記号" if r["reason"] == "marker_pair" else "2設定の一致 " + " / ".join(f"{p:.2f}" for p in r["scores"])
        lines.append(f"| {r['doc']}#{r['sent']} | {group} | {reason} |")
    lines += ["", f"### 食い違いによる保留（{len(conflicts)}文）", "", "位置は主語・述語・目的語の順で、0から数えます。"]
    for r in conflicts[:limit]:
        extra = f"、規則 {r['marker_positions']}" if r["reason"] == "rule_conflict" else ""
        lines.append(f"- {r['doc']}#{r['sent']} {r['positions'][0]} と {r['positions'][1]}{extra}")
    context = layer["context"]
    lines += ["", "### 前後2文からの語義候補", "",
              "同じ文書の語形が一致した場合の参考情報です。複数の意味が競合する場合は保留します。"]
    for field, label in (("clues", "候補"), ("conflicts", "保留")):
        lines.append(f"- {label} {len(context[field])}件")
        for clue in context[field][:limit]:
            sources = "、".join(f"{c}（参照文 {ids}）" for c, ids in clue["sources"].items())
            lines.append(f"  - {clue['doc']}#{clue['sent']} `{clue['token']}`@{clue['position']} → {sources}")
    return lines + ["", "## 比較用の単独設定", ""]


def render(result, max_sentences=40):
    s = result["summary"]
    inp = result["input"]
    st = result["structure"]
    lines = [
        f"# 解読レポート: {result.get('language_id') or '（無名のコーパス）'}",
        "",
        f"エンジン {result['schema']} v{result['version']}。入力 {inp['documents']} 文書・{inp['sentences']} 文、"
        f"うち対訳つき {inp['translated_sentences']} 文。役割モデル: {'学習済み' if inp['role_model_trained'] else '未学習（対訳が少ない）'}。",
        "",
        "## 分かったこと・分からないこと",
        "",
        f"- 対訳つきの文で主語・述語・目的語の組を**主張**: {s['claimed']} 文、**判定不能**: {s['undetermined']} 文。",
        "- 判定不能の理由: " + ("、".join(f"{REASONS.get(k, k)} {v}" for k, v in
                                       sorted(s["undetermined_reasons"].items(), key=lambda x: -x[1])) or "なし") + "。",
        f"- 対訳のない文への**構造仮説**（意味は主張しない）: {s['structural_hypotheses_claimed']} / "
        f"{s['structural_hypotheses_total']} 文。",
        "- 確信度は役割モデルの事後確率（較正済みのときは較正値）で、正解確率の保証ではない。"
        "開発データでの実測の関係は docs/DECODE_ENGINE.md にある。",
        "",
        "## 構造（記号列だけから。意味は使わない）",
        "",
        f"- 語境界: {st['boundaries']['source']}（{st['boundaries']['tokens']} 語、{st['boundaries']['types']} 種）",
        f"- 接辞の位置: {st['morphology']['affix_position']}。頻度の高い接辞: "
        + ("、".join(f"`{a['affix']}`（語幹 {a['stem_types']} 種）" for a in st["morphology"]["affixes"][:10]) or "なし"),
    ]
    if "v3" in result:
        lines[4:4] = _fusion_lines(result, max_sentences)
    wo = result.get("word_order") or {}
    if wo:
        v = wo["verb_position_votes"]
        lines += ["", "## 語順（主張した組から）", "",
                  f"- 述語の位置の票: 前 {v['initial']}・間 {v['medial']}・後 {v['final']}（n={wo['n']}、"
                  f"一様に対する片側 p={wo['p_value_vs_uniform']:.3g}）→ "
                  + (f"**{wo['verb_position']}**" if wo["verb_position"] else "判定不能（票が足りないか偏りが有意でない）"),
                  f"- 主語と目的語の前後: {wo['subject_object_votes']}"]
    if st.get("role_profiles"):
        lines += ["", "## 役割ごとの手がかり（対訳つきの文で学習）", ""]
        for role, rows in st["role_profiles"].items():
            if rows:
                lines.append(f"- {role}: " + "、".join(f"{r['template']}=`{r['value']}`×{r['ratio']}" for r in rows[:6]))
    lex = result.get("lexicon") or []
    lines += ["", f"## 語彙（対訳から。{len(lex)} 件）", ""]
    if lex:
        lines += ["| 英語の概念 | 対象の語幹 | 対応の量 | 割合 |", "|---|---|---:|---:|"]
        lines += [f"| {r['concept']} | `{r['stem']}` | {r['mass']} | {r['share']} |" for r in lex[:30]]
    else:
        lines.append("対応を主張できる語はない。")
    an = result.get("anchors")
    if an:
        lines += ["", "## 固有名詞・借用語のアンカー", "",
                  f"記号と英字の対応 {an['symbols_mapped']} 個を学習、確度 0.5 以上の対 {an['confident_pairs']} 件。例: "
                  + ("、".join(f"{e['concept']}≈`{e['token']}`（{e['p']}）" for e in an["examples"][:10]) or "なし")]
    hinted = [r for r in result["sentences"] if r.get("role_hints")]
    if hinted:
        labels = {"subject": "主語", "verb": "動詞", "object": "目的語"}
        sources = {"anchor": "文字対応", "lexicon": "語彙の反復"}
        lines += ["", f"## 保留文の手がかり（{len(hinted)}文、最大{max_sentences}文を表示）", "",
                  "各語の役割は個別の推定です。同じ節に属するか、対訳の意味と合うかは未確認です。@の後は0から数えた位置です。", ""]
        for rec in hinted[:max_sentences]:
            clues = [f"{labels[h['role']]}候補 `{h['token']}`@{h['position']}（{sources[h['support']]}）" for h in rec["role_hints"]]
            lines.append(f"- {rec['doc']}#{rec['sent']} " + "、".join(clues))
    lines += ["", f"## 文ごとの結果（対訳つき、先頭 {max_sentences} 文）", "",
              "| 文 | 概念 (主/述/目) | 主語 | 述語 | 目的語 | 確信度 | 状態 |", "|---|---|---|---|---|---:|---|"]
    for rec in result["sentences"][:max_sentences]:
        c = rec.get("concepts") or {}
        conf = rec.get("calibrated_confidence", rec.get("confidence", 0.0))
        status = "主張" if rec["status"] == "claimed" else f"判定不能: {REASONS.get(rec.get('reason_code'), rec['reason'])}"
        lines.append(f"| {rec['doc']}#{rec['sent']} | {c.get('subject') or '—'} / {c.get('predicate')} / "
                     f"{c.get('object') or '—'} | {_fmt_role(rec, 'subject')} | {_fmt_role(rec, 'predicate')} | "
                     f"{_fmt_role(rec, 'object')} | {conf:.2f} | {status} |")
    hyp = [r for r in result.get("structural_hypotheses", []) if r["status"] == "claimed"]
    if hyp:
        lines += ["", f"## 構造仮説（対訳なし、意味は主張しない。先頭 {min(len(hyp), 15)} 件）", ""]
        for rec in hyp[:15]:
            t = rec["triple_tokens"]
            lines.append(f"- {rec['doc']}#{rec['sent']}: 主語候補 `{t['subject']}`・述語候補 `{t['predicate']}`・"
                         f"目的語候補 `{t['object']}`（{rec.get('calibrated_confidence', rec['confidence']):.2f}）")
    if "suffix_hints" in result:
        hints = result["suffix_hints"]
        profile = hints["profile"]
        rows = hints["predictions"]
        labels = {"subject": "主語", "object": "目的語"}
        lines += ["", f"## 語尾から見た保留文の候補（全{len(rows)}件、最大{max_sentences}件を表示）", "",
                  "語尾と役割推定が一致した語を示します。通常回答には含めません。他の手がかりと重複する場合があります。"]
        if profile:
            for role, endings in profile["endings"].items():
                lines.append(f"- {labels[role]}に多い語尾 " + "、".join(f"`{e}`" for e in endings))
            lines += [f"- 両方の語尾が付く語幹は全体で{profile['shared_stems']}種類です。", ""]
        else:
            lines.append("コーパス全体で共通する語尾の組は見つかりませんでした。")
        for h in rows[:max_sentences]:
            lines.append(f"- {h['doc']}#{h['sent']} {labels[h['role']]}候補 `{h['token']}`@{h['position']}（語尾 `{h['ending']}`）")
    if "order_patterns" in result:
        patterns = result["order_patterns"]
        lines += ["", "## 語順と目印の探索", "", "S は主語、V は述語、O は目的語です。保留文の最有力候補も集計した仮説です。",
                  "、".join(f"{k} {v}票" for k, v in patterns["votes"].items()), ""]
        if patterns["order"]:
            lines.append(f"最多の語順は **{patterns['order']}** です（{patterns['votes'][patterns['order']]} / {patterns['training_sentences']}文）。")
        else:
            lines.append("語順は判定保留です。40文以上の候補と60%以上の一致が必要です。")
        profile = patterns["pattern"]
        sides = {"before": "直前", "after": "直後"}
        if profile:
            subject, obj = profile["markers"]
            lines.append(f"目印は主語の{sides[profile['side']]}の `{subject}` と目的語の{sides[profile['side']]}の `{obj}` です。")
        else:
            lines.append("全体で共通する目印は特定できませんでした。")
        labels = {"subject": "主語", "predicate": "述語", "object": "目的語"}
        for field, title in (("predictions", "対訳あり・保留"), ("untranslated", "対訳なし・構造仮説")):
            rows = patterns[field]
            lines += ["", f"### {title}（全{len(rows)}件、最大{max_sentences}件を表示）", ""]
            for row in rows[:max_sentences]:
                parts = [f"{labels[k]} `{row['triple_tokens'][k]}`@{pos}（{sides[row['side']]} `{row['neighbours'][k]}`）"
                         for k, pos in sorted(row["triple"].items(), key=lambda pair: pair[1])]
                lines.append(f"- {row['doc']}#{row['sent']} {row['order']} " + "、".join(parts))
    if "case_patterns" in result:
        patterns = result["case_patterns"]
        lines += ["", "## 反復する記号から推定した語順の候補", "",
                  "主語・目的語・述語の順を仮定した確認用の候補です。通常の回答と語順集計には含めません。"]
        profile = patterns["pattern"]
        if profile:
            subject, obj = profile["markers"]
            lines.append(f"全体で推定した主語直後の記号は `{subject}`、目的語直後の記号は `{obj}` です。")
        else:
            lines.append("コーパス全体では十分に反復する記号の組が見つかりませんでした。")
        for field, title in (("predictions", "対訳あり・保留"), ("untranslated", "対訳なし・構造仮説")):
            rows = patterns[field]
            lines += ["", f"### {title}（全{len(rows)}件、最大{max_sentences}件を表示）", ""]
            for row in rows[:max_sentences]:
                parts = [f"{label} `{row['triple_tokens'][k]}`@{row['triple'][k]}（直後 `{row['following'][k]}`）"
                         for k, label in (("subject", "主語"), ("object", "目的語"), ("predicate", "述語"))]
                lines.append(f"- {row['doc']}#{row['sent']} " + "、".join(parts))
    if "anchor_review" in result:
        candidates = result["anchor_review"]["candidates"]
        lines += ["", f"## 保留文の確認候補（全{len(candidates)}件、最大{max_sentences}件を表示）", "",
                  "照合の重みを増やした再推定です。主張数には含めません。スコアはこの設定で再較正していません。", ""]
        if candidates and "priority" in candidates[0]:
            count = sum(r["priority"] for r in candidates)
            lines += [f"優先確認は{count}件です。文字の対応が2役以上で照合スコア0.5以上の候補を先に表示します。", ""]
        for rec in candidates[:max_sentences]:
            positions = " / ".join(f"`{rec['triple_tokens'][role]}`@{rec['triple'][role]}" for role in ("subject", "predicate", "object"))
            if "supported_roles" in rec:
                labels = {"subject": "主語", "predicate": "述語", "object": "目的語"}
                roles = "・".join(labels[r] for r in rec["supported_roles"]) or "なし"
                prefix = ("**優先確認** " if rec["priority"] else "") + f"（照合あり {roles}）"
            else:
                prefix = ""
            lines.append(f"- {prefix}{rec['doc']}#{rec['sent']} 主語 / 述語 / 目的語 {positions}（スコア {rec['score']:.2f}）")
    if result.get("warnings"):
        lines += ["", "## 警告", ""] + [f"- {w}" for w in result["warnings"]]
    return "\n".join(lines) + "\n"
