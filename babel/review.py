"""Replay category hypotheses using only labelled examples from earlier documents."""
from collections import Counter, defaultdict
from html import escape

from babel.discover import MISSING, classify
from babel.restore import documents


def _events(lines):
    for sent, words in enumerate(lines):
        for pos, word in enumerate(words):
            left = words[pos - 1] if pos else None
            right = words[pos + 1] if pos + 1 < len(words) else None
            if (left is not None or right is not None) and not MISSING.intersection((left, word, right)):
                yield word, (left, right), {"sent": sent, "position": pos}


def _rules(docs, labels):
    slots = defaultdict(lambda: defaultdict(dict))
    for key, lines in docs:
        for word, frame, ref in _events(lines):
            if word in labels:
                slots[frame][word].setdefault(key, {"doc": key, **ref})
    rules = {}
    for frame, words in slots.items():
        classes = {labels[w] for w in words}
        if len(words) < 2 or len(classes) != 1 or len({k for refs in words.values() for k in refs}) < 2:
            continue
        rules[frame] = {"category": next(iter(classes)), "left": frame[0], "right": frame[1],
                        "anchors": {word: list(refs.values()) for word, refs in words.items()}}
    return rules


def _decide(initial, counts, frames):
    if len(counts) == 1 and initial in counts:
        return initial, "confirmed"
    leader, support = counts.most_common(1)[0]
    others = sum(counts.values()) - support
    if len(counts) == 1 and support >= 2 and len(frames[leader]) >= 2:
        if initial is None:
            return leader, "adopted"
        if support >= 3:
            return leader, "revised"
    if others and support >= 3 * others and support >= 3 and len(frames[leader]) >= 2:
        return leader, "dominant"
    if initial is not None and leader != initial and support == 1 and not others:
        return initial, "challenged"
    return None, "conflict" if others or initial is not None else "sparse"


def replay(docs, labels, after, *, checked_only=False):
    if type(after) is not int or not 2 <= after <= len(docs):
        raise ValueError("--after は2以上、文書数以下で指定してください")
    training = docs[:after]
    prior = {h["word"]: h for h in classify(training, labels)}
    initial = {w: h["category"] for w, h in prior.items()}
    rules = _rules(training, labels)
    records = {w: {"word": w, "initial": tag, "category": tag, "reason": "untested", "history": []} for w, tag in initial.items()}
    counts = defaultdict(Counter)
    frames = defaultdict(lambda: defaultdict(set))
    used = {}
    for key, lines in docs[after:]:
        votes = defaultdict(dict)
        for word, frame, ref in _events(lines):
            if word not in labels and frame in rules:
                votes[word].setdefault(frame, ref)
        for word, hits in votes.items():
            row = records.setdefault(word, {"word": word, "initial": None, "category": None, "history": []})
            evidence = []
            for frame, ref in hits.items():
                idx = used.setdefault(frame, len(used))
                evidence.append({"rule": idx, **ref})
                frames[word][rules[frame]["category"]].add(frame)
            for tag in sorted({rules[f]["category"] for f in hits}):
                counts[word][tag] += 1
            category, reason = _decide(row["initial"], counts[word], frames[word])
            row["history"].append({"doc": key, "evidence": evidence, "before": row["category"], "after": category, "reason": reason})
            row.update(category=category, reason=reason, votes=dict(counts[word]))
    # Refit can discover new slots or invalidate old rules. Never feed predictions into labels.
    refit = {h["word"]: h for h in classify(docs, labels)}
    rows = []
    for word in sorted(set(records) | set(refit)):
        row = records.get(word, {"word": word, "initial": None, "category": None, "history": [], "reason": "untested"})
        latest = refit.get(word, {})
        candidate = latest.get("category")
        votes = row.get("votes", {})
        row["provisional"] = row.pop("category")
        row["refit"] = candidate
        row["initial_evidence"] = prior.get(word)
        row["refit_evidence"] = refit.get(word)
        row["checked"] = candidate if candidate and set(votes) == {candidate} else None
        if candidate is None:
            verdict = "withheld"
        elif row["checked"]:
            verdict = "agreed"
        elif not votes:
            verdict = "unverified"
        elif row["provisional"] and row["provisional"] != candidate:
            verdict = "disputed"
        else:
            verdict = "mixed"
        row["category"] = row["checked"] if checked_only else (None if verdict == "disputed" else candidate)
        row["verdict"] = verdict
        rows.append(row)
    summary = {"checked": sum(r["checked"] is not None for r in rows),
               "initial": sum(r["initial"] is not None for r in rows), "final": sum(r["category"] is not None for r in rows),
               "adopted": sum(r["initial"] is None and r["category"] is not None for r in rows),
               "withdrawn": sum(r["initial"] is not None and r["category"] is None for r in rows),
               "revised": sum(r["initial"] is not None and r["category"] not in (None, r["initial"]) for r in rows)}
    return {"after": after, "checked_only": checked_only, "summary": summary, "rules": [rules[f] for f in used], "decisions": rows}


def review(public, after, *, checked_only=False):
    docs = list(documents(public))
    return replay(docs, public.get("categories", {}), after, checked_only=checked_only)


def render(result):
    def show(value):
        return "<code>" + escape(value or "保留").replace("\n", " ") + "</code>"

    s = result["summary"]
    lines = ["# バベル v4.3　分類仮説の再検証", "",
             f"先頭 {result['after']} 文書で規則を固定。初期 {s['initial']} 件、最終 {s['final']} 件。",
             f"新規 {s['adopted']} 件、撤回 {s['withdrawn']} 件、分類変更 {s['revised']} 件。", ""]
    if result["checked_only"]:
        lines.extend(["一致した候補のみを最終判定に採用。", ""])
    reasons = {"untested": "追加証拠なし", "confirmed": "初期分類と一致", "adopted": "複数の文脈で一致", "revised": "別の分類を再確認",
               "dominant": "一つの分類に支持が集中", "challenged": "反例1件", "conflict": "根拠が競合", "sparse": "証拠不足"}
    verdicts = {"withheld": "全資料では根拠不足または競合", "agreed": "追加文書の票と全資料の判定が一致",
                "unverified": "追加の票なし", "disputed": "暫定判定と再計算が競合", "mixed": "追加の票に異論あり"}
    lines.extend([f"追加文書の票がすべて全資料の判定と一致した候補は {s['checked']} 件。履歴は暫定判定。文番号と語位置は0始まり。", ""])
    for row in result["decisions"]:
        lines.extend([f"## {show(row['word'])}　{show(row['initial'])} → {show(row['category'])}", ""])
        if not row["history"]:
            lines.append("追加証拠なし。")
        for event in row["history"]:
            refs = "、".join(f"規則{e['rule']}（文{e['sent']} 語{e['position']}）" for e in event["evidence"])
            lines.append(f"- {show(event['doc'])}　{refs}　{reasons[event['reason']]} → {show(event['after'])}")
        if row.get("votes"):
            lines.append("- 追加文書の支持数　" + "、".join(f"{show(k)} {v} 件" for k, v in sorted(row["votes"].items())))
        lines.extend(["", f"全資料で再計算 {show(row['refit'])}　{verdicts[row['verdict']]}。", ""])
    lines.extend(["## 検証に使った規則", ""])
    for idx, rule in enumerate(result["rules"]):
        frame = show(rule["left"] or "文頭") + " … " + show(rule["right"] or "文末")
        anchors = "、".join(show(w) for w in rule["anchors"])
        lines.append(f"- 規則{idx}　{frame} → {show(rule['category'])}　既知語 {anchors}")
    return "\n".join(lines) + "\n"
