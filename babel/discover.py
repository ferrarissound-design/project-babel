"""Public-only clues from ledgers, recurring rows and labelled contexts."""
from collections import Counter, defaultdict
from html import escape

from babel.context import GAP, find_relations
from babel.decipher.numerals import UNIT, list_documents, solve_numerals
from babel.decipher.variants import Normalizer
from babel.restore import Evidence, documents

MISSING = {GAP, "[…]"}


def classify(docs, labels):
    """Transfer a category only within a repeated slot with multiple known occupants."""
    if not isinstance(labels, dict) or not all(isinstance(v, str) and v.strip() for v in labels.values()):
        raise ValueError("categories must map words to nonempty strings")
    if not labels:
        return []
    slots = defaultdict(lambda: defaultdict(dict))
    for key, lines in docs:
        for sent, line in enumerate(lines):
            for i, word in enumerate(line):
                left = line[i - 1] if i else None
                right = line[i + 1] if i + 1 < len(line) else None
                if (left is None and right is None) or MISSING.intersection((left, word, right)):
                    continue
                slots[left, right][word].setdefault(key, {"doc": key, "sent": sent, "position": i})
    evidence = defaultdict(list)
    for (left, right), forms in slots.items():
        known = {w: labels[w] for w in forms if w in labels}
        if len(known) < 2 or len({key for w in known for key in forms[w]}) < 2:
            continue
        anchors = [{"word": w, "category": label, "sources": list(forms[w].values())} for w, label in known.items()]
        for word, refs in forms.items():
            if word not in labels and len(refs) >= 2:
                evidence[word].append({"left": left, "right": right, "sources": list(refs.values()), "anchors": anchors})
    clean = [(k, [[GAP if w in MISSING else w for w in row] for row in rows]) for k, rows in docs]
    pairs = find_relations(Evidence(clean).frames, labels)
    neighbours = {h["word"]: h["anchors"] for h in pairs["hints"]}
    hints = []
    for word in sorted(set(evidence) | set(neighbours)):
        contexts = evidence[word]
        linked = neighbours.get(word, {})
        # A mixed slot is not itself a category vote. It cannot overrule repeated
        # pair evidence, but a unanimous rival slot can.
        unanimous = [c for c in contexts if len({a["category"] for a in c["anchors"]}) == 1]
        classes = {c["anchors"][0]["category"] for c in unanimous} | set(linked.values())
        if not contexts and len(linked) < 2:
            continue
        supported = len(linked) >= 2 or len(unanimous) >= 2 or bool(unanimous and linked)
        category = next(iter(classes)) if len(classes) == 1 and supported else None
        method = "pairs" if len(linked) >= 2 else "additional"
        hints.append({"word": word, "category": category, "contexts": contexts, "linked": linked, "method": method,
                      "reason": "conflict" if len(classes) != 1 else "supported" if supported else "single_context"})
    return hints


def cycles(docs, numbers):
    """Find a recurring column next to a constant marker. Compare up to rotation."""
    groups = defaultdict(list)
    for key, rows in docs:
        if len(rows) < 6:
            continue
        width = min(map(len, rows))
        for pos in range(width):
            seq = [row[pos] for row in rows]
            if MISSING.intersection(seq) or len(set(seq)) < 3:
                continue
            period = len(set(seq))
            # Each phase must have a distinct form and occur for at least two full turns.
            valid = len(seq) >= 2 * period and seq[period:] == seq[:-period]
            start = seq.index(min(seq)) if valid else 0
            order = tuple(seq[start:start + period]) if valid else None
            for side in (-1, 1):
                if not 0 <= pos + side < width:
                    continue
                marker = rows[0][pos + side]
                if marker in MISSING or not all(row[pos + side] == marker for row in rows):
                    continue
                groups[marker, side, pos].append((order, {"doc": key, "rows": len(seq), "first": seq[0]}))
    result = []
    for (marker, side, pos), matches in sorted(groups.items()):
        orders = {order for order, _ in matches}
        if len(matches) < 2 or orders == {None}:
            continue
        order = next(iter(orders)) if len(orders) == 1 else None
        result.append({"marker": marker, "marker_position": pos + side, "position": pos,
                       "order": list(order) if order else None, "period": len(order) if order else None,
                       "values": [numbers.get(w) for w in order] if order else None,
                       "sources": [ref for _, ref in matches]})
    return result


def discover(public):
    docs = list(documents(public))
    labels = public.get("categories", {})
    anchors = {}
    known = public.get("known", [])
    if not isinstance(known, list):
        raise ValueError("known must be a list")
    for entry in known:
        if not isinstance(entry, dict) or not isinstance(entry.get("form"), str) or not entry["form"].strip():
            raise ValueError("known entries require a form")
        meaning = entry.get("meaning")
        if isinstance(meaning, str) and meaning.startswith("#") and meaning[1:].isdecimal():
            word, value = entry["form"], int(meaning[1:])
            if word in MISSING or word == UNIT or value <= 0 or anchors.setdefault(word, value) != value:
                raise ValueError("invalid or conflicting numeral")
    intact = [(key, rows, False) for key, rows in docs if not any(MISSING.intersection(row) for row in rows)]
    counts = Counter(w for _, rows, _ in intact for row in rows for w in row)
    if UNIT in counts:
        raise ValueError("reserved numeral symbol")
    solved = solve_numerals(intact, lambda w: False, counts, sorted(anchors.items()), ledger_anchors=True)
    ledgers = intact
    forms = {w: w for w in counts}
    normalized = False
    if solved["status"] != "solved" and len(docs) >= 3 and any(len(rows) >= 4 for _, rows in docs):
        nz = Normalizer([[w for row in rows for w in row if w not in MISSING] for _, rows in docs])
        vocab = {w for _, rows in docs for row in rows for w in row if w not in MISSING}
        converted = {w: nz.norm(w)[0] for w in sorted(vocab | set(anchors))}
        train = [(k, [[converted[w] for w in row if w not in MISSING] for row in rows],
                  any(MISSING.intersection(row) for row in rows)) for k, rows in docs]
        mapped = {converted[w]: value for w, value in anchors.items()}
        if len(mapped) == len(anchors) and UNIT not in converted.values():
            freq = Counter(w for _, rows, _ in train for row in rows for w in row)
            retry = solve_numerals(train, lambda w: False, freq, sorted(mapped.items()), ledger_anchors=True)
            if retry["status"] == "solved":
                solved, normalized, forms, ledgers = retry, True, converted, train
    numbers = {w: solved["values"][v] for w, v in sorted(forms.items()) if w not in anchors and v in solved["values"]}
    numeric = {"normalized": normalized, "known": anchors, "inferred": numbers, **{k: solved[k] for k in
               ("status", "reason", "relative", "sum_marker", "list_documents", "equations", "rejected")}}
    numeric["ledger_candidates"] = [k for k, rows, _, _ in list_documents(ledgers) if solved["sum_marker"] in rows[-1]]
    recurring = cycles(docs, {**anchors, **numbers})
    hints = classify(docs, labels)
    return {"summary": {"numerals": len(numbers), "cycles": sum(c["period"] is not None for c in recurring),
                        "categories": sum(h["category"] is not None for h in hints)},
            "numerals": numeric, "cycles": recurring, "hints": hints}


def render(result):
    def code(word):
        return "<code>" + escape(str(word)).replace("\n", " ") + "</code>"

    n = result["numerals"]
    lines = ["# バベル v4.2　帳簿・周期・語の分類", "", "## 帳簿から推定した数詞", "",
             f"一覧 {n['list_documents']} 文書。受理した式 {n['equations']} 件、棄却 {n['rejected']} 件。"]
    if n["ledger_candidates"]:
        lines.append("合計行の目印 " + code(n["sum_marker"]) + " がある一覧 " + "、".join(map(code, n["ledger_candidates"])))
    if n["normalized"]:
        lines.append("表記揺れを統合し、欠損のある文書も補助的に使用。")
    if n["relative"]:
        lines.append("単位は未確定。最小の正整数解による相対値。")
    if n["reason"]:
        lines.append(code(n["reason"]))
    for word, value in sorted(n["inferred"].items()):
        lines.append(f"- {code(word)} ≈ {value}")
    lines.extend(["", "## 暦の手がかり", "", "周期は交代勤務や品目の順序でも生じる。暦の単位は未確定。", ""])
    for c in result["cycles"]:
        order = " → ".join(map(code, c["order"])) if c["order"] else "保留（周期が競合）"
        refs = "、".join(code(r["doc"]) for r in c["sources"])
        period = f"周期 {c['period']} 行" if c["period"] else ""
        lines.append(f"- 目印 {code(c['marker'])}　語位置 {c['position']}　{period}　{order}　出典 {refs}")
    lines.extend(["", "## 分類候補", "", "語形の前後と既知語を表示。分類は仮説。", ""])
    for hint in result["hints"]:
        kind = "反復語の組" if hint["method"] == "pairs" else "追加照合"
        lines.append(f"- {code(hint['word'])}　{code(hint['category'] or '保留')}（{kind}）")
        if hint["linked"]:
            lines.append("  - 複数の文脈を共有する既知語 " + "、".join(code(w) for w in hint["linked"]))
        if hint["reason"] != "supported":
            lines.append("  - " + ("分類が競合" if hint["reason"] == "conflict" else "共通の文脈が1種類のみ"))
        for frame in hint["contexts"]:
            refs = "、".join(code(r["doc"]) for r in frame["sources"])
            seeds = "、".join(f"{code(a['word'])}（{code(a['category'])}）" for a in frame["anchors"])
            lines.append(f"  - {code(frame['left'] or '文頭')} … {code(frame['right'] or '文末')}　既知語 {seeds}　出典 {refs}")
    return "\n".join(lines) + "\n"
