"""Cross-language word hypotheses from explicitly paired document IDs."""
from collections import Counter, defaultdict
from html import escape
from itertools import combinations
from math import comb

from babel.discover import MISSING
from babel.restore import documents


def _read(public):
    docs = dict(documents(public))
    if any(not isinstance(d.get("id"), str) or not d["id"].strip() for d in public["documents"]):
        raise ValueError("両資料の全ての文書に対応を示す文字列の id が必要です")
    labels = public.get("categories", {})
    if not isinstance(labels, dict) or not all(isinstance(v, str) and v.strip() for v in labels.values()):
        raise ValueError("categories must map words to nonempty strings")
    return docs, labels


def _index(docs, keys):
    positions = defaultdict(dict)
    for key in keys:
        for sent, line in enumerate(docs[key]):
            for pos, word in enumerate(line):
                if word not in MISSING:
                    refs = positions[word]
                    refs[key] = None if key in refs else (sent, pos)
    return {word: refs for word, refs in positions.items() if 3 <= len(refs) <= len(keys) // 2}


def _overlap_tail(n, a, b, shared):
    # Uniform random document sets of fixed sizes. This null ignores topic and length.
    return sum(comb(a, i) * comb(n - a, b - i) for i in range(shared, min(a, b) + 1)) / comb(n, b)


def _winners(rows):
    selected = {}
    for word, options in rows.items():
        options.sort(reverse=True)
        best, candidate = options[0]
        runner = options[1][0] if len(options) > 1 else 0
        if best >= 0.7 and best - runner >= 0.1 - 1e-12:
            selected[word] = (candidate, runner)
    return selected


def _order(matches, src, dst):
    by_doc = defaultdict(list)
    for match in matches:
        for key in match["shared"]:
            a = src[match["source"]][key]
            b = dst[match["target"]][key]
            if a is not None and b is not None:
                by_doc[key].append((a, b))
    same = total = 0
    examples = []
    for key, entries in sorted(by_doc.items()):
        for (a, b), (x, y) in combinations(entries, 2):
            if a[0] == x[0] and b[0] == y[0]:
                total += 1
                agree = (a[1] < x[1]) == (b[1] < y[1])
                same += int(agree)
                if len(examples) < 10:
                    examples.append({"doc": key, "source": [a, x], "target": [b, y], "same": agree})
    return {"pairs": total, "same": same, "fraction": round(same / total, 4) if total else None, "examples": examples}


def transfer(reference, target):
    source, labels = _read(reference)
    destination, known = _read(target)
    keys = sorted(source.keys() & destination.keys())
    if not keys:
        raise ValueError("対応する文書IDがありません")
    src, dst = _index(source, keys), _index(destination, keys)
    tests = len(src) * len(dst)
    inverted = defaultdict(list)
    for word, refs in dst.items():
        for key in refs:
            inverted[key].append(word)
    forward, reverse = defaultdict(list), defaultdict(list)
    for word, refs in src.items():
        counts = Counter(other for key in refs for other in inverted[key])
        for other, common in counts.items():
            score = 2 * common / (len(refs) + len(dst[other]))
            forward[word].append((score, other))
            reverse[other].append((score, word))
    best, inverse = _winners(forward), _winners(reverse)
    matches = []
    for word, (other, runner) in sorted(best.items()):
        if other not in inverse or inverse[other][0] != word:
            continue
        shared = sorted(src[word].keys() & dst[other].keys())
        if len(shared) < 3:
            continue
        a, b = len(src[word]), len(dst[other])
        adjusted = min(1.0, tests * _overlap_tail(len(keys), a, b, len(shared)))
        if adjusted > 0.05:
            continue
        category = labels.get(word)
        status = "unlabelled" if category is None else "proposed"
        if category and other in known:
            status = "confirmed" if known[other] == category else "conflict"
        matches.append({"source": word, "target": other, "shared": shared, "source_docs": a, "target_docs": b,
                        "dice": round(2 * len(shared) / (a + b), 5), "runner_up": [round(runner, 5), round(inverse[other][1], 5)],
                        "adjusted_p": adjusted, "status": status, "source_category": category, "known": known.get(other),
                        "category": category if status == "proposed" else None})
    summary = {"paired": len(keys), "source_only": len(source) - len(keys), "target_only": len(destination) - len(keys),
               "source_types": len(src), "target_types": len(dst), "tests": tests, "matches": len(matches),
               "proposed": sum(m["category"] is not None for m in matches),
               "conflicts": sum(m["status"] == "conflict" for m in matches)}
    return {"summary": summary, "matches": matches, "order": _order(matches, src, dst)}


def render(result):
    def code(value):
        return "<code>" + escape(value).replace("\n", " ") + "</code>"

    s, order = result["summary"], result["order"]
    lines = ["# バベル v4.4　文書の対応から語を照合", "",
             f"対応する文書 {s['paired']} 組。語の対応候補 {s['matches']} 組、分類の新規候補 {s['proposed']} 件、競合 {s['conflicts']} 件。",
             f"片側だけの文書は参照側 {s['source_only']} 件、調査側 {s['target_only']} 件を除外。",
             "同じ話題の語や決まり文句も対応することがある。翻訳・言語の系統は未確認。", "",
             "## 語順の比較", ""]
    if order["pairs"]:
        lines.append(f"両側で同じ文に現れた語の組 {order['pairs']} 件中、順序が同じものは {order['same']} 件。")
    else:
        lines.append("比較可能な組なし。")
    lines.extend(["", "## 語の対応候補", ""])
    if not result["matches"]:
        lines.append("条件を満たす対応なし。")
    for m in result["matches"]:
        note = {"proposed": "分類候補", "conflict": "既知の分類と競合・保留", "confirmed": "既知の分類と一致", "unlabelled": "参照側の分類なし"}[m["status"]]
        lines.append(f"- {code(m['source'])} → {code(m['target'])}　{note} {code(m['source_category'] or '—')}")
        if m["known"]:
            lines.append(f"  - 調査側の既知分類 {code(m['known'])}")
        lines.append(f"  - 出現文書数 {m['source_docs']} / {m['target_docs']}、Dice 係数 {m['dice']}、補正後 p 値 {m['adjusted_p']:.3g}")
        lines.append("  - 共通の文書 " + "、".join(map(code, m["shared"])))
    return "\n".join(lines) + "\n"
