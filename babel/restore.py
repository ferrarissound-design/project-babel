"""Cross-document restoration of one missing token between two visible neighbours."""
from __future__ import annotations

from collections import defaultdict
from html import escape

from babel.context import GAP, Sides, find_relations

REASONS = {
    "incomplete": "両隣がそろわない",
    "unseen": "他文書に用例なし",
    "sparse": "支持文書が不足",
    "conflict": "異なる語形が出現",
    "supported": "複数文書で一致",
}


def documents(public):
    seen = set()
    if not isinstance(public, dict) or not isinstance(public.get("documents"), list):
        raise ValueError("documents must be a list")
    for i, doc in enumerate(public["documents"]):
        if not isinstance(doc, dict):
            raise ValueError("each document must be an object")
        key = str(doc.get("id", f"d{i + 1:03d}"))
        if key in seen:
            raise ValueError(f"duplicate document id: {key}")
        seen.add(key)
        lines = []
        if not isinstance(doc.get("sentences"), list):
            raise ValueError("sentences must be a list")
        for line in doc["sentences"]:
            if isinstance(line, str) and public.get("has_word_boundaries") is True:
                line = line.split()
            if not isinstance(line, list) or not all(isinstance(w, str) and w.strip() for w in line):
                raise ValueError("provide token lists or whitespace-separated text with has_word_boundaries=true")
            lines.append(line)
        yield key, lines


def _validate_minimum(minimum):
    if type(minimum) is not int or minimum < 2:
        raise ValueError("minimum must be an integer >= 2")


class Evidence:
    def __init__(self, docs):
        self.frames = defaultdict(dict)
        for key, lines in docs:
            for sent, words in enumerate(lines):
                for pos in range(1, len(words) - 1):
                    left, word, right = words[pos - 1:pos + 2]
                    if GAP not in (left, word, right):
                        by_doc = self.frames[left, right].setdefault(key, {})
                        by_doc.setdefault(word, {"sent": sent, "position": pos})

    def query(self, doc, left, right, minimum=2):
        _validate_minimum(minimum)
        candidates = defaultdict(list)
        changes = []
        selected = None
        reason = "unseen"
        if left in (None, GAP) or right in (None, GAP):
            reason = "incomplete"
        else:
            for key, matches in self.frames.get((left, right), {}).items():
                if key == doc:
                    continue
                for word, source in matches.items():
                    candidates[word].append({"doc": key, **source})
                previous = reason
                if len(candidates) > 1:
                    reason, selected = "conflict", None
                else:
                    only = next(iter(candidates))
                    if len(candidates[only]) >= minimum:
                        reason, selected = "supported", only
                    else:
                        reason = "sparse"
                if previous != reason:
                    changes.append({"after_doc": key, "reason": reason, "selected": selected})
        return {"left": left, "right": right, "selected": selected, "reason": reason,
                "candidates": dict(candidates), "history": changes}


def restore(public, minimum=2, *, extended=False, relations=False):
    _validate_minimum(minimum)
    docs = list(documents(public))
    evidence = Evidence(docs)
    sides = Sides(docs) if extended else None
    gaps = []
    for key, lines in docs:
        for sent, words in enumerate(lines):
            for pos, word in enumerate(words):
                if word == GAP:
                    left = words[pos - 1] if pos else None
                    right = words[pos + 1] if pos + 1 < len(words) else None
                    gaps.append({"doc": key, "sent": sent, "position": pos, **evidence.query(key, left, right, minimum)})
                    if sides is not None:
                        gaps[-1]["extra"] = sides.query(key, words[max(0, pos - 2):pos], words[pos + 1:pos + 3], gaps[-1], minimum)
    proposed = sum(g["selected"] is not None for g in gaps)
    revoked = sum(g["selected"] is None and any(h["selected"] is not None for h in g["history"]) for g in gaps)
    result = {"minimum": minimum, "summary": {"gaps": len(gaps), "proposed": proposed, "withheld": len(gaps) - proposed,
                                            "revoked": revoked}, "gaps": gaps}
    if extended:
        result["summary"]["extra"] = sum(g["extra"] is not None for g in gaps)
    if relations:
        result["relations"] = find_relations(evidence.frames, public.get("categories", {}))
        result["summary"]["pairs"] = len(result["relations"]["edges"])
    return result


def render(result):
    def literal(value):
        return "<code>" + escape(value).replace("|", "&#124;").replace("\n", " ") + "</code>"

    s = result["summary"]
    lines = ["# バベル v4　欠損語の復元", "",
             f"欠損 {s['gaps']} 件、候補 {s['proposed']} 件、保留 {s['withheld']} 件（うち撤回 {s['revoked']} 件）。",
             f"両隣が一致する他の {result['minimum']} 文書以上で語形が一つに絞れた場合に提示。意味や正しさは未確認。",
             "文番号と語位置は0始まり。履歴は入力順。", ""]
    if "extra" in s:
        lines.extend([f"通常判定の保留のうち、左右2語ずつから追加候補を出せたのは {s['extra']} 件。", ""])
    for g in result["gaps"]:
        lines.extend([f"## {literal(g['doc'])} · 文 {g['sent']} · 位置 {g['position']}", "",
                      f"{literal(g['left'] or '…')} **{literal(g['selected'] or '保留')}** {literal(g['right'] or '…')}　{REASONS[g['reason']]}", ""])
        for word, sources in g["candidates"].items():
            refs = "、".join(f"{literal(r['doc'])} 文{r['sent']} 語{r['position']}" for r in sources)
            lines.append(f"- {literal(word)}（{len(sources)} 文書） {refs}")
        if extra := g.get("extra"):
            lines.extend([f"追加候補 {literal(extra['word'])}（通常判定は保留、左右合わせて {extra['documents']} 文書）"])
            for side, label in (("left", "直前"), ("right", "直後")):
                refs = "、".join(f"{literal(r['doc'])} 文{r['sent']} 語{r['position']}" for r in extra["sources"][side])
                lines.append(f"- {label} {literal(' '.join(extra[side]))}　{refs}")
            lines.append("")
        if g["history"]:
            steps = []
            for h in g["history"]:
                note = REASONS[h["reason"]]
                if h["selected"] is not None:
                    note += " " + literal(h["selected"])
                elif h["reason"] == "conflict" and any(step["selected"] is not None for step in g["history"]):
                    note += "（撤回）"
                steps.append(f"{literal(h['after_doc'])} で{note}")
            lines.extend(["", " → ".join(steps), ""])
    if "relations" in result:
        lines.extend(["## 同じ文脈に現れる語", "", "語の使われ方が似ていても、意味が同じとは限らない。", ""])
        for edge in result["relations"]["edges"]:
            contexts = "、".join(literal(c["left"] + " … " + c["right"]) for c in edge["contexts"])
            lines.append(f"- {literal(edge['a'])} と {literal(edge['b'])}　{contexts}")
        for hint in result["relations"]["hints"]:
            refs = "、".join(f"{literal(w)}（{literal(c)}）" for w, c in hint["anchors"].items())
            lines.extend(["", f"{literal(hint['word'])} の分類候補 **{literal(hint['category'] or '保留')}**　根拠 {refs}"])
    return "\n".join(lines)
