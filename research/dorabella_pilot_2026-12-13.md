# Dorabella cipher pilot — 2026-12-13

## Scope
Historical unresolved cryptogram (1897-07-14). This is an exploratory analysis, not a decipherment or preregistered test. Transcription: https://github.com/cjager13/Dorabella-cipher-tests/blob/main/Dorabella_transcription.csv . The 87 glyphs occupy three rows (29/31/27). A–X are neutral shape labels ordered by arc count, then direction; the dot after glyph 65 is excluded. Nine ambiguous positions are recorded in the corpus. No parallel text or known meanings are supplied. Each row is treated as a sequence for analysis, not assumed to be a sentence.

## BABEL execution
- Input: [corpus](../external/inbox/dorabella-1897-20261213/corpus.json)
- [External prediction](../external/predictions/dorabella-1897-20261213/attempt-001.json), [Actions run](https://github.com/ferrarissound-design/project-babel/actions/runs/49082229326)
- Legacy external engine v1.8.0; fingerprint 9d249561e3b357d1.
- 22 distinct proposed segments, zero semantic claims; all 22 undetermined.
- No affixes or syntax detected; syntax shuffle p=1 (199 shuffles).
- The ledger records first attempt, no answer present. There is no ground truth for scoring.
- This result is specific to this engine and this small sample; it does not prove the message has no meaning. Decode v2 and the standalone structure module were not run.

## Independent shape analysis (not BABEL output)
20 observed types; index of coincidence 0.0585404972. Each row was shuffled independently, retaining its symbol frequencies and length. 20,000 replicates, Python random.Random(20261213). All p values are upper-tail Monte Carlo estimates with +1 correction.

| Statistic | Observed | Null mean | Raw p |
|---|---:|---:|---:|
| Adjacent opposite directions | 25 | 12.5895 | 0.000350 |
| Repeated bigram pairs | 20 | 11.7886 | 0.016149 |
| Repeated trigram pairs | 4 | 0.62725 | 0.006900 |
| Adjacent equal arc count | 27 | 27.23305 | 0.564422 |
| Adjacent equal direction | 16 | 12.9162 | 0.200790 |

Opposite-direction excess is an already reported observation, not a new discovery: https://cyphersolver.com/dorabella.html . Across all 512 combinations of the nine alternate readings, opposite-direction count ranges 23–28, and trigram pair count 2–4. These are count ranges, not p-value robustness estimates. The simple shuffle null cannot discriminate language, encryption or writing habits. Exploratory multiplicity and uncertainty should be taken into account; the row boundaries may not be word or sentence boundaries.

## Reproduce independent analysis
Run from repository root (Python standard library):

```python
import json
from collections import Counter
from itertools import product
from pathlib import Path
import random

doc = json.loads(Path("external/inbox/dorabella-1897-20261213/corpus.json").read_text())["documents"][0]
lines = doc["sentences"]
def stats(rows):
    pairs = [(a, b) for r in rows for a, b in zip(r, r[1:])]
    d = lambda a: (ord(a)-65) % 8
    l = lambda a: (ord(a)-65) // 8
    bg = Counter(pairs)
    tg = Counter(tuple(r[i:i+3]) for r in rows for i in range(len(r)-2))
    return (sum((d(a)-d(b)) % 8 == 4 for a,b in pairs),
            sum(v*(v-1)//2 for v in bg.values()),
            sum(v*(v-1)//2 for v in tg.values()),
            sum(l(a)==l(b) for a,b in pairs),
            sum(d(a)==d(b) for a,b in pairs))
obs = stats(lines)
rng = random.Random(20261213)
N = 20000
sums, exceed = [0]*5, [0]*5
for _ in range(N):
    sh = [list(r) for r in lines]
    for row in sh:
        rng.shuffle(row)
    v = stats(sh)
    sums = [a+b for a,b in zip(sums,v)]
    exceed = [a+(b>=c) for a,b,c in zip(exceed,v,obs)]
print(obs, [x/N for x in sums], [(x+1)/(N+1) for x in exceed])
alts = doc["meta"]["uncertain_positions"]
variants = []
for bits in product([0,1], repeat=len(alts)):
    z = list("".join(lines))
    for a,b in zip(alts,bits):
        if b:
            z[a["position"]-1] = a["alternate"]
    variants.append(stats([z[:29],z[29:60],z[60:]]))
print([(min(v[i] for v in variants), max(v[i] for v in variants)) for i in range(5)])
```

## Next step
Compare shape-factor models (arc count and direction separately) against ordinary substitution, then use pair-preserving controls and evaluate on independently encrypted positive controls before claiming any reading. Main branch and engine are unchanged.
