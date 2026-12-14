"""Frozen v4.4 cross-document challenge, outside PUD. No target word meanings enter transfer."""
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path
from babel.transfer import transfer

PIN = "9586bd8228a747962df1ee8692730422fb7eb2ec"
BASE = f"https://raw.githubusercontent.com/midvash/bible-data/{PIN}/versions/"
BOOKS = "Gen Exod Num Deut Matt Mark Luke John Acts".split()
OUT = Path(__file__).parent / "results"
# Fixed, deliberately limited semantic check. Not an exhaustive dictionary.
# English surface form -> category, accepted Latin surface forms.
GOLD_RAW = """
moses person moses moyses moysen moysi moysis moyse
aaron person aaron aaronem aaronis
abraham person abraham abrahae abrahamo abrahamum
isaac person isaac isaaci isaacum
jacob person jacob iacob jacobi iacobi
joseph person joseph ioseph josephum iosephum
pharaoh person pharao pharaonis pharaonem pharaone
jesus person jesus iesus jesu iesu jesum iesum
peter person petrus petri petrum petro
paul person paulus pauli paulum paulo
john person joannes ioannes johannes joannem ioannem joannis ioannis joanne ioanne
mary person maria mariam mariae
judas person judas iudas judam iudam judae iudae
pilate person pilatus pilati pilatum pilato
herod person herodes herodis herodem herode
egypt place aegyptus aegypti aegyptum aegypto
jerusalem place jerusalem ierusalem hierusalem hierosolyma hierosolymam hierosolymis
jordan place jordanis iordanis jordanem iordanem jordane iordane
galilee place galilaea galilaeam galilaeae
nazareth place nazareth nazaret
bethlehem place bethlehem bethleem
damascus place damascus damasci damascum damasco
rome place roma romae romam
israel place israel israhel
camel animal camelus cameli camelum camelo camelorum camelis
camels animal cameli camelos camelorum camelis
sheep animal ovis oves ovium ovibus
goat animal caper capra hircus caprum hircum
goats animal capri capras hirci hircos caprarum hircorum
fish animal piscis pisces piscem piscium piscibus
horses animal equi equos equorum equis
serpent animal serpens serpentem serpentis serpente
lamb animal agnus agnum agni agno
dove animal columba columbam columbae
bread object panis panem pane
water object aqua aquam aquae
wine object vinum vini vino
silver object argentum argenti argento
gold object aurum auri auro
sword object gladius gladium gladii gladio
altar object altare altaris altari
temple object templum templi templo
ark object arca arcam arcae
wilderness place desertum deserto deserti solitudo solitudine
mountain place mons montem monte montis
river place flumen fluminis flumine fluvius fluvium fluvio
sea place mare maris mari
"""
gold = {}
for line in GOLD_RAW.strip().splitlines():
    en, cat, *la = line.split()
    gold[en] = (cat, set(la))

def norm(t):
    return unicodedata.normalize("NFC",t).casefold().replace("æ","ae").replace("œ","oe")

def tokens(t):
    return re.findall(r"[^\W\d_]+", norm(t), flags=re.UNICODE)

def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def write(name,x):
    path=OUT/name
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(lang,edition):
    url=BASE+f"{lang}/{edition}/{edition}.json"
    with urllib.request.urlopen(url,timeout=120) as r:
        raw=r.read()
    data=json.loads(raw)
    docs={}
    for book in data["books"]:
        if book["book"] not in BOOKS:
            continue
        for chapter in book["chapters"]:
            key=f"{book['book']}:{chapter['chapter']}"
            lines=[tokens(v["text"]) for v in chapter["verses"]]
            docs[key]=[line for line in lines if line]
    return docs,{"url":url,"sha256":hashlib.sha256(raw).hexdigest()}

def cipher(w):
    return "g"+hashlib.sha256(("babel-latin-v44-fixed-20261214:"+w).encode()).hexdigest()[:20]

def corpus(d):
    return {"has_word_boundaries":True,"documents":[{"id":key,"sentences":d[key]} for key in sorted(d)]}

def permute(d,seed,within):
    rng=random.Random(seed)
    groups=defaultdict(list)
    for key in sorted(d):
        groups[key.split(":")[0] if within else "*"].append(key)
    result={}
    for keys in groups.values():
        if len(keys)<2:
            raise ValueError("Cannot derange group")
        other=keys[:]
        while any(a==b for a,b in zip(keys,other)):
            rng.shuffle(other)
        result.update({a:d[b] for a,b in zip(keys,other)})
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    en, en_meta=load("en","kjv")
    la, la_meta=load("la","clem")
    shared=sorted(en.keys() & la.keys())
    assert len(shared)>=200, len(shared)
    en={k:en[k] for k in shared}
    la={k:la[k] for k in shared}
    decode={cipher(w):w for lines in la.values() for line in lines for w in line}
    assert len(decode)==len(set(w for lines in la.values() for line in lines for w in line))
    encoded={k:[[cipher(w) for w in line] for line in lines] for k,lines in la.items()}
    src=corpus(en)
    src["categories"]={w:cat for w,(cat,_) in gold.items()}
    dst=corpus(encoded)
    meta={"dataset_pin":PIN,"english":en_meta,"latin":la_meta,"books":BOOKS,"paired_chapters":len(shared),
          "english_tokens":sum(len(l) for v in en.values() for l in v),"latin_tokens":sum(len(l) for v in la.values() for l in v),
          "english_input_hash":digest(src),"encoded_latin_input_hash":digest(dst),"semantic_check_size":len(gold),
          "notes":"Chapter IDs only; no verse IDs paired, no target categories. Versification can differ. Exact surface-word mappings are manually preregistered, non-exhaustive. Not a blind test on an unknown language."}
    write("input-meta.json",meta)
    result=transfer(src,dst)
    lock=write("predictions.json",result)
    controls={}
    for within in (False,True):
        key="within_book" if within else "global"
        controls[key]=[]
        for seed in range(3):
            r=transfer(src,corpus(permute(encoded,seed,within)))
            controls[key].append({"seed":seed,**r["summary"]})
    # Gold target names are read only for reporting after the predictions are locked.
    checks=[]
    unmasked=[]
    for m in result["matches"]:
        word=decode[m["target"]]
        row={"english":m["source"],"encoded":m["target"],"latin":word,"dice":m["dice"],
             "shared_chapters":len(m["shared"]),"p":m["adjusted_p"],"category":m["category"]}
        unmasked.append(row)
        if row["english"] in gold:
            cat,accepted=gold[row["english"]]
            checks.append({**row,"in_fixed_list":word in accepted,"expected":sorted(accepted)})
    summary={"input":meta,"prediction_sha256":lock,"summary":result["summary"],"order":result["order"],
             "controls":controls,"fixed_list":{"size":len(gold),"matched":len(checks),"in_fixed_list":sum(c["in_fixed_list"] for c in checks),
             "not_in_fixed_list":sum(not c["in_fixed_list"] for c in checks),"details":checks},
             "all_pairs_unmasked":unmasked}
    write("evaluation.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="all_pairs_unmasked"},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
