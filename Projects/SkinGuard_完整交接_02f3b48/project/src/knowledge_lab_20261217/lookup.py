"""Offline reference guide, standard library only. No target diagnosis or model transport."""
from __future__ import annotations
import argparse, csv, hashlib, json, re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SCOPE = "sg-derm-20261217.1"
SEALED = "1cf978d749edefb95e7a05757ddebfc56b49d49ea1cee153670772737f6681a7"
META = "a26ee40cb9766294c8bc4e3e62d9cd8bc1dd1fbca1881c28f724e41c827cdd2c"
PAD = {"MEL":"03","NEV":"01","SCC":"21","SEK":"12","BCC":"17","ACK":"16"}
CUES = {"colour:high":("G01","G14"),"colour:low":("G17",),
        "red:high":("G02","G08","G11"),"dark:high":("G01","G17","G14"),
        "texture:high":("G04","G08","G16"),"texture:low":("G03","G07"),
        "balance:high":("G01","G14")}
DATA = ("conditions.psv","contrasts.psv","sources.json")
def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def psv(name):
    with (BASE/name).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f,delimiter="|"))
    if not all(all(v for v in r.values()) and None not in r for r in rows): raise ValueError("Malformed row")
    z = {r["id"]:r for r in rows}
    if len(z)!=len(rows): raise ValueError("Duplicate ID")
    return z
def split(text): return text.split()
def check(test, why):
    if not test: raise ValueError(why)
class Guide:
    def __init__(self):
        self.conditions=psv(DATA[0]); self.guides=psv(DATA[1])
        self.sources=json.loads((BASE/DATA[2]).read_text("utf-8"))
        self.index={r["ddi_label"]:k for k,r in self.conditions.items()}
        check(len(self.conditions)==len(self.index)==78 and len(self.guides)==18,"Version content count")
        check(len(self.sources)==len(set(s["url"] for s in self.sources.values()))==93,"Sources count")
        check(all(urlsplit(s["url"]).scheme=="https" and urlsplit(s["url"]).hostname in
              {"www.aad.org","www.cancer.gov","dermnetnz.org","my.clevelandclinic.org","pmc.ncbi.nlm.nih.gov",
               "pubmed.ncbi.nlm.nih.gov","www.ncbi.nlm.nih.gov"} for s in self.sources.values()),"Source URL")
        graph=set()
        for k,r in self.conditions.items():
            check(set(split(r["compare"]))<=self.conditions.keys()-{k},"Broken reference "+k)
            check(set(split(r["sources"]))<=self.sources.keys(),"Invalid source "+k)
            graph.update(split(r["sources"]))
        for k,r in self.guides.items():
            check(len(set(split(r["cases"])))>=2 and set(split(r["cases"]))<=self.conditions.keys(),"Broken comparison "+k)
        check(set(PAD.values())<=self.conditions.keys(),"PAD index")
        self.fingerprint={x:digest(BASE/x) for x in DATA}
        self.unused=sorted(self.sources.keys()-graph)
    def by_label(self,label,source="DDI"):
        if source not in ("DDI","PAD"): raise ValueError("Unrecognised data source")
        return (self.index if source=="DDI" else PAD).get(label)
    def links(self,k):
        return [self.sources[j] for j in split(self.conditions[k]["sources"])]
    def detail(self,k):
        r=self.conditions[k]
        return dict(id="D"+k,name=r["name"],scope=r["scope"],appearance=r["appearance"],
                    distinguish=r["distinguish"],verify=r["verify"],citations=self.links(k),
                    compare=[self.conditions[t]["name"] for t in split(r["compare"])])
    def contrast(self,k):
        v=self.guides[k]; ids=split(v["cases"])
        citations={a["url"]:a for j in ids for a in self.links(j)}
        return dict(id=k,title=v["title"],possibilities=[self.conditions[j]["name"] for j in ids],
                    compare=v["compare"],verify=v["question"],citations=list(citations.values()))
    def browse(self,query):
        s=query.strip().lower()
        if not s:return []
        rank=[]
        if s.upper() in self.guides: return [self.contrast(s.upper())]
        if re.fullmatch(r"d\d\d",s) and s[1:] in self.conditions:return [self.detail(s[1:])]
        for k,r in self.conditions.items():
            if s in (r["ddi_label"],r["name"].lower()):return [self.detail(k)]
            if len(s)>1 and s in r["name"].lower():rank.append((10+len(s),k))
        for k,r in self.guides.items():
            matches={w for w in split(r["keywords"]) if w in s or (len(s)>1 and s in w)}
            if matches:rank.append((sum(map(len,matches)),k))
        return [self.contrast(k) if k in self.guides else self.detail(k) for _,k in sorted(rank,key=lambda x:(-x[0],x[1]))[:4]]
    def _from_refs(self,labels,observed):
        # No hard inference from a pixel statistic. Reference names account for one slot each.
        ranks=Counter(self.by_label(label) for label in labels)
        chosen=[k for k,_ in ranks.most_common() if k is not None]
        matched=[f"{k}:{v}" for k,v in observed.items() if f"{k}:{v}" in CUES]
        contrasts=[]
        for key,r in self.guides.items():
            shared=set(split(r["cases"])).intersection(chosen)
            cues=[m for m in matched if key in CUES[m]]
            if shared:contrasts.append((len(shared),len(cues),key))
        contrasts.sort(key=lambda z:(-z[0],-z[1],z[2]))
        suggestions=[self.contrast(v[2]) for v in contrasts[:2]]
        return dict(version=SCOPE,meaning="这些是参照库的文献线索，目标病例的体征和病名待核实。",
                    measurements=observed,conditions=[self.detail(k) for k in chosen],
                    comparisons=suggestions,unmapped=ranks.get(None,0))
class Frozen:
    def __init__(self,ddi_root):
        path=ROOT/".runtime/video/revision4/visual_bound.json"
        meta=Path(ddi_root)/"ddi_metadata.csv"
        check(digest(path)==SEALED and digest(meta)==META,"Frozen input mismatch")
        self.folds=json.loads(path.read_bytes())["folds"]
        self.guide=Guide()
        with meta.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        self.banks={}
        self.rows={}
        for fold,doc in self.folds.items():
            allowed=set(doc["F"]);held=set(doc["E"])
            check(not allowed.intersection(held),"F/E must not overlap")
            self.banks[fold]={int(r["DDI_ID"]):r["disease"] for r in rows if int(r["DDI_ID"]) in allowed}
            check(self.banks[fold].keys()==allowed,"Bad training pool")
            self.rows[fold]={r["id"]:dict(refs=tuple(r["refs0"]),obs=dict(r["observations"])) for r in doc["rows"]}
            check(self.rows[fold].keys()==held,"Bad outer partition")
    def lookup(self,fold,did):
        check(type(did) is int and fold in self.rows and did in self.rows[fold],"Unknown fold/target combination")
        row=self.rows[fold][did];refs=row["refs"];bank=self.banks[fold]
        check(len(refs)==len(set(refs))==4 and did not in refs and set(refs)<=bank.keys(),"Bad reference pool")
        return self.guide._from_refs([bank[i] for i in refs],row["obs"])
if __name__=="__main__":
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group(required=True)
    g.add_argument("--query");g.add_argument("--case",type=int)
    a.add_argument("--fold",choices=["cv1","cv2","cv3","cv4","cv5"])
    a.add_argument("--ddi-root",type=Path)
    t=a.parse_args()
    if t.query is not None:
        if t.fold or t.ddi_root:a.error("Use --query alone for educational browsing.")
        result=Guide().browse(t.query)
    else:
        if not t.fold or not t.ddi_root:a.error("--case requires --fold and --ddi-root")
        result=Frozen(t.ddi_root).lookup(t.fold,t.case)
    print(json.dumps(result,indent=2,ensure_ascii=False))
