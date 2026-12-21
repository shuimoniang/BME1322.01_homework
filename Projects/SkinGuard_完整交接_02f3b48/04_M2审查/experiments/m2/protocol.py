from pathlib import Path
import sys
sys.path.insert(0,str(Path('../architecture-replay/scripts').resolve()))
if not __debug__:
    raise RuntimeError("M2 validation requires Python without -O")
if not (Path(sys.path[0]) / "v6_mm_input.py").is_file():
    raise FileNotFoundError("Expected ../architecture-replay/scripts/v6_mm_input.py relative to the dmy_final run directory")
import v6_mm_input as old
from v6_mm_input import MODEL,REV,sha,digest,key,image_path
RUN = REPORT = Path("m2")
old.BASE=Path("../architecture-replay/.runtime/v6_p0_9b")
old.CARDS=Path("SkinGuard/knowledge_lab_20261217/contrasts.psv")
cards=old.cards
ARMS=['C','two','M2']

def message(r,arm,rev,library):
    if arm not in ARMS or rev not in (0,1):
        raise ValueError("Expected a registered arm and direction")
    if len(set(r["refs"])) != 4 or r["id"] in r["refs"] or len(r["refs"]) != 4 or len(r["images"]) != 5:
        raise ValueError("Expected four distinct training references and five image hashes")
    if len(r["cards"]) > 2 or len(set(r["cards"])) != len(r["cards"]) or any(k not in library for k in r["cards"]):
        raise ValueError("Invalid selected knowledge cards")
    m=old.message(r,"M2",rev,library)
    t=m[0]['content'][-1]
    prefix=old.text(r,'M2',library)
    assert t['text'].startswith(prefix)
    task=t['text'].removeprefix(prefix)
    if arm=='C':
        t['text']=task
    if arm=='M2':
        assert t['text'].startswith(old.evidence(r,'M2',library))
        evidence=''.join(f"知识卡{k}：{library[k]['compare']} {library[k]['question']}" for k in r['cards'])
        t['text']=evidence+t['text'].removeprefix(old.evidence(r,'M2',library))
    return m
