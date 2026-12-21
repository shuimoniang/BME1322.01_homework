from protocol import *
import json,numpy as np
rows=[r for r in json.loads((RUN/'inputs.json').read_text()) if r['pilot']]
assert len(rows)==20
for arm in ARMS:
    data=[json.loads((RUN/'cache'/(key(r,message(r,arm,v,cards()))+'.json')).read_text()) for r in rows for v in (0,1)]
    ok=sum(t['top'] in [32,33] for t in data)
    print(arm,ok,np.std([t['d'] for t in data]),flush=True)
    assert ok>=36 and np.std([t['d'] for t in data])>0
