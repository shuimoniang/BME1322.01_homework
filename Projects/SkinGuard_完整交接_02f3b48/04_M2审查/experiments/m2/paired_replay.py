"""Replay the published M2 and sealed V6 P0 with identical, already calibrated Qwen outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss

HERE=Path(__file__).resolve().parent
LOCK="900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350"

def replay(csv_path, archive_path, truth_path):
    if not csv_path.is_file():raise FileNotFoundError(f"Missing M2 per-case calibrated output: {csv_path}")
    blob=archive_path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=LOCK:raise ValueError("V6 archive hash mismatch")
    archive=json.loads(blob); rows={v['id']:v for v in archive['rows']}
    x=pd.read_csv(csv_path,float_precision='round_trip').sort_values('id').reset_index(drop=True)
    if not x.id.is_unique or set(x.id)!=set(rows) or len(x)!=651 or not x.role.eq('E').all():raise ValueError("Unexpected held-out cases")
    truth=pd.read_csv(truth_path).set_index('DDI_ID').loc[x.id,'malignant'].to_numpy()
    if not np.array_equal(truth,x.y.to_numpy()):raise ValueError("Outcome identity mismatch")
    columns=['M2','B','Q','cut','p1','p2','cut1','cut2']
    if not np.isfinite(x[columns+['offset']].to_numpy()).all() or not x[columns].apply(lambda s:s.between(0,1).all()).all():raise ValueError("Invalid numeric inputs")
    old=[]
    for item in x.itertuples():
        a=rows[item.id]
        if a['fold']!='cv'+str(item.fold+1):raise ValueError("Fold mismatch")
        cfg=archive['settings'][a['fold']]
        m=a['vraw'];model=cfg['platt']['chosen'];b=expit(logit(m)*model['weights'][0]+model['intercept'])
        lock=cfg['locks']['chosen_5']
        old.append((b,a['q'],lock['cal']['delta'][a['est']],lock['cut']))
    stats={}; obs={}; pairs={}
    published=pd.read_csv(HERE/'results/initial.csv'); routes=pd.read_csv(HERE/'results/routes.csv')
    for tag,(b,q,offset,cut) in [('B',x[['B','Q','offset','cut']].to_numpy().T),('C',np.asarray(old).T)]:
        base=expit(logit(.95*b+.05*q)-offset)
        p=expit(logit(.80*b+.05*q+.15*x.M2)-offset)
        hit=p>=cut; gray=p.between(.35,.65); cross=hit!=(base>=cut)
        stats[tag]=dict(n=len(x),correct=int(sum(hit==x.y)),fn=int(sum((~hit)&(x.y==1))),fp=int(sum(hit&(x.y==0))),auc=roc_auc_score(x.y,p),ap=average_precision_score(x.y,p),brier=brier_score_loss(x.y,p))
        if tag=='B':
            reference=published[(published.arm=='M2')&(published.fold=='all')].iloc[0]
            for k in stats[tag]:np.testing.assert_allclose(stats[tag][k],reference[k],atol=1e-10,rtol=0)
        obs[tag]={'initial':(np.ones(len(x),bool),(hit==x.y).to_numpy())}
        for extra in (False,True):
            first=gray|(extra&cross); second=first&x.p1.between(.35,.65); hand=second&x.p2.between(.35,.65)
            final=np.where(second,x.p2>=x.cut2,np.where(first,x.p1>=x.cut1,hit))
            ok=final==x.y; auto=~hand
            k='extra' if extra else 'gray'
            part=dict(p1=int(sum(first)),p2=int(sum(second)),handoff=int(sum(hand)),auto=int(sum(auto)),correct=int(sum(ok&auto)),fn=int(sum(auto&~final&(x.y==1))),fp=int(sum(auto&final&(x.y==0))))
            if tag=='B':
                ref=routes[(routes.arm=='M2')&(routes.extra==extra)].iloc[0]
                if any(part[i]!=ref[i] for i in part):raise ValueError("M2 route reproduction mismatch")
            stats[tag][k]=part;obs[tag][k]=(auto.to_numpy(),ok.to_numpy())
    for stage in obs['B']:
        b,correct_b=obs['B'][stage];c,correct_c=obs['C'][stage];both=b&c
        delta=correct_c.astype(int)-correct_b.astype(int); draws=np.zeros(5000);rng=np.random.default_rng(42)
        for fold in range(5):
            d=delta[both&(x.fold==fold)]
            if len(d):draws+=rng.choice(d,(5000,len(d))).sum(1)
        pairs[stage]=dict(n=int(sum(both)),fixed=int(sum(delta[both]>0)),harmed=int(sum(delta[both]<0)),ci95=np.percentile(draws,[2.5,97.5]).tolist())
    return dict(arms=stats,paired=pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('calibrated','sealed','truth'):p.add_argument(k,type=Path)
    args=p.parse_args();print(json.dumps(replay(args.calibrated,args.sealed,args.truth),indent=2))
