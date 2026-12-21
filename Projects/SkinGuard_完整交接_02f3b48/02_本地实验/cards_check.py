import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
out=Path(__file__).parent
r=out.parent/'SkinGuard_C_replay_9B'
x=pd.read_csv(r/'calibrated.csv',float_precision='round_trip')
a=pd.DataFrame(json.loads((r/'inputs.json').read_bytes()))
x=x.merge(a[['fold','role','id','cards']],on=['fold','role','id'],validate='1:1')
assert len(x)==651
truth=pd.read_csv(out.parent/'SkinGuard_latest_phase9/phase10/cv5_651_predictions.csv').set_index('DDI_ID').loc[x.id]
assert np.array_equal(truth.malignant,x.y)
g=truth.skin_tone.values
y=x.y.values.astype(bool)
h={};p={}
for k in ['C','two','M2']:
 p[k]=expit(logit(.8*x.B+.05*x.Q+.15*x[k])-x.offset).to_numpy()
 h[k]=p[k]>=x.cut.to_numpy()
 print(k,'correct FN FP, individual V AUC, fused AUC',sum(h[k]==y),sum(~h[k]&y),sum(h[k]&~y),roc_auc_score(y,x[k]),roc_auc_score(y,p[k]))
fix=(h['C']!=y)&(h['M2']==y);harm=(h['C']==y)&(h['M2']!=y)
assert (fix.sum(),harm.sum())==(5,4)
print('fixed cancer/benign, harmed cancer/benign',sum(fix&y),sum(fix&~y),sum(harm&y),sum(harm&~y))
print('cards',x.cards.map(len).value_counts().to_dict())
rows=[]
for i in ['all',12,34,56]+[f'G{k:02d}' for k in range(1,19)]:
 m=np.ones(len(x),bool) if i=='all' else (g==i if isinstance(i,int) else x.cards.map(lambda c:i in c).values)
 rows.append([i,sum(m),sum(m&y),sum(m&fix&y),sum(m&fix&~y),sum(m&harm&y),sum(m&harm&~y)])
t=pd.DataFrame(rows,columns=['group_or_card','n','malignant','recovered_fn','removed_fp','new_fn','new_fp'])
print(t.to_string(index=False));t.to_csv(out/'card_pairs.csv',index=False)
for i in np.where(fix|harm)[0]:print(x.id.iloc[i],g[i],int(y[i]),x.cards.iloc[i],round(p['C'][i],4),round(p['M2'][i],4),round(x.cut.iloc[i],4))

