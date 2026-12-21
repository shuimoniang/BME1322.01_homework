from pathlib import Path
import pandas as pd,json
out=Path(__file__).parent
repo=out.parent/'SkinGuard_latest_phase9'
df=pd.DataFrame([json.loads(f.read_bytes()) for f in (repo/'.runtime/experiments/campus_image_pair12').glob('*.json')])
assert len(df)==48 and df.model.nunique()==1 and set(df.token.str.strip())=={'A','B'}
y=pd.read_csv(repo/'phase10/cv5_651_predictions.csv').set_index('DDI_ID')
df['positive']=(df.token.str.strip()=='B')^df.rev
s=df.pivot(index='case',columns=['five','rev'],values='positive')
assert not s.isna().any().any() and len(s)==12
p=y.loc[s.index,['skin_tone','malignant']].copy()
for n,key in [(False,'single'),(True,'five')]:
 a=s[n].mean(axis=1)
 p[key]=a.map({0:'benign',.5:'undecided',1:'malignant'})
 p[key+'_correct']=(a==p.malignant.astype(float))
 print(key,p[key+'_correct'].sum(),int((a==.5).sum()),int(((a==0)&p.malignant).sum()),int(((a==1)&~p.malignant).sum()))
 print(pd.crosstab(p.skin_tone,p[key]))
print(pd.crosstab(p.single,p.five));print(p.to_string())
p.to_csv(repo/'.runtime/experiments/campus_image_pair12/paired.csv')
p.groupby(['skin_tone','malignant','single','five']).size().rename('count').reset_index().to_csv(out/'campus_paired_counts.csv',index=False)

