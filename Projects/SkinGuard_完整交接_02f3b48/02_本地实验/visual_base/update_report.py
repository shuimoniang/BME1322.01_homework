from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
s=(p/'report.md').read_text(encoding='utf-8-sig')
a=pd.read_csv(p/'paired.csv')
lines=['| 融合 | FairCal | 对 ResNet 纠正/改错，净差及95%区间 | 对 ViT 纠正/改错，净差及95%区间 |','|---|---|---|---|']
for fair in (0,1):
 for name,arm in [('固定','fixed_platt'),('宽动态','dynamic_platt'),('窄动态','dynamic_narrow_platt')]:
  vals=[]
  for ref in ('resnet_platt','vit_platt'):
   r=a[(a.arm==arm)&(a.fair==fair)&(a.reference==ref)].iloc[0]
   vals.append(f'{int(r.fixed)}/{int(r.harmed)}，{int(r.net)} [{r.net_ci_low:g}, {r.net_ci_high:g}]')
  lines.append(f'| {name} | {"开" if fair else "关"} | {vals[0]} | {vals[1]} |')
start=s.index('| 融合 | FairCal |');end=s.index('\n\n区间是在',start)
s=s[:start]+'\n'.join(lines)+s[end:]
(p/'report.md').write_text(s,encoding='utf-8')
