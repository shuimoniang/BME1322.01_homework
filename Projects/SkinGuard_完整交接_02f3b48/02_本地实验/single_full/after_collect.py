from pathlib import Path
import sys,time,subprocess,json,shutil,hashlib
import pandas as pd
import psutil
here=Path(__file__).resolve().parent
root=here.parents[1]
d=root/'SkinGuard_latest_phase9/.runtime/experiments/single_full'
dest=root.parent/'BME1322-dmy/project/results/single_full'
collector=int(sys.argv[1])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
 print('Waiting for collector',collector,flush=True)
 while psutil.pid_exists(collector):
  if 'collect.py' not in ' '.join(psutil.Process(collector).cmdline()):break
  time.sleep(30)
 if not (d/'scores.csv').exists():raise RuntimeError('Collection incomplete. Check collect.err and resume from cache.')
 m=json.loads((d/'manifest.json').read_bytes())
 sample=set(json.loads((d/'audit_ids.json').read_bytes())['ids'])
 expected={r['forward'] for r in m['rows']}|{r['reverse'] for r in m['rows'] if r['role']=='E' and r['id'] in sample}
 assert len(expected)==1407
 for key in expected:
  o=json.loads((d/'receipts'/(key+'.json')).read_bytes())
  assert key==o['key'] and o['response']['model']=='qwen-instruct'
 subprocess.run([sys.executable,'-B','-X','utf8',str(here/'evaluate.py')],check=True)
 locks=pd.DataFrame(json.loads((d/'locked.json').read_bytes())['locks'])
 metrics=pd.read_csv(d/'metrics.csv')
 assert len(locks)==40 and len(metrics)==8 and locks.specificity.min()>=.8
 assert (metrics.correct+metrics.fn+metrics.fp==651).all()
 assert (metrics.auto_n+metrics.handoff==651).all()
 dest.mkdir(parents=True,exist_ok=True)
 for f in ['metrics.csv','paired.csv']:shutil.copyfile(d/f,dest/f)
 locks['B_pct']=100-(locks.q+locks.v)/10;locks['Q_pct']=locks.q/10;locks['V_pct']=locks.v/10
 locks[['fold','arm','fair','B_pct','Q_pct','V_pct','specificity','fn','fp','worst','loss','cut']].to_csv(dest/'development_locks.csv',index=False)
 from scipy.stats import binomtest
 from scipy.special import expit
 t=pd.read_csv(d/'scores.csv')
 t=t[t.ab_audit];assert len(t)==200 and set(t.id)==sample
 a=t.z_forward>=0;b=t.z_reverse>=0
 n=int((a!=b).sum());ci=binomtest(n,len(t)).proportion_ci()
 pd.DataFrame([dict(n=len(t),disagree=n,lo=ci.low,hi=ci.high,forward_only=int((a&~b).sum()),reverse_only=int((b&~a).sum()),mean_abs_change=abs(expit(t.z_forward)-expit(t.z_reverse)).mean())]).to_csv(dest/'ab_audit.csv',index=False)
 lines=['# 单图与知识卡联合评估','','五折共 651 例，统一使用正向分数。随机抽取 200 例交换选项，另见 ab_audit.csv。每折在 C 集标定图文分，在 D 集按特异度至少 80%、漏诊少、最低组敏感度高、误报少、对数损失低的顺序选择配比，在 E 集评估。主分析为 joint 开启 FairCal，关闭组独立选权。各折权重见 development_locks.csv。补查采用封存 P1、P2 分数离线回放。','','|方案|FairCal|判对|漏诊|误报|AUROC|最弱组敏感度|自动判对/自动数|转交|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in metrics.itertuples():
  lines.append(f'|{r.arm}|{r.fair}|{r.correct}|{r.fn}|{r.fp}|{r.auc:.4f}|{r.worst:.1%}|{r.auto_correct}/{r.auto_n}|{r.handoff}|')
 lines+=['','B 为视觉分，BQ 为 95% 视觉与 5% 近邻，preset 为 82.5% / 2.5% / 15% 对照。paired.csv 按折、肤色和标签分层配对重采样 5,000 次。开发集工作点和权重在读取评估结果前锁定。60 例探索使用过部分同队列图像，本次属于内部验证。']
 (dest/'README.md').write_text('\n'.join(lines),encoding='utf8')
 print('complete',dest,sha(d/'locked.json'),flush=True)
main()

