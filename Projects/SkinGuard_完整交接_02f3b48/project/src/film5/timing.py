"""Report reading/voice rate constraints on the measured real-time take."""
import sys, re, json
from demo_finish import inputs,make_audio,STUDIO,cues,HEAD,RATE
_,marks,length,total=inputs(sys.argv[1] if len(sys.argv)>1 else 'take01')
seq=list(cues())
for r in seq:r["time"]=HEAD+marks[r["anchor"]]-marks["queue"]+r["offset"] if r["part"]=="live" else r["anchor"]+(HEAD+length if r["part"]=="outro" else 0)
print('Live',length,'Total',total)
for n,x in enumerate(seq):
    t=x["time"];slot=(seq[n+1]["time"] if n+1<len(seq) else total-.16)-t
    wav=STUDIO/'voice_Melo'/(x["id"]+'.wav')
    voice=len(make_audio(wav))/RATE if wav.exists() else 0
    cps=len(re.sub(r"\s+","",x["caption"]))/(slot-.09)
    speed=voice/(slot-.22)
    print('%s %-4s %6.2f slot %.2f voice %.2f x%.2f cps %.2f'%('!' if speed>1.12 or cps>5.75 else ' ',x['id'],t,slot,voice,speed,cps))
