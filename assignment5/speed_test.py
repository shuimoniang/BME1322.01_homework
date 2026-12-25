"""在同样的合成输入上测量 CPU 调度开销，不参与模型选择。"""
import statistics
import time
import psutil
import torch
from models import build_model
from train import performance_cpus


def measure():
    torch.manual_seed(0)
    net=build_model('cnn')
    x=torch.randn(128,3,28,28)
    opt=torch.optim.AdamW(net.parameters())
    times=[]
    for i in range(14):
        t=time.perf_counter()
        opt.zero_grad()
        pred=net(x)
        pred.sum().backward()
        opt.step()
        times.append(time.perf_counter()-t)
    return 54*statistics.mean(times[2:]),float(pred[0,0].detach())


if __name__=='__main__':
    torch.set_num_threads(4)
    proc=psutil.Process()
    selected=performance_cpus()
    print('默认调度',measure())
    if len(selected)>=4:
        old=proc.cpu_affinity()
        try:
            for mask in [selected[1:5],selected]:
                if len(mask)>=4:
                    proc.cpu_affinity(mask)
                    print(mask,measure())
        finally:
            proc.cpu_affinity(old)
