"""固定输入和初始权重，隔离线程数、布局和实现对首步浮点结果的影响。"""
import json
import math
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from data import DEFAULT_DATA, ROOT, load_arrays
from models import build_model
from utils import save_json, set_seed
sys.path.insert(0, str(DEFAULT_DATA.parent))
import baselines

MODELS = dict(mlp=baselines.SmallMLP,cnn=baselines.SmallCNN,vit=baselines.SmallViT)


def snapshot(name, x, y, threads, local=False, channels_last=False):
    torch.set_num_threads(threads)
    set_seed(0)
    net = build_model(name) if local else MODELS[name]()
    if channels_last:
        net.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    layers = {}
    handles = []
    def capture(k):
        def hook(module, args, output):
            z = output[0] if isinstance(output,tuple) else output
            layers[k] = z.detach().clone()
        return hook
    for k, layer in net.named_modules():
        if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear,torch.nn.BatchNorm2d,
                             torch.nn.BatchNorm1d,torch.nn.LayerNorm,torch.nn.MultiheadAttention)):
            handles.append(layer.register_forward_hook(capture(k)))
    opt = torch.optim.AdamW(net.parameters(),lr=.001/(3*54),weight_decay=.05)
    pred = net(x)
    loss = F.cross_entropy(pred,y,label_smoothing=.1)
    loss.backward()
    for handle in handles:
        handle.remove()
    opt.step()
    return dict(layers=layers,logits=pred.detach(),loss=loss.item(),
                grad=[p.grad for p in net.parameters()],weights=[p.detach() for p in net.parameters()])


def compare(a,b):
    def diff(x,y):
        return (x-y).abs().max().item()
    return dict(first_changed_output=next((k for k,v in a['layers'].items()
                                           if not torch.equal(v,b['layers'][k])),None),
                max_logit=diff(a['logits'],b['logits']),delta_loss=abs(a['loss']-b['loss']),
                **{k:max(diff(i,j) for i,j in zip(a[k],b[k],strict=True)) for k in ('grad','weights')})


def main(out):
    default = torch.get_num_threads()
    arrays=load_arrays()
    ds=baselines.Derma(arrays['train_x'],arrays['train_y'],True)
    results={}
    for name in MODELS:
        set_seed(0)
        MODELS[name]()
        data=torch.utils.data.DataLoader(ds,128,shuffle=True,num_workers=4,drop_last=True)
        iterator=iter(data)
        x,y=next(iterator)
        del iterator
        a=snapshot(name,x,y,4)
        row={'own_4':compare(a,snapshot(name,x,y,4,local=True))}
        for n in sorted({8,default}):
            row['reference_'+str(n)] = compare(a,snapshot(name,x,y,n))
        if name=='cnn':
            row['reference_4_channels_last']=compare(a,snapshot(name,x,y,4,channels_last=True))
        results[name]=row
        del a
    rates=[]
    for i in range(162,2161):
        a=.0005*(1+math.cos(math.pi*(i-162)/1998))
        b=.0005*(1+math.cos(math.pi*((i-162)/1998)))
        rates.append((abs(a-b),torch.tensor(a,dtype=torch.float32).item()!=torch.tensor(b,dtype=torch.float32).item()))
    save_json(out/'figures/sensitivity.json',dict(default_threads=default,models=results,
              schedule_max_delta=max(x for x,_ in rates),schedule_changed_fp32=sum(y for _,y in rates)))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
