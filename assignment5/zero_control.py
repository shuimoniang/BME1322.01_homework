"""固定类别，独立计算线性头 CAM，并对零图改变卷积边界条件。"""
from pathlib import Path
import sys
import torch
from data import ROOT
from infer import load_checkpoint
from explain import grad_cam
from utils import save_json


def check(root):
    torch.set_num_threads(4)
    model, _ = load_checkpoint(root/'runs/cnn_s0/best.pt', torch.device('cpu'))
    x = torch.zeros(1,3,28,28)
    with torch.no_grad():
        target = int(model(x).argmax())
    out = {'target':target}
    for mode in ('zeros','replicate'):
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.padding_mode=mode
        grid, _, checks=grad_cam(model,x,target)
        with torch.no_grad():
            features=model.stage3(model.stage2(model.stage1(model.stem(x))))
            direct=(features[0]*model.head.weight[target,:,None,None]).sum(0).relu()/49
        out[mode]=dict(std=float(grid.std()),span=float(grid.max()-grid.min()),
                       analytic_error=float((grid-direct).abs().max()),**checks)
    save_json(root/'figures/zero_control.json',out)
    print(out)


if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
