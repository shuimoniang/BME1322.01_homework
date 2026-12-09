"""从随机初始化实现三种课程结构；模块创建顺序对齐参考。"""
import torch
from torch import nn
from torch.nn import functional as F


class SmallMLP(nn.Module):
    def __init__(self, hidden=256, num_classes=7):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(2352, hidden), nn.BatchNorm1d(hidden),
                                 nn.ReLU(inplace=True), nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden),
                                 nn.ReLU(inplace=True), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, widths=(48, 96, 192), num_classes=7):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        a, b, c = widths
        self.stem = block(3, a)
        self.stage1 = nn.Sequential(block(a, a), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(block(a, b), block(b, b), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(block(b, c), block(c, c))
        self.head = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, need_weights=False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=False)
        x = x + a
        return x + self.mlp(self.norm2(x)), w


class SmallViT(nn.Module):
    def __init__(self, patch=4, dim=128, depth=4, heads=4, num_classes=7, no_position=False):
        super().__init__()
        self.grid = 28 // patch
        self.patch_embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)
        if no_position:
            with torch.no_grad():
                self.pos_embed.zero_()
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, return_attention=False):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(len(x), -1, -1), t], 1) + self.pos_embed
        attns = []
        for block in self.blocks:
            t, w = block(t, return_attention)
            if return_attention:
                attns.append(w)
        logits = self.head(self.norm(t)[:, 0])
        return (logits, attns) if return_attention else logits


def build_model(name, config=None):
    return {'mlp': SmallMLP, 'cnn': SmallCNN, 'vit': SmallViT}[name](**(config or {}))
