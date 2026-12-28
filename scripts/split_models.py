"""Models for the paired Split Fourier screen."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from torchcst import CSTConv2d, CSTLinear, chart_presets, kernels

ROLES = {"q", "k", "v", "o", "up", "down"}
LM = {k: {k} for k in sorted(ROLES)}
LM.update(
    dense=set(),
    qk={"q", "k"},
    vo={"v", "o"},
    attention={"q", "k", "v", "o"},
    ffn={"up", "down"},
    all=ROLES,
)
CNN = {"dense": set(), "late": {3}, "middle": {2}, "early": {1}, "body": {1, 2, 3}}


class Block(nn.Module):
    def __init__(self, d, heads, expand):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        for role in ["q", "k", "v", "o"]:
            setattr(self, role, nn.Linear(d, d, bias=False))
        self.up = nn.Linear(d, d * expand, bias=False)
        self.down = nn.Linear(d * expand, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = [
            op(h).reshape(b, t, self.heads, d // self.heads).transpose(1, 2)
            for op in (self.q, self.k, self.v)
        ]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).contiguous().view(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class Decoder(nn.Module):
    def __init__(self, d, layers, heads, expand):
        super().__init__()
        self.token = nn.Embedding(256, d)
        self.pos = nn.Parameter(0.02 * torch.randn(64, d))
        self.blocks = nn.Sequential(*(Block(d, heads, expand) for _ in range(layers)))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256, bias=False))

    def forward(self, x):
        return self.out(self.blocks(self.token(x) + self.pos[: x.shape[1]]))


class Residual(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.a = nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.b = nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(co)
        self.norm2 = nn.BatchNorm2d(co)
        self.skip = (
            nn.Identity()
            if ci == co
            else nn.Sequential(
                nn.Conv2d(ci, co, 1, stride, bias=False), nn.BatchNorm2d(co)
            )
        )

    def forward(self, x):
        return F.relu(self.skip(x) + self.norm2(self.b(F.relu(self.norm1(self.a(x))))))


def resnet(d, blocks):
    model = nn.Sequential()
    model.add_module(
        "stem",
        nn.Sequential(
            nn.Conv2d(3, d, 3, 1, 1, bias=False), nn.BatchNorm2d(d), nn.ReLU()
        ),
    )
    ci = d
    for j in range(3):
        co = d * 2**j
        stage = nn.Sequential()
        for _ in range(blocks):
            stage.append(Residual(ci, co, 2 if ci != co else 1))
            ci = co
        model.add_module(f"stage{j + 1}", stage)
    model.add_module(
        "head", nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ci, 10))
    )
    return model


def selector(is_conv):
    from torchcst import FixedSelector
    from torchcst._backends.catalog import get_registry

    if is_conv:
        from torchcst._backends.cuda.algorithms.conv2d.split_fourier import (
            SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        )

        return FixedSelector(
            SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32, registry=get_registry()
        )
    from torchcst._backends.cuda.algorithms.linear.split_fourier import (
        SPLIT_FOURIER_CUDA_AUTO_FP32,
    )

    return FixedSelector(SPLIT_FOURIER_CUDA_AUTO_FP32, registry=get_registry())


def build(cfg, device):
    d = cfg["width"]
    cnn = cfg["task"] == "cifar"
    roles = (CNN if cnn else LM)[cfg["arm"]]
    torch.manual_seed(cfg["seed"])
    model = (
        resnet(d, cfg["layers"])
        if cnn
        else Decoder(d, cfg["layers"], cfg["heads"], cfg["expand"])
    )
    grid = chart_presets.regular_grid
    sites = {}
    for name, old in list(model.named_modules()):
        if cnn:
            if not (
                name.startswith("stage")
                and name.endswith((".a", ".b"))
                and int(name[5]) in roles
            ):
                continue
            co, ci = old.out_channels, old.in_channels
            n = 3 * cfg["mult"] * min(co, ci)
        else:
            if name.split(".")[-1] not in roles:
                continue
            co, ci = old.out_features, old.in_features
            n = cfg["mult"] * d
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        torch.manual_seed(cfg["seed"] + seed)
        args = {
            "atoms": n,
            "kernel": kernels.split_fourier(),
            "selector": selector(cnn) if device == "cuda" else None,
        }
        if cnn:
            layer = CSTConv2d(
                grid(co),
                grid(ci * 9),
                in_channels=ci,
                out_channels=co,
                kernel_size=3,
                stride=old.stride,
                padding=1,
                atom_layout="patch",
                **args,
            )
        else:
            layer = CSTLinear(grid(co), grid(ci), **args)
        parent, field = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), field, layer)
        sites[name] = n
    if roles and not sites:
        raise ValueError("no replacement")
    return model.to(device), sites
