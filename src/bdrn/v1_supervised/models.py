"""V1 networks: a CNN from scratch and ImageNet-pretrained ResNets, each with a superclass and a
subclass head on a shared trunk. Dropout sits right before the heads so V3 can sample it (MC dropout).
"""

from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int, p_drop2d: float) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if p_drop2d > 0:
        layers.append(nn.Dropout2d(p_drop2d))
    return nn.Sequential(*layers)


class SmallCNN(nn.Module):
    """VGG-style 4-stage CNN for 64x64 inputs (64 -> 4 spatial), global average pooled."""

    def __init__(self, widths=(64, 128, 256, 512), p_drop2d: float = 0.0):
        super().__init__()
        chans = (3,) + tuple(widths)
        self.features = nn.Sequential(*[conv_block(chans[i], chans[i + 1], p_drop2d) for i in range(len(widths))])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = widths[-1]

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


def resnet_trunk(arch: str, pretrained: bool) -> tuple[nn.Module, int]:
    import torchvision

    weights = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}[arch] if pretrained else None
    net = getattr(torchvision.models, arch)(weights=weights)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, dim


class TwoHead(nn.Module):
    def __init__(self, trunk: nn.Module, dim: int, n_super: int, n_sub: int, p_drop: float):
        super().__init__()
        self.trunk = trunk
        self.drop = nn.Dropout(p_drop)
        self.head_super = nn.Linear(dim, n_super)
        self.head_sub = nn.Linear(dim, n_sub)

    def forward(self, x):
        h = self.drop(self.trunk(x))
        return self.head_super(h), self.head_sub(h)

    def head_parameters(self):
        return list(self.head_super.parameters()) + list(self.head_sub.parameters())


def build_model(arch: str, n_super: int, n_sub: int, p_drop: float, pretrained: bool = True,
                p_drop2d: float = 0.0) -> TwoHead:
    if arch == "cnn":
        trunk = SmallCNN(p_drop2d=p_drop2d)
        return TwoHead(trunk, trunk.out_dim, n_super, n_sub, p_drop)
    if arch in ("resnet18", "resnet50"):
        trunk, dim = resnet_trunk(arch, pretrained)
        return TwoHead(trunk, dim, n_super, n_sub, p_drop)
    raise ValueError(f"unknown arch {arch!r}")


def enable_mc_dropout(model: nn.Module) -> int:
    """Eval mode everywhere (BatchNorm uses training statistics) except dropout layers.

    Returns the number of dropout layers switched on, so callers can refuse a model without any.
    """
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)) and m.p > 0:
            m.train()
            n += 1
    return n


@torch.no_grad()
def predict_logits(model: nn.Module, loader, device, n_samples: int = 1, tta_flip: bool = False,
                   mc: bool = False):
    """Return (S, N, n_super), (S, N, n_sub) logits; S = n_samples stochastic passes when ``mc``."""
    if mc:
        if enable_mc_dropout(model) == 0:
            raise ValueError("MC dropout needs a model with dropout > 0")
    else:
        model.eval()
        n_samples = 1
    sup_all, sub_all = [], []
    for batch in loader:
        x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
        s_sup, s_sub = [], []
        for _ in range(n_samples):
            ls, lb = model(x)
            if tta_flip:
                ls2, lb2 = model(torch.flip(x, dims=[3]))
                ls, lb = (ls + ls2) / 2, (lb + lb2) / 2
            s_sup.append(ls.float().cpu())
            s_sub.append(lb.float().cpu())
        sup_all.append(torch.stack(s_sup))
        sub_all.append(torch.stack(s_sub))
    return torch.cat(sup_all, 1).numpy(), torch.cat(sub_all, 1).numpy()
