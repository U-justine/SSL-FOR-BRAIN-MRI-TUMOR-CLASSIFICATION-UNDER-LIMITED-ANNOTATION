"""Random image changes for training. They run on the GPU, so they are fast."""
import math

import torch
import torch.nn.functional as F

from utils import device

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def prepare(x):
    """Scale to 0-1, copy gray to 3 channels, normalize."""
    return (x.float().to(device).div(255).expand(-1, 3, -1, -1) - MEAN) / STD


def uniform(n, low, high):
    return torch.empty(n, device=device).uniform_(low, high)


def augment(x, strong):
    """Random crop, flip, rotation, intensity change; blur for SimCLR views."""
    x = x.float().to(device) / 255
    n = len(x)
    area = uniform(n, 0.4, 1.0) if strong else uniform(n, 0.8, 1.0)
    scale = area.sqrt()
    angle = uniform(n, -15, 15) * math.pi / 180
    flip = (torch.rand(n, device=device) < 0.5).float() * 2 - 1
    tx, ty = uniform(n, -1, 1) * (1 - scale), uniform(n, -1, 1) * (1 - scale)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      align_corners=False)
    s = 0.4 if strong else 0.2
    contrast = uniform(n, 1 - s, 1 + s).view(-1, 1, 1, 1)
    bright = uniform(n, 1 - s, 1 + s).view(-1, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * bright
    if strong:
        sigma = uniform(n, 0.1, 2.0)
        r = torch.arange(-4, 5, device=device).float()
        k = torch.exp(-r[None] ** 2 / (2 * sigma[:, None] ** 2))
        k = k / k.sum(1, keepdim=True)
        blur = F.conv2d(x.transpose(0, 1), k.view(n, 1, 1, 9), padding=(0, 4), groups=n)
        blur = F.conv2d(blur, k.view(n, 1, 9, 1), padding=(4, 0), groups=n).transpose(0, 1)
        use = (torch.rand(n, device=device) < 0.5).view(-1, 1, 1, 1)
        x = torch.where(use, blur, x)
    return (x.clamp(0, 1).expand(-1, 3, -1, -1) - MEAN) / STD
