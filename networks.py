"""ResNet-18 classifier, SimCLR projection heads and NT-Xent loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from config import CLASSES
from utils import device, encoder_path


def projection_head(method):
    """MLP used only during pretraining: 2 layers for v1, otherwise 3."""
    if method == "SimCLR v1":                                    # 2 layers
        return nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
    return nn.Sequential(nn.Linear(512, 512), nn.ReLU(),         # 3 layers
                         nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))


def nt_xent(z1, z2, temperature):
    """Contrastive loss: the two views of one image are the positive pair."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = len(z1)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(sim, target)


def build_model(method, seed, out):
    """ResNet-18 with the starting weights of the method and a new 4-class layer."""
    model = models.resnet18(weights="IMAGENET1K_V1" if method == "ImageNet" else None)
    model.fc = nn.Identity()
    if "SimCLR" in method:
        file = encoder_path(out, method, seed)
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(512, len(CLASSES))
    return model.to(device)
