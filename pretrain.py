"""STEP 1: SimCLR self-supervised pretraining (no labels used)."""
import json

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from augmentations import augment
from config import CFG, METHODS
from data_loader import load_data
from networks import nt_xent, projection_head
from utils import AMP, device, encoder_path, get_args, log, make_scaler, set_seed, start_run


def pretrain_encoder(method, train, pool, cfg, seed, out):
    """Train a ResNet-18 encoder with SimCLR and save its weights and loss."""
    path = encoder_path(out, method, seed)
    if path.exists():
        return
    set_seed(seed)
    from_imagenet = method == "ImageNet + SimCLR"
    encoder = models.resnet18(weights="IMAGENET1K_V1" if from_imagenet else None)
    encoder.fc = nn.Identity()
    encoder, head = encoder.to(device), projection_head(method).to(device)
    epochs, batch = cfg["ssl_epochs"][method], cfg["ssl_batch"]
    opt = torch.optim.Adam([*encoder.parameters(), *head.parameters()],
                           lr=cfg["ssl_lr_from_imagenet" if from_imagenet else "ssl_lr"], weight_decay=cfg["ssl_wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = make_scaler()
    losses = []
    for epoch in range(epochs):
        order = np.random.permutation(pool)
        total, steps = 0.0, len(order) // batch
        for i in range(steps):
            x = train["x"][order[i * batch:(i + 1) * batch]]
            with torch.autocast(device.type, enabled=AMP):
                z = head(encoder(torch.cat([augment(x, True), augment(x, True)])))
            loss = nt_xent(*z.chunk(2), cfg["temperature"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        losses.append(total / steps)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            log(f"  {method} seed {seed} epoch {epoch + 1}/{epochs} loss {losses[-1]:.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(losses))
    torch.save(encoder.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)      # a half-written file is never used


def run(args, data):
    """Pretrain every SimCLR encoder for every seed."""
    train, _, pool, _, _ = data
    for seed in range(args.seeds):
        for method in [m for m in METHODS[2:] if m in args.methods]:
            pretrain_encoder(method, train, pool, CFG, seed, args.out)


if __name__ == "__main__":
    args = get_args(__doc__)
    start_run(args, "pretraining")
    run(args, load_data(args.data, CFG))
