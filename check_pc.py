"""STEP 0: test this PC and estimate the training time. No results are produced."""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from augmentations import augment
from config import CFG, METHODS
from data_loader import load_data
from networks import build_model, nt_xent, projection_head
from utils import AMP, device, get_args, make_scaler, show_device


def check(train, pool, cfg, seeds):
    """Time real training steps on this PC. Reports speed only, no accuracy."""
    print("\nDownloading / loading ImageNet weights ...")
    model = build_model("ImageNet", 0, None)
    head = projection_head("SimCLR v2").to(device)
    if AMP:
        torch.cuda.reset_peak_memory_stats()

    def seconds(step, n):
        step(), step()                          # warm-up
        if AMP:
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(n):
            step()
        if AMP:
            torch.cuda.synchronize()
        return (time.time() - start) / n

    opt = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=1e-5)
    scaler = make_scaler()
    big = train["x"][pool[:cfg["ssl_batch"]]]
    small = train["x"][pool[:cfg["ft_batch"]]]
    y = torch.from_numpy(train["y"][pool[:cfg["ft_batch"]]]).to(device)

    def update(loss):
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    def ssl_step():
        with torch.autocast(device.type, enabled=AMP):
            fc, model.fc = model.fc, nn.Identity()
            z = head(model(torch.cat([augment(big, True), augment(big, True)])))
            model.fc = fc
        update(nt_xent(*z.chunk(2), cfg["temperature"]))

    def ft_step():
        with torch.autocast(device.type, enabled=AMP):
            loss = F.cross_entropy(model(augment(small, False)), y)
        update(loss)

    n = 20 if AMP else 2
    t_ssl, t_ft = seconds(ssl_step, n), seconds(ft_step, n)
    ssl_steps = len(pool) // cfg["ssl_batch"] * sum(cfg["ssl_epochs"].values())
    ft_steps = len(METHODS) * sum(max(cfg["min_steps"], math.ceil(len(pool) * f / cfg["ft_batch"]))
                                  for f in cfg["fractions"])
    hours = [seeds * (ssl_steps * t_ssl + ft_steps * e * t_ft) / 3600
             for e in (cfg["patience"] + 1, cfg["ft_epochs"])]
    if AMP:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU memory needed: about {torch.cuda.max_memory_reserved() / 1e9:.1f} GB of {total:.1f} GB")
    print(f"SimCLR step {t_ssl:.3f} s, fine-tuning step {t_ft:.3f} s")
    print(f"Estimated training time for {seeds} repeat(s): {hours[0]:.1f} to {hours[1]:.1f} hours "
          "(depends on when early stopping happens)")
    print("Everything works. Start the real run with: python main.py")


if __name__ == "__main__":
    args = get_args(__doc__)
    show_device()
    train, _, pool, _, _ = load_data(args.data, CFG)
    check(train, pool, CFG, args.seeds)
