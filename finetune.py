"""STEP 2: train the classifiers at every label percentage and test them."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from augmentations import augment, prepare
from config import CFG, METHODS
from data_loader import label_subset, load_data
from networks import build_model
from utils import AMP, device, encoder_path, file_name, get_args, log, make_scaler, pct, set_seed, start_run


@torch.no_grad()
def predict(model, x):
    """Model outputs for all images, without augmentation."""
    model.eval()
    out = []
    for i in range(0, len(x), 128):
        with torch.autocast(device.type, enabled=AMP):
            out.append(model(prepare(x[i:i + 128])).float().cpu())
    return torch.cat(out)


def fine_tune(model, train, subset, val, cfg):
    """Train with early stopping. The test set is never used here."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg["ft_lr"], weight_decay=cfg["ft_wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg["plateau_factor"], patience=cfg["plateau_patience"])
    scaler = make_scaler()
    batch = cfg["ft_batch"]
    y = torch.from_numpy(train["y"])
    val_x, val_y = train["x"][val], y[val]
    best_acc, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(1, cfg["ft_epochs"] + 1):
        model.train()
        repeats = max(1, math.ceil(cfg["min_steps"] * batch / len(subset)))
        order = np.concatenate([np.random.permutation(subset) for _ in range(repeats)])
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            if len(b) < 2:                      # BatchNorm needs 2 images
                continue
            with torch.autocast(device.type, enabled=AMP):
                loss = F.cross_entropy(model(augment(train["x"][b], False)), y[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        logits = predict(model, val_x)
        acc = (logits.argmax(1) == val_y).float().mean().item()
        sched.step(F.cross_entropy(logits, val_y).item())
        if acc > best_acc:
            best_acc, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)           # chosen on validation, never on test
    return best_acc, epoch


def require_encoders(args):
    for seed in range(args.seeds):
        for method in [m for m in METHODS[2:] if m in args.methods]:
            if not encoder_path(args.out, method, seed).exists():
                raise SystemExit(f"{method} (seed {seed}) is not pretrained yet. Run pretrain.py first.")


def run(args, data):
    """Train and test every method, label percentage and seed."""
    train, test, pool, val, _ = data
    require_encoders(args)
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        for fraction in CFG["fractions"]:
            subset = label_subset(pool, train["y"], fraction, seed)
            for method in args.methods:
                file = folder / f"{file_name(method)}_{fraction}_{seed}.npz"
                if file.exists():
                    continue
                set_seed(seed)
                model = build_model(method, seed, args.out)
                val_acc, epochs = fine_tune(model, train, subset, val, CFG)
                prob = predict(model, test["x"]).double().softmax(1).numpy()
                log(f"seed {seed} | {pct(fraction):>4} ({len(subset)} labels) | {method:<17} | "
                    f"{epochs} epochs | val {100 * val_acc:.1f}% | "
                    f"test {100 * (prob.argmax(1) == test['y']).mean():.1f}%")
                part = file.with_suffix(".part")
                with open(part, "wb") as f:
                    np.savez(f, y=test["y"], prob=prob, method=method, fraction=fraction,
                             seed=seed, n_labels=len(subset), epochs=epochs)
                part.replace(file)


if __name__ == "__main__":
    args = get_args(__doc__)
    start_run(args, "fine-tuning")
    run(args, load_data(args.data, CFG))
