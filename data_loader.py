"""Load the MRI images, remove repeated images, split train / validation / test."""
import hashlib
import subprocess

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from config import CLASSES, DATA_URL
from utils import log


def load_split(folder, size):
    """Read all images as grayscale; the hash identifies exact copies."""
    images, labels, files, hashes = [], [], [], []
    for label, name in enumerate(CLASSES):
        for path in sorted((folder / name).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            gray = Image.open(path).convert("L")
            hashes.append(hashlib.md5(str(gray.size).encode() + gray.tobytes()).hexdigest())
            images.append(np.asarray(gray.resize((size, size), Image.BILINEAR)))
            labels.append(label)
            files.append(f"{name}/{path.name}")
    return dict(x=torch.from_numpy(np.stack(images))[:, None],
                y=np.array(labels), files=np.array(files), hashes=np.array(hashes))


def load_data(root, cfg):
    """Return train set, test set, training indices, validation indices, counts."""
    if not (root / "Training").exists():
        print(f"Dataset not found in '{root}', downloading it ...")
        subprocess.run(["git", "clone", "--depth", "1", DATA_URL, str(root)], check=True)
    train = load_split(root / "Training", cfg["image_size"])
    test = load_split(root / "Testing", cfg["image_size"])

    # An image that is also in the test set must not be used for training.
    keep = ~np.isin(train["hashes"], test["hashes"])
    # Copies inside the training set must not land in both train and validation.
    first = np.zeros(len(keep), bool)
    first[np.unique(train["hashes"], return_index=True)[1]] = True
    info = dict(train_images=len(keep), test_images=len(test["y"]),
                train_images_also_in_test=int((~keep).sum()),
                repeated_train_images=int((keep & ~first).sum()))
    idx = np.where(keep & first)[0]
    pool, val = train_test_split(idx, test_size=cfg["val_split"],
                                 stratify=train["y"][idx], random_state=42)
    info.update(used_for_training=len(pool), used_for_validation=len(val))
    log(f"Data: {info}")
    return train, test, pool, val, info


def label_subset(pool, y, fraction, seed):
    """Random subset of the labels that keeps the class proportions."""
    if fraction >= 1:
        return pool
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(len(CLASSES)):
        members = pool[y[pool] == c]
        parts.append(rng.choice(members, max(1, round(len(members) * fraction)), replace=False))
    return np.concatenate(parts)
