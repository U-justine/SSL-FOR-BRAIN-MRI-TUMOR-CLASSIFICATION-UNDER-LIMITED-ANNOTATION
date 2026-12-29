"""Quick checks of the code. Run: python test_code.py   (add --data for another folder)"""
import torch
import torch.nn.functional as F

from augmentations import augment
from config import CFG
from data_loader import label_subset, load_data
from networks import nt_xent
from utils import get_args


def test_loss():
    """NT-Xent must equal the formula written out term by term."""
    a, b = torch.randn(8, 16), torch.randn(8, 16)
    z = F.normalize(torch.cat([a, b]), dim=1)
    s = (z @ z.T / 0.5).exp()
    expected = sum(-torch.log(s[i, (i + 8) % 16] / (s[i].sum() - s[i, i])) for i in range(16)) / 16
    assert torch.isclose(nt_xent(a, b, 0.5), expected, atol=1e-4)


def test_augmentation():
    x = torch.randint(0, 256, (4, 1, 64, 64), dtype=torch.uint8)
    for strong in (True, False):
        out = augment(x, strong)
        assert out.shape == (4, 3, 64, 64) and torch.isfinite(out).all()


def test_no_leakage(root):
    """No image may appear in more than one of train, validation and test."""
    train, test, pool, val, _ = load_data(root, dict(CFG, image_size=32))
    a, b, c = set(train["hashes"][pool]), set(train["hashes"][val]), set(test["hashes"])
    assert not (a & b or a & c or b & c)
    for fraction in CFG["fractions"]:
        subset = label_subset(pool, train["y"], fraction, seed=0)
        assert set(subset) <= set(pool) and len(set(train["y"][subset])) == 4


if __name__ == "__main__":
    args = get_args(__doc__)
    test_loss()
    test_augmentation()
    test_no_leakage(args.data)
    print("All checks passed.")
