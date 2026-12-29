"""STEP 3: linear evaluation of the frozen encoders (section 2.3 E)."""
import pandas as pd
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CFG, METHODS
from data_loader import label_subset, load_data
from finetune import predict, require_encoders
from networks import build_model
from utils import file_name, get_args, set_seed, start_run


def linear_evaluation(method, train, test, pool, cfg, seed, out):
    """Logistic regression on the frozen encoder features (section 2.3 E)."""
    path = out / "linear" / f"{file_name(method)}_seed{seed}.csv"
    if path.exists():
        return
    set_seed(seed)
    model = build_model(method, seed, out)
    model.fc = nn.Identity()
    f_train = predict(model, train["x"][pool]).numpy()
    f_test = predict(model, test["x"]).numpy()
    position = {p: i for i, p in enumerate(pool)}
    rows = []
    for fraction in cfg["fractions"]:
        subset = label_subset(pool, train["y"], fraction, seed)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        clf.fit(f_train[[position[s] for s in subset]], train["y"][subset])
        rows.append(dict(seed=seed, fraction=fraction, method=method,
                         accuracy=100 * clf.score(f_test, test["y"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def run(args, data):
    train, test, pool, _, _ = data
    require_encoders(args)
    for seed in range(args.seeds):
        for method in [m for m in METHODS[1:] if m in args.methods]:
            linear_evaluation(method, train, test, pool, CFG, seed, args.out)


if __name__ == "__main__":
    args = get_args(__doc__)
    start_run(args, "linear evaluation")
    run(args, load_data(args.data, CFG))
