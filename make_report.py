"""STEP 4: calculate every table and figure of Chapter 4 from the saved predictions."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from config import CFG, COLORS, METHODS, NAMES
from data_loader import load_data
from utils import file_name, get_args, pct


def markdown(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in df.values])


def mean_sd(values):
    values = np.asarray(values, float)
    return f"{values.mean():.1f} ± {values.std(ddof=1):.1f}" if len(values) > 1 else f"{values[0]:.1f}"


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def draw_matrix(ax, cm, title):
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=range(4), yticks=range(4), xlabel="Predicted", ylabel="True", title=title)
    ax.set_xticklabels(NAMES, rotation=30, ha="right")
    ax.set_yticklabels(NAMES)


def make_report(out, test, info, cfg):
    """Read results/predictions and write all tables and figures."""
    runs, rows = {}, []
    for file in sorted((out / "predictions").glob("*.npz")):
        d = np.load(file)
        key = (str(d["method"]), float(d["fraction"]), int(d["seed"]))
        y, p = d["y"], d["prob"]
        pred = p.argmax(1)
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        runs[key] = (y, pred, p)
        rows.append(dict(method=key[0], fraction=key[1], seed=key[2], labels=int(d["n_labels"]),
                         accuracy=100 * accuracy_score(y, pred), precision=pr, recall=rc, f1=f1,
                         auc=roc_auc_score(y, p, multi_class="ovr"),
                         errors=int((y != pred).sum()), epochs=int(d["epochs"])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_runs.csv", index=False)
    fractions = sorted(df.fraction.unique(), reverse=True)
    methods = [m for m in METHODS if m in set(df.method)]
    seeds = sorted(df.seed.unique())
    acc = {(m, f): df[(df.method == m) & (df.fraction == f)].sort_values("seed").accuracy.values
           for m in methods for f in fractions}
    n_labels = df.groupby("fraction").labels.first()
    text = ["# Chapter 4 results", "",
            f"Mean ± standard deviation over {len(seeds)} seed(s). Every number is computed "
            f"from saved predictions on the {info['test_images']} test images.", "",
            "Data used: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in info.items()), ""]

    def add(title, table):
        text.extend([f"## {title}", "", markdown(table), ""])

    add("Table 4.1 Test accuracy (%)", pd.DataFrame(
        [[pct(f), n_labels[f]] + [mean_sd(acc[m, f]) for m in methods] for f in fractions],
        columns=["Label %", "Labeled images"] + methods))

    add("All methods and metrics", pd.DataFrame(
        [[pct(f), m, f"{g.accuracy.mean():.1f}"] + [f"{g[c].mean():.3f}" for c in ["precision", "recall", "f1", "auc"]]
         for f in fractions for m in methods
         for g in [df[(df.method == m) & (df.fraction == f)]]],
        columns=["Label %", "Method", "Accuracy (%)", "Precision", "Recall", "F1", "AUC"]))

    # One confusion matrix and Table 4.2 from the same run, so they always agree.
    top, s0 = fractions[0], seeds[0]
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 4.2), squeeze=False)
    for ax, m in zip(axes[0], methods):
        y, pred, _ = runs[m, top, s0]
        draw_matrix(ax, confusion_matrix(y, pred, labels=range(4)), f"{m} ({100 * (y == pred).mean():.1f}%)")
    save(fig, out, "confusion_matrices_all_methods")
    if "SimCLR v2" in methods:
        y, pred, _ = runs["SimCLR v2", top, s0]
        cm = confusion_matrix(y, pred, labels=range(4))
        fig, ax = plt.subplots(figsize=(5.5, 5))
        draw_matrix(ax, cm, f"SimCLR v2, {pct(top)} labels, accuracy {100 * np.trace(cm) / cm.sum():.1f}%")
        save(fig, out, "figure_4_4_confusion_matrix")
        pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=range(4), average=None, zero_division=0)
        add(f"Table 4.2 Per-class results, SimCLR v2, {pct(top)} labels (seed {s0}, same run as Figure 4.4)",
            pd.DataFrame([[NAMES[i], f"{pr[i]:.3f}", f"{rc[i]:.3f}", f"{f1[i]:.3f}", sup[i]] for i in range(4)]
                         + [["Macro average", f"{pr.mean():.3f}", f"{rc.mean():.3f}", f"{f1.mean():.3f}", sup.sum()]],
                         columns=["Class", "Precision", "Recall", "F1", "Test images"]))
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (name, v) in enumerate(zip(["Precision", "Recall", "F1"], [pr, rc, f1])):
            ax.bar(np.arange(4) + (i - 1) * 0.26, v, 0.26, label=name)
        ax.set(xticks=range(4), xticklabels=NAMES, ylim=(0, 1), ylabel="Score",
               title="SimCLR v2 per-class performance")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        save(fig, out, "figure_4_5_per_class")

        others = [m for m in methods if m != "SimCLR v2"]
        diff = {(m, f): (acc["SimCLR v2", f].mean() - acc[m, f].mean()) for m in others for f in fractions}
        add("Table 4.3 SimCLR v2 minus other methods (percentage points, negative = SimCLR v2 is worse)",
            pd.DataFrame([[pct(f)] + [f"{diff[m, f]:+.1f}" for m in others] for f in fractions],
                         columns=["Label %"] + [f"vs {m}" for m in others]))
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for i, m in enumerate(others):
            ax.bar(np.arange(len(fractions)) + (i - (len(others) - 1) / 2) * 0.2, [diff[m, f] for f in fractions],
                   0.2, label=f"vs {m}", color=COLORS[m])
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xticks=range(len(fractions)), xticklabels=map(pct, fractions), xlabel="Labeled data",
               ylabel="Difference (points)", title="SimCLR v2 compared with other methods")
        ax.legend()
        save(fig, out, "figure_4_6_improvement")

        # Error analysis: counted, not estimated.
        table = []
        for f in fractions:
            y, pred, _ = runs["SimCLR v2", f, s0]
            c = confusion_matrix(y, pred, labels=range(4))
            np.fill_diagonal(c, 0)
            pairs = [f"{NAMES[a]} → {NAMES[b]} ({c[a, b]})" for a, b in
                     sorted(np.ndindex(4, 4), key=lambda t: -c[t])[:3] if c[a, b]]
            table.append([pct(f), f"{c.sum()}/{len(y)} ({100 * c.sum() / len(y):.1f}%)", ", ".join(pairs)])
        add(f"Section 4.3 Errors of SimCLR v2 (seed {s0}), true class → predicted class",
            pd.DataFrame(table, columns=["Label %", "Errors", "Most common mistakes"]))
        y, pred, prob = runs["SimCLR v2", top, s0]
        wrong = np.where(y != pred)[0]
        pd.DataFrame(dict(file=test["files"][wrong], true=[NAMES[i] for i in y[wrong]],
                          predicted=[NAMES[i] for i in pred[wrong]],
                          confidence=prob[wrong].max(1).round(3))).to_csv(
            out / "misclassified_images.csv", index=False)
        show = wrong[np.argsort(-prob[wrong].max(1))][:12]
        fig, axes = plt.subplots(3, 4, figsize=(10, 8.5))
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, show):
            ax.imshow(test["x"][i, 0], cmap="gray")
            ax.set_title(f"{NAMES[y[i]]} → {NAMES[pred[i]]}", fontsize=9)
        save(fig, out, "misclassified_examples")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ax.bar(np.arange(len(fractions)) + (i - (len(methods) - 1) / 2) * w,
               [acc[m, f].mean() for f in fractions], w, label=m, color=COLORS[m], capsize=2,
               yerr=[acc[m, f].std(ddof=1) for f in fractions] if len(seeds) > 1 else None)
    ax.set(xticks=range(len(fractions)), xticklabels=map(pct, fractions), ylim=(0, 100),
           xlabel="Labeled data", ylabel="Test accuracy (%)", title="Accuracy at each label percentage")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4)
    save(fig, out, "figure_4_2_accuracy")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in methods:
        ax.plot([f * 100 for f in fractions], [acc[m, f].mean() for f in fractions], "o-", label=m, color=COLORS[m])
    ax.set_xscale("log")
    ticks = [f * 100 for f in fractions if f not in (0.9, 0.8)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="Labeled data (log scale)", ylabel="Test accuracy (%)", title="Effect of fewer labels")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out, "figure_4_3_degradation")

    curves = {m: out / "encoders" / f"{file_name(m)}_seed{s0}.json" for m in METHODS[2:]}
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, file in curves.items():
        if file.exists():
            loss = json.loads(file.read_text())
            ax.plot(range(1, len(loss) + 1), loss, label=m, color=COLORS[m])
    ax.set(xlabel="Epoch", ylabel="NT-Xent loss", title="SimCLR pretraining loss")
    ax.legend()
    save(fig, out, "figure_4_1_loss")

    linear = sorted((out / "linear").glob("*.csv"))
    if linear:
        lin = pd.concat(map(pd.read_csv, linear))
        shown = [m for m in METHODS if m in set(lin.method)]
        add("Linear evaluation, frozen encoder (test accuracy %)", pd.DataFrame(
            [[pct(f)] + [mean_sd(lin[(lin.method == m) & (lin.fraction == f)].accuracy) for m in shown]
             for f in fractions], columns=["Label %"] + shown))

    text += ["## Best method at each label percentage", ""]
    for f in fractions:
        best = max(methods, key=lambda m: acc[m, f].mean())
        text.append(f"- {pct(f)}: {best} ({mean_sd(acc[best, f])}%)")
    text += ["", "## Settings", "", "```", json.dumps(cfg, indent=1), "```"]
    (out / "chapter_4_tables.md").write_text("\n".join(text), encoding="utf-8")
    print(f"\nTables: {out / 'chapter_4_tables.md'}\nFigures: {out}")


def run(args, data):
    if not any((args.out / "predictions").glob("*.npz")):
        raise SystemExit("No predictions found. Run finetune.py first.")
    _, test, _, _, info = data
    make_report(args.out, test, info, json.loads(json.dumps(CFG)))


if __name__ == "__main__":
    args = get_args(__doc__)
    run(args, load_data(args.data, CFG))
