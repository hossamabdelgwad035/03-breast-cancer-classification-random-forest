"""Validate saved evaluation summaries and plot them without fitting any models."""

import ast
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE, TEAL = "#2864A0", "#008577"


def close_enough(actual, expected):
    if not np.isclose(actual, expected, rtol=0, atol=2e-11):
        raise ValueError(f"Saved metric mismatch: {actual} vs {expected}")


def main():
    # PowerShell Tee-Object may write UTF-16 on Windows PowerShell.
    raw = (ROOT / "evaluation_results.txt").read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig").replace("\r\n", "\n")
    app = re.findall(r"Trees=(\d+): accuracy=([\d.]+); displayed=([\d.]+); matrix=(\[\[.*?\]\]); Phase5_match=(True|False)", text)
    if len(app) != 5:
        raise ValueError("Expected five original-application experiments")
    for trees, accuracy, displayed, matrix, match in app:
        cm = np.array(ast.literal_eval(matrix))
        close_enough(float(accuracy), cm.trace() / cm.sum())
        if match != "True" or round(float(accuracy), 3) != float(displayed):
            raise ValueError(f"Original application mismatch at {trees} trees")

    cv = []
    for block in re.split(r"\nTrees=", text.split("SECTION B", 1)[1])[1:]:
        trees = int(re.match(r"\d+", block).group())
        row = {"trees": trees}
        fold = np.array([float(x) for x in re.search(r"Fold accuracies: (.*)", block).group(1).split(", ")])
        for metric in ("accuracy", "precision", "recall", "f1", "auc"):
            mean, sd = re.search(rf"CV {metric}: mean=([\d.]+); std=([\d.]+)", block).groups()
            row[metric], row[metric + "_sd"] = float(mean), float(sd)
        close_enough(row["accuracy"], fold.mean())
        close_enough(row["accuracy_sd"], fold.std())
        row["time"] = float(re.search(r"Mean CV fit time seconds: ([\d.]+)", block).group(1))
        cv.append(row)
    if [r["trees"] for r in cv] != [10, 50, 100, 200, 300]:
        raise ValueError("Unexpected CV candidates")
    selected = max(cv, key=lambda r: (r["f1"], -r["trees"]))["trees"]
    if selected != int(re.search(r"SELECTED trees=(\d+)", text).group(1)):
        raise ValueError("Selection does not follow recorded CV criterion")

    held = text.split("HELD-OUT TEST - SELECTED MODEL ONLY", 1)[1]
    metrics = {key: float(value) for key, value in re.findall(r"^(\w+)=([\d.]+)$", held, re.M)}
    cm = np.array(ast.literal_eval(re.search(r"Confusion matrix .*?: (\[\[.*?\]\])", held).group(1)))
    tp, fn, fp, tn = cm.ravel()
    computed = {"accuracy": (tp + tn) / cm.sum(), "malignant_precision": tp / (tp + fp),
                "malignant_recall": tp / (tp + fn), "specificity": tn / (tn + fp),
                "malignant_f1": 2 * tp / (2 * tp + fp + fn),
                "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2}
    for key, value in computed.items():
        close_enough(metrics[key], value)
    # ROC-AUC cannot be reconstructed from a confusion matrix; use the saved result.
    importance = re.findall(r"^(.+): ([\d.]+)$", held.split("Top 10 impurity-based feature importances (not causal explanations):", 1)[1], re.M)
    if len(importance) != 10:
        raise ValueError("Expected ten feature importances")
    print("PASS: application accuracies/matrices; CV accuracy means/SDs; selection; held-out confusion-matrix metrics.")
    print("ROC-AUC and CV F1 summaries read from saved output; raw probabilities and fold F1 values were not saved.")

    out = ROOT / "evaluation_plots"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11,
                         "axes.titlesize": 15, "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})

    def save(fig, filename):
        fig.savefig(out / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {filename} (300 DPI)")

    x = np.arange(5)
    labels = [str(r["trees"]) for r in cv]
    for key, filename, title in (
        ("accuracy", "cv-accuracy-comparison.png", "Training cross-validation accuracy"),
        ("f1", "cv-malignant-f1-comparison.png", "Training cross-validation malignant F1"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        values = np.array([r[key] for r in cv]) * 100
        sd = np.array([r[key + "_sd"] for r in cv]) * 100
        ax.errorbar(x, values, yerr=sd, fmt="o-", color=BLUE, capsize=6, label="Mean +/- 1 fold SD (not a confidence interval)")
        for i, value in enumerate(values):
            ax.annotate(f"{value:.2f}%", (i, value), xytext=(8, 6), textcoords="offset points")
        ax.set(xticks=x, xticklabels=labels, xlabel="Number of trees", ylabel="Score (%)", ylim=(88, 100), title=title)
        ax.grid(axis="y", alpha=.18)
        ax.legend(loc="lower right", fontsize=9)
        save(fig, filename)

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    values = [float(r[1]) * 100 for r in app]
    bars = ax.bar(x, values, color=BLUE, width=.6)
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=5)
    ax.set(xticks=x, xticklabels=labels, xlabel="Number of trees", ylabel="Test accuracy (%)", ylim=(0, 105), title="Original application: fixed exploratory test split")
    ax.grid(axis="y", alpha=.18)
    save(fig, "original-app-accuracy.png")

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    bars = ax.bar(x, [r["time"] for r in cv], color=[TEAL if r["trees"] == selected else BLUE for r in cv])
    ax.bar_label(bars, fmt="%.3f s", padding=5)
    ax.set(xticks=x, xticklabels=labels, xlabel="Number of trees", ylabel="Mean CV fit time (seconds)", title="Measured training cost per CV fold", ylim=(0, .9))
    ax.grid(axis="y", alpha=.18)
    save(fig, "training-time-comparison.png")

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]}\n{[['TP', 'FN'], ['FP', 'TN']][i][j]}", ha="center", va="center", fontsize=18, color="white" if cm[i,j] > cm.max()/2 else "#18344A")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Malignant (0)", "Benign (1)"], yticklabels=["Malignant (0)", "Benign (1)"], xlabel="Predicted class", ylabel="Actual class", title="Selected 300-tree model: held-out confusion matrix")
    fig.colorbar(image, ax=ax, label="Sample count", shrink=.8)
    save(fig, "held-out-confusion-matrix.png")

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    names, values = zip(*importance)
    bars = ax.barh(names[::-1], [float(v) for v in values[::-1]], color=BLUE)
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.set(xlabel="Impurity-based importance (not causal)", title="Selected model: top 10 feature importances", xlim=(0, .165))
    ax.grid(axis="x", alpha=.18)
    save(fig, "feature-importance-top10.png")

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    names = ["Accuracy", "Malignant precision", "Malignant recall", "Specificity", "Malignant F1", "Balanced accuracy"]
    keys = ["accuracy", "malignant_precision", "malignant_recall", "specificity", "malignant_f1", "balanced_accuracy"]
    bars = ax.barh(names[::-1], [metrics[k] * 100 for k in keys[::-1]], color=BLUE)
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.set(xlabel="Classification metric (%)", xlim=(0, 108), title="Selected model: held-out classification metrics")
    ax.text(.02, -.16, f"ROC-AUC = {metrics['malignant_roc_auc']:.4f} (ranking measure; not classification accuracy)", transform=ax.transAxes, fontsize=10)
    ax.grid(axis="x", alpha=.18)
    save(fig, "held-out-classification-metrics.png")


if __name__ == "__main__":
    main()
