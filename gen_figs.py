"""Draw the README figures. Every number comes from the saved results:

assets/fig1_arch.png  diagram of the multiple-choice model (model.py)
assets/fig2_loss.png  training loss, parsed from results/logs/train_*.log
assets/fig3_acc.png   test / out accuracy, read from results/accuracy.csv (run eval/score.py first)

Usage: python gen_figs.py
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def parse_loss(path):
    steps, losses = [], []
    if not os.path.exists(path):
        return steps, losses
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"epoch \d+/(\d+) step (\d+)/(\d+) loss ([\d.]+)", line)
        if m:  # x = progress in epochs; the step counter runs over both epochs
            steps.append(int(m.group(2)) / int(m.group(3)) * int(m.group(1)))
            losses.append(float(m.group(4)))
    return steps, losses


def read_accuracy(path):
    """test/out accuracy per model, as computed by eval/score.py from the prediction files."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return {r["model"]: (float(r["test_accuracy"]), float(r["out_accuracy"])) for r in rows}


def main():
    parser = argparse.ArgumentParser()
    root = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--results_dir", default=os.path.join(root, "results"))
    parser.add_argument("--fig_dir", default=os.path.join(root, "assets"))
    args = parser.parse_args()
    plt.rcParams["axes.unicode_minus"] = False
    fig_dir = args.fig_dir
    os.makedirs(fig_dir, exist_ok=True)
    logs = os.path.join(args.results_dir, "logs")

    # Fig 2: training loss parsed from the logs. The multiple-choice loss (10-way cross-entropy) and the
    # MLM loss (over the 4 masked characters) are different objectives, so each gets its own panel.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150)
    for name, label, color in [("train_roberta_mc.log", "RoBERTa-wwm-ext", BLUE),
                               ("train_macbert_mc.log", "MacBERT-base", AQUA)]:
        s, l = parse_loss(os.path.join(logs, name))
        a1.plot(s, l, color=color, lw=1.0, label=label)
    a1.set_title("Multiple-choice loss (10-way cross-entropy)", fontsize=10)
    a1.legend(frameon=False)
    s, l = parse_loss(os.path.join(logs, "train_roberta_mlm.log"))
    a2.plot(s, l, color=ORANGE, lw=1.0)
    a2.set_title("MLM cloze loss, RoBERTa-wwm-ext (4 masked characters)", fontsize=10)
    for ax in (a1, a2):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Batch loss, every 50 steps")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_loss.png"))
    plt.close(fig)

    # Fig 3: test / out accuracy, read from results/accuracy.csv (python eval/score.py)
    acc = read_accuracy(os.path.join(args.results_dir, "accuracy.csv"))
    models = [("roberta_mc", "RoBERTa-wwm-ext\nmultiple-choice"), ("macbert_mc", "MacBERT-base\nmultiple-choice"),
              ("roberta_mlm", "RoBERTa-wwm-ext\nMLM cloze")]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    w = 0.36
    for i, (key, _) in enumerate(models):
        for j, (v, color, label) in enumerate([(acc[key][0], BLUE, "test (in-domain)"),
                                                (acc[key][1], ORANGE, "out (out-of-domain)")]):
            x = i + (j - 0.5) * (w + 0.02)
            ax.bar(x, v, w, color=color, label=label if i == 0 else None)
            ax.text(x, v + 0.005, f"{100 * v:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m[1] for m in models])
    ax.set_ylim(0.5, 0.8)
    ax.set_ylabel("Accuracy")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("ChID accuracy (23,209 test blanks, 27,704 out blanks)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_acc.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=150)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    def box(x, y, bw, bh, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.05",
                                    fc=fc, ec="#333333", lw=1.0))
        ax.text(x + bw / 2, y + bh / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, color="#555555", lw=1.0))

    box(0.2, 2.2, 2.4, 1.6, "[CLS] context,\ncandidate i in blank [SEP]", "#DEEBF7")
    box(3.4, 2.4, 1.9, 1.2, "BERT encoder\n([CLS] vector)", "#FCE4D6")
    box(6.0, 2.4, 1.7, 1.2, "linear layer\nscore s_i", "#E2EFDA")
    box(8.0, 1.2, 1.8, 3.6, "10 candidates\nsoftmax\ncross-entropy", "#FFF2CC")
    arrow(2.6, 3.0, 3.4, 3.0)
    arrow(5.3, 3.0, 6.0, 3.0)
    arrow(7.7, 3.0, 8.0, 3.0)
    ax.text(1.4, 1.6, "built for each candidate i = 0..9", ha="center", fontsize=7.5, color="#666666")
    ax.set_title("Multiple-choice fine-tuning with [CLS] scoring", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_arch.png"))
    plt.close(fig)

    print("figures saved to", fig_dir)


if __name__ == "__main__":
    main()
