"""Score the saved predictions against the ChID answer files.

Reads results/predictions/{test,out}_*.csv and the answer files
chid_competition/{test,out}_answer.csv (both: one "#idiom######,index" per line,
no header) and writes results/accuracy.csv.

Usage (from the repo root): python eval/score.py [--data_dir ./chid_competition]
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("roberta_mc", "RoBERTa-wwm-ext, multiple-choice [CLS]"),
          ("macbert_mc", "MacBERT-base, multiple-choice [CLS]"),
          ("roberta_mlm", "RoBERTa-wwm-ext, MLM cloze")]


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "chid_competition"))
    args = ap.parse_args()
    rows = []
    for key, name in MODELS:
        row = {"model": key, "description": name}
        for split in ["test", "out"]:
            gold = load(os.path.join(args.data_dir, f"{split}_answer.csv"))
            pred = load(os.path.join(ROOT, "results", "predictions", f"{split}_{key}.csv"))
            correct = sum(pred.get(k) == v for k, v in gold.items())
            row[f"{split}_correct"] = correct
            row[f"{split}_total"] = len(gold)
            row[f"{split}_accuracy"] = round(correct / len(gold), 4)
        rows.append(row)
        print(f"{name:42} test {row['test_correct']}/{row['test_total']} = {row['test_accuracy']:.4f}   "
              f"out {row['out_correct']}/{row['out_total']} = {row['out_accuracy']:.4f}")
    out = os.path.join(ROOT, "results", "accuracy.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
