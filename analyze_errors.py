import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import Counter

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import read_samples, ChidDataset, collate_fn
from model import IdiomMultipleChoiceModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./models/chinese-roberta-wwm-ext")
    parser.add_argument("--ckpt", default="./output/best.pt")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--data_dir", default="./chid_competition")
    parser.add_argument("--max_samples", type=int, default=5000)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_cases", type=int, default=30)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--out_file", default="./output/error_analysis.txt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    samples = read_samples(os.path.join(args.data_dir, f"{args.split}.txt"),
                           os.path.join(args.data_dir, f"{args.split}_answer.csv"))
    if args.max_samples > 0:
        samples = samples[:args.max_samples]
    dataset = ChidDataset(samples, tokenizer, max_len=args.max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_fn)

    model = IdiomMultipleChoiceModel.from_checkpoint(args.model_path, args.ckpt, map_location="cpu").to(device)
    model.eval()

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            with torch.amp.autocast("cuda", enabled=args.fp16):
                _, logits = model(input_ids, attention_mask, token_type_ids)
            all_preds.extend(logits.argmax(dim=-1).tolist())

    total = 0
    correct = 0
    confusion = Counter()
    errors = []
    for sample, pred in zip(samples, all_preds):
        gold = sample["label"]
        if gold < 0:
            continue
        total += 1
        if pred == gold:
            correct += 1
        else:
            gold_idiom = sample["candidates"][gold]
            pred_idiom = sample["candidates"][pred]
            confusion[(gold_idiom, pred_idiom)] += 1
            errors.append((sample, gold_idiom, pred_idiom))

    acc = correct / total if total > 0 else 0.0
    lines = []
    lines.append(f"split={args.split} evaluated={total} accuracy={acc:.4f} errors={len(errors)}")
    lines.append("")
    lines.append("Top confused (gold -> predicted) pairs:")
    for (g, p), c in confusion.most_common(20):
        lines.append(f"  {g} -> {p} : {c}")
    lines.append("")
    lines.append(f"Sample error cases (first {args.num_cases}):")
    for sample, gold_idiom, pred_idiom in errors[:args.num_cases]:
        left = sample["left"][-40:]
        right = sample["right"][:40]
        lines.append("-" * 60)
        lines.append(f"context: ...{left}【____】{right}...")
        lines.append(f"gold: {gold_idiom}   pred: {pred_idiom}")
        lines.append(f"candidates: {' '.join(sample['candidates'])}")

    text = "\n".join(lines)
    with open(args.out_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(text[:2000])
    print(f"\nfull analysis written to {args.out_file}")


if __name__ == "__main__":
    main()
