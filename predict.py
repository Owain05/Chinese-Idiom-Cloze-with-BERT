import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import read_samples, build_tag_lookup, read_ordered_tags, ChidDataset, collate_fn
from model import IdiomMultipleChoiceModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./models/chinese-roberta-wwm-ext")
    parser.add_argument("--ckpt", default="./output/best.pt")
    parser.add_argument("--split", default="test", choices=["test", "out", "dev"])
    parser.add_argument("--data_dir", default="./chid_competition")
    parser.add_argument("--student", default="学号_姓名")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    txt_path = os.path.join(args.data_dir, f"{args.split}.txt")
    csv_path = os.path.join(args.data_dir, f"{args.split}_answer.csv")

    samples = read_samples(txt_path, csv_path if args.eval else None)
    lookup = build_tag_lookup(samples)
    ordered_tags = read_ordered_tags(csv_path)
    ordered_samples = [lookup[t] for t in ordered_tags if t in lookup]

    dataset = ChidDataset(ordered_samples, tokenizer, max_len=args.max_len)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, drop_last=False,
    )

    model = IdiomMultipleChoiceModel.from_checkpoint(
        args.model_path, args.ckpt, map_location="cpu").to(device)
    model.eval()

    predictions = []
    label_map = {}
    if args.eval:
        for s in samples:
            label_map[s["tag"]] = s["label"]

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            with torch.amp.autocast("cuda", enabled=args.fp16):
                _, logits = model(input_ids, attention_mask, token_type_ids)
            preds = logits.argmax(dim=-1).tolist()
            for tag, pred in zip(batch["tags"], preds):
                predictions.append((tag, pred))

    out_name = f"{args.split}_{args.student}.csv"
    out_path = os.path.join(args.output_dir, out_name)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        for tag, pred in predictions:
            f.write(f"{tag},{pred}\n")
    print(f"wrote {len(predictions)} predictions to {out_path}")

    if args.eval and label_map:
        correct = sum(1 for tag, pred in predictions
                      if label_map.get(tag, -1) == pred and label_map.get(tag, -1) >= 0)
        total = sum(1 for tag, _ in predictions if label_map.get(tag, -1) >= 0)
        if total > 0:
            print(f"{args.split} accuracy = {correct / total:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()
