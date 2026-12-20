import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import time
import json
import random
import argparse

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import read_samples, ChidDataset, collate_fn
from model import IdiomMultipleChoiceModel


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_seconds(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:d}h{m:02d}m{s:02d}s"


def evaluate(model, loader, device, fp16):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=fp16):
                _, logits = model(input_ids, attention_mask, token_type_ids)
            preds = logits.argmax(dim=-1)
            mask = labels >= 0
            correct += (preds[mask] == labels[mask]).sum().item()
            total += mask.sum().item()
    return correct / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./models/chinese-roberta-wwm-ext")
    parser.add_argument("--train_txt", default="./chid_competition/train.txt")
    parser.add_argument("--train_csv", default="./chid_competition/train_answer.csv")
    parser.add_argument("--dev_txt", default="./chid_competition/dev.txt")
    parser.add_argument("--dev_csv", default="./chid_competition/dev_answer.csv")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_samples", type=int, default=-1)
    parser.add_argument("--max_dev_samples", type=int, default=-1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=50)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    train_samples = read_samples(args.train_txt, args.train_csv)
    dev_samples = read_samples(args.dev_txt, args.dev_csv)
    if args.max_train_samples > 0:
        train_samples = train_samples[:args.max_train_samples]
    if args.max_dev_samples > 0:
        dev_samples = dev_samples[:args.max_dev_samples]
    print(f"train samples: {len(train_samples)}  dev samples: {len(dev_samples)}")

    train_set = ChidDataset(train_samples, tokenizer, max_len=args.max_len)
    dev_set = ChidDataset(dev_samples, tokenizer, max_len=args.max_len)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, drop_last=False,
    )
    dev_loader = DataLoader(
        dev_set, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, drop_last=False,
    )

    model = IdiomMultipleChoiceModel(args.model_path, dropout=args.dropout).to(device)

    no_decay = ["bias", "LayerNorm.weight"]
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr)

    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_optim_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_optim_steps * args.warmup_ratio),
        num_training_steps=total_optim_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    total_forward_steps = len(train_loader) * args.epochs
    global_step = 0
    start_time = time.time()
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=args.fp16):
                loss, _ = model(input_ids, attention_mask, token_type_ids, labels)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            global_step += 1

            if global_step % args.log_every == 0:
                elapsed = time.time() - start_time
                avg = elapsed / global_step
                remaining = total_forward_steps - global_step
                eta = remaining * avg
                print(
                    f"epoch {epoch + 1}/{args.epochs} step {global_step}/{total_forward_steps} "
                    f"loss {loss.item() * args.grad_accum:.4f} "
                    f"{avg * 1000:.1f} ms/step  elapsed {format_seconds(elapsed)}  eta {format_seconds(eta)}",
                    flush=True,
                )

        acc = evaluate(model, dev_loader, device, args.fp16)
        print(f"[epoch {epoch + 1}] dev accuracy = {acc:.4f}", flush=True)
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best.pt"))
            with open(os.path.join(args.output_dir, "best_info.json"), "w", encoding="utf-8") as f:
                json.dump({"epoch": epoch + 1, "dev_accuracy": acc,
                           "args": vars(args)}, f, ensure_ascii=False, indent=2)
            print(f"saved best checkpoint, dev acc {acc:.4f}", flush=True)

    print(f"training finished, best dev accuracy = {best_acc:.4f}")


if __name__ == "__main__":
    main()
