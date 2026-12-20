import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import json
import torch
from torch.utils.data import Dataset

TAG_PATTERN = re.compile(r"#idiom\d+#")
SENTINEL = "\x00"
IDIOM_LEN = 4


def read_label_map(csv_path):
    mapping = {}
    if csv_path is None or not os.path.exists(csv_path):
        return mapping
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                mapping[parts[0].strip()] = int(parts[1].strip())
            except ValueError:
                continue
    return mapping


def read_samples(txt_path, csv_path=None):
    label_map = read_label_map(csv_path)
    samples = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            candidates = obj["candidates"]
            for passage in obj["content"]:
                tags = TAG_PATTERN.findall(passage)
                for tag in tags:
                    masked = passage.replace(tag, SENTINEL)
                    masked = TAG_PATTERN.sub("[UNK]", masked)
                    left, right = masked.split(SENTINEL, 1)
                    samples.append({
                        "tag": tag,
                        "left": left,
                        "right": right,
                        "candidates": candidates,
                        "label": label_map.get(tag, -1),
                    })
    return samples


def build_tag_lookup(samples):
    return {s["tag"]: s for s in samples}


def read_ordered_tags(csv_path):
    tags = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tag = line.split(",")[0].strip()
            if tag:
                tags.append(tag)
    return tags


class ChidMlmDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id
        self.pad_id = tokenizer.pad_token_id
        self.mask_id = tokenizer.mask_token_id
        self.unk_id = tokenizer.unk_token_id

    def __len__(self):
        return len(self.samples)

    def _char_ids(self, text):
        ids = []
        for ch in text:
            token_id = self.tokenizer.convert_tokens_to_ids(ch)
            ids.append(token_id if token_id is not None else self.unk_id)
        return ids

    def __getitem__(self, index):
        sample = self.samples[index]
        left_ids = self.tokenizer.encode(sample["left"], add_special_tokens=False)
        right_ids = self.tokenizer.encode(sample["right"], add_special_tokens=False)
        budget = self.max_len - 2 - IDIOM_LEN
        half = budget // 2
        left_keep = left_ids[-half:] if half > 0 else []
        right_keep = right_ids[:budget - len(left_keep)]
        if len(left_keep) + len(right_keep) < budget:
            extra = budget - len(left_keep) - len(right_keep)
            need = len(left_keep) + extra
            left_keep = left_ids[-need:] if need > 0 else []
        mask_span = [self.mask_id] * IDIOM_LEN
        ids = [self.cls_id] + left_keep + mask_span + right_keep + [self.sep_id]
        mask_start = 1 + len(left_keep)
        mask_positions = list(range(mask_start, mask_start + IDIOM_LEN))
        ids = ids[:self.max_len]
        attn = [1] * len(ids)
        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids = ids + [self.pad_id] * pad_len
            attn = attn + [0] * pad_len

        candidate_ids = [self._char_ids(c)[:IDIOM_LEN] for c in sample["candidates"]]
        for c in candidate_ids:
            while len(c) < IDIOM_LEN:
                c.append(self.unk_id)

        target = [-100] * self.max_len
        if sample["label"] >= 0:
            gold = candidate_ids[sample["label"]]
            for pos, tid in zip(mask_positions, gold):
                target[pos] = tid

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "mlm_labels": torch.tensor(target, dtype=torch.long),
            "mask_positions": torch.tensor(mask_positions, dtype=torch.long),
            "candidate_ids": torch.tensor(candidate_ids, dtype=torch.long),
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "tag": sample["tag"],
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
        "mlm_labels": torch.stack([b["mlm_labels"] for b in batch], dim=0),
        "mask_positions": torch.stack([b["mask_positions"] for b in batch], dim=0),
        "candidate_ids": torch.stack([b["candidate_ids"] for b in batch], dim=0),
        "labels": torch.stack([b["label"] for b in batch], dim=0),
        "tags": [b["tag"] for b in batch],
    }
