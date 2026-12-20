import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import json
import torch
from torch.utils.data import Dataset

TAG_PATTERN = re.compile(r"#idiom\d+#")
SENTINEL = "\x00"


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
            tag = parts[0].strip()
            try:
                label = int(parts[1].strip())
            except ValueError:
                continue
            mapping[tag] = label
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
    lookup = {}
    for s in samples:
        lookup[s["tag"]] = s
    return lookup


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


class ChidDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=128, num_choices=10):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.num_choices = num_choices
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.samples)

    def _encode_choice(self, left_ids, right_ids, cand_ids):
        budget = self.max_len - 2 - len(cand_ids)
        if budget < 0:
            cand_ids = cand_ids[:self.max_len - 2]
            budget = 0
        half = budget // 2
        left_keep = left_ids[-half:] if half > 0 else []
        right_keep = right_ids[:budget - len(left_keep)]
        if len(left_keep) + len(right_keep) < budget:
            extra = budget - len(left_keep) - len(right_keep)
            need = len(left_keep) + extra
            left_keep = left_ids[-need:] if need > 0 else []
        ids = [self.cls_id] + left_keep + cand_ids + right_keep + [self.sep_id]
        ids = ids[:self.max_len]
        attn = [1] * len(ids)
        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids = ids + [self.pad_id] * pad_len
            attn = attn + [0] * pad_len
        token_type = [0] * self.max_len
        return ids, attn, token_type

    def __getitem__(self, index):
        sample = self.samples[index]
        left_ids = self.tokenizer.encode(sample["left"], add_special_tokens=False)
        right_ids = self.tokenizer.encode(sample["right"], add_special_tokens=False)
        all_ids = []
        all_attn = []
        all_type = []
        for cand in sample["candidates"]:
            cand_ids = self.tokenizer.encode(cand, add_special_tokens=False)
            ids, attn, token_type = self._encode_choice(left_ids, right_ids, cand_ids)
            all_ids.append(ids)
            all_attn.append(attn)
            all_type.append(token_type)
        return {
            "input_ids": torch.tensor(all_ids, dtype=torch.long),
            "attention_mask": torch.tensor(all_attn, dtype=torch.long),
            "token_type_ids": torch.tensor(all_type, dtype=torch.long),
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "tag": sample["tag"],
        }


def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch], dim=0)
    attention_mask = torch.stack([b["attention_mask"] for b in batch], dim=0)
    token_type_ids = torch.stack([b["token_type_ids"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    tags = [b["tag"] for b in batch]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": labels,
        "tags": tags,
    }
