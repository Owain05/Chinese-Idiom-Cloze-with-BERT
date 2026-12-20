import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class IdiomMultipleChoiceModel(nn.Module):
    def __init__(self, model_path, dropout=0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_path)
        self.encoder = AutoModel.from_pretrained(model_path)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        batch_size, num_choices, seq_len = input_ids.shape
        flat_input_ids = input_ids.view(-1, seq_len)
        flat_attention = attention_mask.view(-1, seq_len)
        flat_type = token_type_ids.view(-1, seq_len) if token_type_ids is not None else None
        outputs = self.encoder(
            input_ids=flat_input_ids,
            attention_mask=flat_attention,
            token_type_ids=flat_type,
        )
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).view(batch_size, num_choices)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels, ignore_index=-1)
        return loss, logits

    @classmethod
    def from_checkpoint(cls, model_path, ckpt_path, dropout=0.1, map_location="cpu"):
        model = cls(model_path, dropout=dropout)
        state = torch.load(ckpt_path, map_location=map_location)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        return model
