import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM


class IdiomMlmModel(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.encoder = AutoModelForMaskedLM.from_pretrained(model_path)

    def forward(self, input_ids, attention_mask, mlm_labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, labels=mlm_labels)
        return outputs.loss, outputs.logits

    def score_candidates(self, input_ids, attention_mask, mask_positions, candidate_ids):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        batch_size, num_masks = mask_positions.shape
        num_choices = candidate_ids.shape[1]
        index = mask_positions.unsqueeze(-1).expand(-1, -1, log_probs.shape[-1])
        mask_log_probs = torch.gather(log_probs, 1, index)
        scores = []
        for c in range(num_choices):
            cand = candidate_ids[:, c, :]
            gathered = torch.gather(mask_log_probs, 2, cand.unsqueeze(-1)).squeeze(-1)
            scores.append(gathered.sum(dim=1))
        return torch.stack(scores, dim=1)

    @classmethod
    def from_checkpoint(cls, model_path, ckpt_path, map_location="cpu"):
        model = cls(model_path)
        state = torch.load(ckpt_path, map_location=map_location)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        return model
