"""RoBERTa component (paper, Section 3, paragraph 3 and training details).

* `roberta-base` (12 layers, 768-d hidden) with a 3-way classification head
* fine-tuned for 5 epochs, batch size 16, AdamW with weight decay 0.01, linear warm-up/decay
* after fine-tuning it provides (a) class probabilities for the ensemble and
  (b) 768-d contextual embeddings (mean-pooled last hidden layer) for XGBoost

`model_name="tiny-random"` builds a small randomly initialised RoBERTa with a
BPE tokenizer trained on the fold's text. It exists only so the pipeline can be
smoke-tested without internet access / a GPU – its scores mean nothing.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, RobertaConfig,
                          RobertaForSequenceClassification, PreTrainedTokenizerFast,
                          get_linear_schedule_with_warmup)


class _TextDS(Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def _tiny_model(texts, num_labels):
    from tokenizers import ByteLevelBPETokenizer
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts, vocab_size=2000, min_frequency=1,
                            special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="<s>", eos_token="</s>",
                                  unk_token="<unk>", pad_token="<pad>", mask_token="<mask>",
                                  cls_token="<s>", sep_token="</s>")
    cfg = RobertaConfig(vocab_size=tok.vocab_size + 8, hidden_size=64, num_hidden_layers=2,
                        num_attention_heads=2, intermediate_size=128, max_position_embeddings=520,
                        num_labels=num_labels, pad_token_id=tok.pad_token_id,
                        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    return tok, RobertaForSequenceClassification(cfg)


class RobertaSentiment:
    def __init__(self, model_name="roberta-base", num_labels=3, epochs=5, batch_size=16, lr=2e-5,
                 weight_decay=0.01, max_length=256, warmup_ratio=0.06, device=None, seed=42, verbose=True):
        self.model_name, self.num_labels = model_name, num_labels
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.max_length, self.warmup_ratio = weight_decay, max_length, warmup_ratio
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.seed, self.verbose = seed, verbose
        self.tok = self.model = None

    def _encode(self, texts):
        return self.tok(list(texts), truncation=True, max_length=self.max_length, padding="max_length")

    def fit(self, texts, labels):
        torch.manual_seed(self.seed)
        if self.model_name == "tiny-random":
            self.tok, self.model = _tiny_model(list(texts), self.num_labels)
            lr = max(self.lr, 1e-3)
        else:
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name,
                                                                            num_labels=self.num_labels)
            lr = self.lr
        self.model.to(self.device)
        dl = DataLoader(_TextDS(self._encode(texts), np.asarray(labels)), batch_size=self.batch_size, shuffle=True)
        no_decay = ("bias", "LayerNorm.weight")
        groups = [
            {"params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
             "weight_decay": self.weight_decay},
            {"params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=lr)
        steps = self.epochs * len(dl)
        sched = get_linear_schedule_with_warmup(opt, math.ceil(self.warmup_ratio * steps), steps)
        self.model.train()
        for ep in range(self.epochs):
            tot = 0.0
            for batch in dl:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                tot += loss.item()
            if self.verbose:
                print(f"    [roberta] epoch {ep + 1}/{self.epochs}  loss={tot / len(dl):.4f}")
        return self

    @torch.no_grad()
    def predict_proba_and_embed(self, texts, batch_size=64):
        self.model.eval()
        dl = DataLoader(_TextDS(self._encode(texts)), batch_size=batch_size)
        probs, embs = [], []
        for batch in dl:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            out = self.model(**batch, output_hidden_states=True)
            probs.append(torch.softmax(out.logits, -1).cpu())
            h = out.hidden_states[-1]
            m = batch["attention_mask"].unsqueeze(-1).float()
            embs.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
        return torch.cat(probs).numpy(), torch.cat(embs).numpy()
