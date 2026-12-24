#!/usr/bin/env python3
"""
UTRGen full-parameter fine-tuning for the RBP task (Level A / Level B).

Model: GPT2LMHeadModel, 8 layers / 16 heads / 384 dim / n_ctx=256
       (UTRGen-8layer-16head-384embd-length256 pretrained checkpoint).
Encoding: character-level NucleotideTokenizer (vocab of 9 tokens),
       [CLS] + seq + [SEP] + [PAD...] padded to --max_length; RNA is
       converted to DNA (U->T), which is what UTRGen was pretrained on.
Readout: mask-weighted mean pooling of the last hidden states -> CNN head
       (see finetune_common.classifier_head).
Tune:  all parameters are unfrozen and trained end-to-end.

Notes:
  1. Encoding follows the downstream classification scripts (add_special_tokens=True,
     i.e. [CLS] ... [SEP]). The frozen linear probe (utrgen_probe.py) uses the
     pretraining format instead ([nucleotides] + [SEP], no [CLS]).
  2. GPT2LMHeadModel (with lm_head) is used so that checkpoint keys match the
     pretrained Lightning checkpoint 1:1; lm_head is trainable but unused in the
     classification forward pass.

Usage: see README.md.
"""

import argparse
import os

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

from nucleotide_tokenizer import NucleotideTokenizer

import finetune_common as fc

MODEL_NAME = "UTRGen"

N_CTX, N_EMBD, N_LAYER, N_HEAD = 256, 384, 8, 16


class UTRGenClassifier(nn.Module):
    """GPT2 backbone + classification head, all parameters trainable."""

    def __init__(self, state, tokenizer):
        super().__init__()
        config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=N_CTX, n_ctx=N_CTX,
            n_embd=N_EMBD, n_layer=N_LAYER, n_head=N_HEAD,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        self.backbone = GPT2LMHeadModel(config)
        fc.print_load_ratio(self.backbone, state)
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        if unexpected:
            print(f"  [warn] unexpected keys: {unexpected[:3]}", flush=True)
        self.head = fc.classifier_head(N_EMBD)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True)
        h = out.hidden_states[-1]                       # (B, T, 384), after ln_f
        pooled = fc.masked_mean_pool(h, attention_mask)  # (B, 384)
        return self.head(pooled.unsqueeze(-1))          # (B, 384, 1) -> logits (B, 2)


class UTRGenAdapter:

    name = MODEL_NAME

    def __init__(self, pretrain_ckpt, max_length, vocab_file):
        self.pretrain_ckpt = pretrain_ckpt
        self.max_length = max_length
        self.tokenizer = NucleotideTokenizer(vocab_file=vocab_file)
        state = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Lightning ckpt keys carry a `model.` prefix; strip it to match GPT2LMHeadModel
        cleaned = {}
        for k, v in state.items():
            nk = k[len("model."):] if k.startswith("model.") else k
            if nk.startswith("pretrained_model."):
                nk = nk[len("pretrained_model."):]
            cleaned[nk] = v
        self._state = cleaned

    def new_model(self):
        return UTRGenClassifier(self._state, self.tokenizer)

    def encode(self, seqs):
        dna = [s.strip().upper().replace("U", "T") for s in seqs]
        enc = self.tokenizer(dna, max_length=self.max_length, padding="max_length",
                             truncation=True, add_special_tokens=True)
        ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        mask = (ids != self.tokenizer.pad_token_id).long()
        return ids, mask


def main():
    ap = fc.add_common_args(argparse.ArgumentParser(
        description="UTRGen full-parameter fine-tuning for the RBP task"))
    ap.add_argument("--vocab_file", required=True, help="Path to vocab.txt")
    args = ap.parse_args()

    if not args.pretrain_ckpt or not os.path.exists(args.pretrain_ckpt):
        raise SystemExit(f"Pretrained checkpoint not found: {args.pretrain_ckpt}")
    if not os.path.exists(args.vocab_file):
        raise SystemExit(f"Vocab file not found: {args.vocab_file}")

    adapter = UTRGenAdapter(args.pretrain_ckpt, args.max_length, args.vocab_file)
    fc.run_finetune(args, adapter)


if __name__ == "__main__":
    main()
