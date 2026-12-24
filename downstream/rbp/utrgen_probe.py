#!/usr/bin/env python3
"""
UTRGen RBP probing (Level A / Level B) -- frozen-embedding linear probe.

For each RBP (with pre-built matched positive/negative samples), we:
  1. Load the frozen pre-trained UTRGen (GPT2) backbone.
  2. Extract final-layer hidden states (mean-pool and EOS-token pooling).
  3. Train a linear classifier (logistic regression) on the frozen embeddings
     to predict "contains the RBP motif" vs "does not".
  4. Compare against two non-pre-trained baselines built on the raw sequence:
       - base composition (4 features)
       - 4-mer frequency (256 features)
  Evaluation: stratified 5-fold CV -> AUROC / AUPR / ACC (mean +- std).

Interpretation: if the frozen UTRGen embedding clearly beats the 4-mer
baseline, the pre-trained representation encodes RBP-motif information beyond
simple short-kmer composition.

Input: --samples_dir contains one TSV per RBP (<RBP>.tsv) with columns
       `seq` (RNA sequence, U is converted to T) and `label` (0/1).

Usage:
  python utrgen_probe.py \
    --pretrain_ckpt path/to/pretrained.ckpt \
    --vocab_file ../../vocab.txt \
    --samples_dir path/to/rbp/samples \
    --output_file rbp_probe_levelA.tsv
"""

import argparse
import os
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.feature_extraction.text import CountVectorizer
from transformers import GPT2Config, GPT2LMHeadModel

from nucleotide_tokenizer import NucleotideTokenizer

BASES_DNA = ["A", "C", "G", "T"]


# --------------------------------------------------------------------------- #
# Model + tokenizer
# --------------------------------------------------------------------------- #
def load_model(ckpt_path, vocab_path, device):
    tokenizer = NucleotideTokenizer(vocab_file=vocab_path)
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_ctx=256, n_embd=384, n_layer=8, n_head=16,
        n_positions=256, pad_token_id=tokenizer.pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    new_sd = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[6:]
        if nk.startswith("pretrained_model."):
            nk = nk[len("pretrained_model."):]
        new_sd[nk] = v
    mk, uk = model.load_state_dict(new_sd, strict=False)
    msd = model.state_dict()
    loaded = sum(t.numel() for k, t in msd.items() if k in new_sd)
    total = sum(t.numel() for t in msd.values())
    print(f"loaded {loaded/total:.4f} of params; missing={len(mk)} unexpected={len(uk)}")
    model.eval().to(device)
    return model, tokenizer


def encode_batch(seqs, tokenizer, max_len=256):
    """DNA sequences -> (input_ids, attention_mask) tensors, pretraining format:
       [nucleotides...] [SEP] [PAD...]"""
    vocab = tokenizer.vocab
    unk = vocab["[UNK]"]; sep = vocab["[SEP]"]; pad = vocab["[PAD]"]
    ids_list, mask_list = [], []
    for s in seqs:
        s = s.replace("U", "T")  # RNA -> DNA (model vocab uses T)
        ids = [vocab.get(c, unk) for c in s]
        if len(ids) >= max_len:
            ids = ids[: max_len - 1]
        ids = ids + [sep]
        n = len(ids)
        ids = ids + [pad] * (max_len - n)
        mask = [1] * n + [0] * (max_len - n)
        ids_list.append(ids)
        mask_list.append(mask)
    return (torch.tensor(ids_list, dtype=torch.long),
            torch.tensor(mask_list, dtype=torch.long))


@torch.no_grad()
def extract_embeddings(model, seqs, tokenizer, device, batch_size=64):
    """Return mean-pooled and EOS-pooled final-layer embeddings."""
    means, eos = [], []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        ids, mask = encode_batch(batch, tokenizer)
        ids, mask = ids.to(device), mask.to(device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[-1]  # (B, L, 384)
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)  # (B, 384)
        lengths = mask.sum(1) - 1  # last valid token (the [SEP])
        e = h[torch.arange(h.shape[0]), lengths]  # (B, 384)
        means.append(mean.cpu().numpy())
        eos.append(e.cpu().numpy())
    return np.vstack(means), np.vstack(eos)


# --------------------------------------------------------------------------- #
# Baselines on raw sequence
# --------------------------------------------------------------------------- #
def composition_features(seqs):
    X = np.zeros((len(seqs), 4))
    for i, s in enumerate(seqs):
        s = s.replace("U", "T")
        L = max(1, len(s))
        for j, b in enumerate(BASES_DNA):
            X[i, j] = s.count(b) / L
    return X


def kmer_features(seqs, k=4):
    kmers = ["".join(p) for p in product(BASES_DNA, repeat=k)]
    seqs_dna = [s.replace("U", "T") for s in seqs]
    vec = CountVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False, vocabulary=kmers)
    return vec.fit_transform(seqs_dna).toarray().astype(float)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def cv_eval(X, y, n_splits=5, seed=42):
    """Stratified K-fold logistic regression -> mean/std AUROC, AUPR, ACC."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs, auprs, accs = [], [], []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pred = clf.predict(X[te])
        aucs.append(roc_auc_score(y[te], p))
        auprs.append(average_precision_score(y[te], p))
        accs.append(accuracy_score(y[te], pred))
    return dict(auroc_mean=np.mean(aucs), auroc_std=np.std(aucs),
                aupr_mean=np.mean(auprs), aupr_std=np.std(auprs),
                acc_mean=np.mean(accs), acc_std=np.std(accs))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="UTRGen frozen linear probe for the RBP task")
    ap.add_argument("--pretrain_ckpt", required=True, help="Pretrained checkpoint path")
    ap.add_argument("--vocab_file", required=True, help="Path to vocab.txt")
    ap.add_argument("--samples_dir", required=True,
                    help="Directory containing <RBP>.tsv files (columns: seq, label)")
    ap.add_argument("--output_file", default="probe_results.tsv", help="Output TSV path")
    ap.add_argument("--rbps", nargs="+", default=None,
                    help="RBPs to run; defaults to all .tsv files in samples_dir")
    ap.add_argument("--folds", type=int, default=5, help="Number of stratified CV folds")
    ap.add_argument("--batch_size", type=int, default=64, help="Batch size for embedding extraction")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    args = ap.parse_args()

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    model, tokenizer = load_model(args.pretrain_ckpt, args.vocab_file, device)

    rbps = args.rbps or sorted(f[:-4] for f in os.listdir(args.samples_dir) if f.endswith(".tsv"))
    rows = []
    for rbp in rbps:
        path = os.path.join(args.samples_dir, f"{rbp}.tsv")
        df = pd.read_csv(path, sep="\t")
        seqs = df["seq"].astype(str).tolist()
        y = df["label"].astype(int).to_numpy()
        n_pos = int(y.sum()); n_neg = int(len(y) - y.sum())
        print(f"\n[{rbp}] n={len(y)} (pos={n_pos}, neg={n_neg})")

        # frozen UTRGen embeddings
        mean_emb, eos_emb = extract_embeddings(model, seqs, tokenizer, device,
                                               batch_size=args.batch_size)

        features = {
            "UTRGen_mean": mean_emb,
            "UTRGen_EOS": eos_emb,
            "composition": composition_features(seqs),
            "4mer": kmer_features(seqs, k=4),
        }
        for name, X in features.items():
            r = cv_eval(X, y, n_splits=args.folds, seed=args.seed)
            r.update({"RBP": rbp, "feature": name, "n": len(y)})
            rows.append(r)
            print(f"  {name:14s} AUROC={r['auroc_mean']:.4f}±{r['auroc_std']:.4f} "
                  f"AUPR={r['aupr_mean']:.4f}±{r['aupr_std']:.4f} "
                  f"ACC={r['acc_mean']:.4f}±{r['acc_std']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.output_file, sep="\t", index=False)
    print(f"\nsaved -> {args.output_file}")


if __name__ == "__main__":
    main()
