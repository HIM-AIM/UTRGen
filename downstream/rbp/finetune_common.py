#!/usr/bin/env python3
"""
Shared training/evaluation framework for RBP full-parameter fine-tuning.

The protocol is model-independent (it mirrors the frozen linear probe in
utrgen_probe.py so that probe vs. fine-tuning are directly comparable):

  - Split      StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
  - Readout    mask-weighted mean pooling of the last hidden states
  - Head       CNN head: Conv1d(D->64) -> ReLU -> Dropout -> Conv1d(64->64)
               -> ReLU -> Dropout -> AdaptiveAvgPool -> Linear(64->2).
               The pooled feature (B, D) is fed as a length-1 sequence
               (B, D, 1) so the Conv1d layers accept it.
  - Optimizer  AdamW(lr, weight_decay), ALL parameters trainable
  - Clipping   clip_grad_norm_ 1.0
  - Early stop monitors val AUROC; stops after `patience` epochs without
               improvement and rolls back to the best weights before evaluating
  - Metrics    AUROC / AUPR / ACC (threshold 0.5)
  - Output     TSV, one row per RBP, same columns as the probe summary

Model scripts only implement an adapter:
    class XxxAdapter:
        name       : str                    # feature name written to the result table
        pretrain_ckpt : str                 # path of the pretrained checkpoint (print only)
        def encode(self, seqs) -> (LongTensor (N,T), LongTensor (N,T))
        def new_model(self) -> nn.Module    # must return a fresh model with the
                                            # pretrained weights loaded (every fold
                                            # restarts from the same pretrained weights)
    The model forward signature is forward(input_ids, attention_mask) -> logits (B, 2).

Usage: see argparse of the model script (e.g. utrgen_finetune.py).
"""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

N_CLASS = 2


# --------------------------------------------------------------------------- #
# Shared utilities
# --------------------------------------------------------------------------- #
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(gpu):
    """Map --gpu N to a device string.

    Works best together with CUDA_VISIBLE_DEVICES: `CUDA_VISIBLE_DEVICES=3
    --gpu 0` uses the 3rd physical GPU.
    """
    if not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU (will be slow)", flush=True)
        return "cpu"
    n = torch.cuda.device_count()
    if gpu >= n:
        raise SystemExit(f"--gpu {gpu} is out of range: {n} visible GPU(s) (ids 0~{n - 1}). "
                         f"If CUDA_VISIBLE_DEVICES is set, ids start from 0.")
    return f"cuda:{gpu}"


def masked_mean_pool(hidden, attention_mask):
    """(B, T, D) + (B, T) -> (B, D), mask-weighted mean."""
    m = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def classifier_head(in_dim, hidden_dim=64, dropout=0.3, n_class=N_CLASS):
    """CNN classification head.

    Input:  (B, in_dim, L)  -- the pooled feature (B, D) is passed as L=1
                               by the model scripts (see utrgen_finetune.py).
    Output: (B, n_class)
    """
    return nn.Sequential(
        nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(hidden_dim, n_class),
    )


def print_load_ratio(module, state, tag=""):
    """Print how much of the pretrained checkpoint was loaded."""
    msd = module.state_dict()
    loaded = sum(t.numel() for k, t in msd.items() if k in state)
    total = sum(t.numel() for t in msd.values())
    missing = [k for k in msd if k not in state]
    print(f"  {tag}pretrained_load_ratio={loaded / max(1, total):.6f} "
          f"(missing={len(missing)}, state_dict entries={len(state)})", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_common_args(ap):
    """Arguments shared by the fine-tuning entry points."""
    ap.add_argument("--pretrain_ckpt", default=None, help="Pretrained checkpoint path")
    ap.add_argument("--samples_dir", required=True,
                    help="Directory containing <RBP>.tsv files (columns: seq, label)")
    ap.add_argument("--output_file", required=True, help="Output TSV path")
    ap.add_argument("--rbps", nargs="+", default=None,
                    help="RBPs to run; defaults to all .tsv files in samples_dir")
    ap.add_argument("--folds", type=int, default=5, help="Number of stratified CV folds")
    ap.add_argument("--epochs", type=int, default=10, help="Max training epochs per fold")
    ap.add_argument("--patience", type=int, default=3,
                    help="Early stopping patience on validation AUROC")
    ap.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    ap.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size")
    ap.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--gpu", type=int, default=0,
                    help="Visible GPU index to use (slot, not physical id)")
    return ap


def resolve_rbps(samples_dir, rbps):
    if rbps:
        return list(rbps)
    return sorted(f[:-4] for f in os.listdir(samples_dir) if f.endswith(".tsv"))


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_one_epoch(model, ids, mask, labels, optimizer, criterion, device, batch_size):
    model.train()
    perm = np.random.permutation(len(labels))
    total_loss, n = 0.0, 0
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i + batch_size]
        b_ids = ids[idx].to(device)
        b_mask = mask[idx].to(device)
        b_y = torch.as_tensor(labels[idx], dtype=torch.long, device=device)

        optimizer.zero_grad()
        logits = model(b_ids, b_mask)
        loss = criterion(logits, b_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * len(idx)
        n += len(idx)
    return total_loss / max(n, 1)


@torch.no_grad()
def predict(model, ids, mask, device, batch_size=64):
    model.eval()
    probs = []
    for i in range(0, len(ids), batch_size):
        logits = model(ids[i:i + batch_size].to(device), mask[i:i + batch_size].to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def metrics(y, p, threshold=0.5):
    return dict(
        auroc=roc_auc_score(y, p) if len(set(y)) > 1 else 0.0,
        aupr=average_precision_score(y, p) if len(set(y)) > 1 else 0.0,
        acc=accuracy_score(y, (p >= threshold).astype(int)),
    )


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def run_finetune(args, adapter):
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1 (otherwise there is no epoch to roll back to)")
    set_seed(args.seed)
    device = resolve_device(args.gpu)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    print(f"device={device}", flush=True)
    print(f"model={adapter.name}", flush=True)
    print(f"pretrain_ckpt={args.pretrain_ckpt}", flush=True)
    print(f"hyper: folds={args.folds} epochs={args.epochs} patience={args.patience} "
          f"lr={args.lr} wd={args.weight_decay} bs={args.batch_size} "
          f"max_length={args.max_length} seed={args.seed}", flush=True)

    rbps = resolve_rbps(args.samples_dir, args.rbps)
    print(f"\n{len(rbps)} RBP(s): {' '.join(rbps)}\n", flush=True)

    rows, skipped = [], []
    for rbp in rbps:
        path = os.path.join(args.samples_dir, f"{rbp}.tsv")
        if not os.path.exists(path):
            print(f"[{rbp}] sample file not found, skipped", flush=True)
            skipped.append((rbp, "file not found"))
            continue

        df = pd.read_csv(path, sep="\t")
        seqs = df["seq"].astype(str).tolist()
        y = df["label"].astype(int).to_numpy()
        n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())

        # Stratified K-fold needs at least `folds` samples per class
        if min(n_pos, n_neg) < args.folds:
            print(f"[{rbp}] pos/neg = {n_pos}/{n_neg}, fewer than {args.folds} folds, skipped\n", flush=True)
            skipped.append((rbp, f"too few samples pos={n_pos} neg={n_neg}"))
            continue

        print(f"[{rbp}] n={len(y)} (pos={n_pos}, neg={n_neg})", flush=True)
        # Encode once and reuse; batches are indexed from the encoded tensors
        ids_all, mask_all = adapter.encode(seqs)

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        fold_metrics, best_epochs = [], []
        for fold, (tr, va) in enumerate(skf.split(seqs, y)):
            model = adapter.new_model().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                          weight_decay=args.weight_decay)
            criterion = nn.CrossEntropyLoss()

            tr_ids, tr_mask, tr_y = ids_all[tr], mask_all[tr], y[tr]
            va_ids, va_mask, va_y = ids_all[va], mask_all[va], y[va]

            best_auroc, best_state, best_ep, bad = -1.0, None, 0, 0
            for ep in range(1, args.epochs + 1):
                t0 = time.time()
                loss = train_one_epoch(model, tr_ids, tr_mask, tr_y, optimizer,
                                       criterion, device, args.batch_size)
                p = predict(model, va_ids, va_mask, device)
                m = metrics(va_y, p)
                improved = m["auroc"] > best_auroc
                if improved:
                    best_auroc = m["auroc"]
                    best_ep, bad = ep, 0
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                else:
                    bad += 1
                print(f"  fold{fold + 1} ep{ep}: loss={loss:.4f} "
                      f"val_auroc={m['auroc']:.4f} val_aupr={m['aupr']:.4f} "
                      f"({time.time() - t0:.1f}s){' *' if improved else ''}", flush=True)
                if bad >= args.patience:
                    print(f"  fold{fold + 1} early stop at ep{ep} (best ep{best_ep}, "
                          f"val_auroc={best_auroc:.4f})", flush=True)
                    break

            # Roll back to the best weights before evaluating (same protocol as the probe)
            model.load_state_dict(best_state)
            p = predict(model, va_ids, va_mask, device)
            fold_metrics.append(metrics(va_y, p))
            best_epochs.append(best_ep)

            print(f"  fold{fold + 1} >>> AUROC={fold_metrics[-1]['auroc']:.4f} "
                  f"AUPR={fold_metrics[-1]['aupr']:.4f} "
                  f"ACC={fold_metrics[-1]['acc']:.4f} (best ep{best_ep})", flush=True)

            del model, optimizer, best_state
            torch.cuda.empty_cache()

        r = {
            "RBP": rbp,
            "feature": f"{adapter.name}_finetune",
            "n": len(y),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc_mean": float(np.mean([f["auroc"] for f in fold_metrics])),
            "auroc_std": float(np.std([f["auroc"] for f in fold_metrics])),
            "aupr_mean": float(np.mean([f["aupr"] for f in fold_metrics])),
            "aupr_std": float(np.std([f["aupr"] for f in fold_metrics])),
            "acc_mean": float(np.mean([f["acc"] for f in fold_metrics])),
            "acc_std": float(np.std([f["acc"] for f in fold_metrics])),
            "auroc_per_fold": "|".join(f"{f['auroc']:.4f}" for f in fold_metrics),
            "best_epoch_per_fold": "|".join(str(e) for e in best_epochs),
        }
        rows.append(r)
        print(f"  >>> {rbp} fine-tune AUROC={r['auroc_mean']:.4f}±{r['auroc_std']:.4f} "
              f"AUPR={r['aupr_mean']:.4f} ACC={r['acc_mean']:.4f}\n", flush=True)

        # Dump after every RBP so an interruption never loses finished results
        pd.DataFrame(rows).to_csv(args.output_file, sep="\t", index=False)

    if rows:
        pd.DataFrame(rows).to_csv(args.output_file, sep="\t", index=False)
        print(f"Done: {len(rows)} RBP(s) -> {args.output_file}", flush=True)
    else:
        print("No RBP finished successfully", flush=True)
    if skipped:
        print("Skipped RBPs:", flush=True)
        for name, why in skipped:
            print(f"  {name}: {why}", flush=True)
