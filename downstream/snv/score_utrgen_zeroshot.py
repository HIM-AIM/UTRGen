#!/usr/bin/env python3
"""UTRGen 5'UTR SNV zero-shot scoring (Phase 3).

For reference / alternative mature 5'UTR pairs, compute sequence
log-likelihood changes using the original pre-trained UTRGen GPT-2 weights
(no fine-tuning on variant labels, no use of clinical labels).

Scoring definitions (strict GPT-2 shift: logits[j] predicts token j+1):
  ll_nt   = sum_{j=1}^{N-1} log P(x_j | x_0..x_{j-1})   (excludes x_0 and EOS)
  ll_eos  = log P(SEP | x_0..x_{N-1})
  delta_ll_no_eos   = ll_nt(ALT) - ll_nt(REF)
  delta_ll_with_eos = (ll_nt+ll_eos)(ALT) - (ll_nt+ll_eos)(REF)
  site_llr = log P(alt_p | prefix) - log P(ref_p | prefix), from logits[p-1];
             NaN when p == 0 (first_token_unscorable).

Input: the Phase 2 pair table (02_reference_variant_pairs.tsv) with columns
       variant_id, transcript_id, clinsig, utr_length, utr_pos_0based,
       ref_seq, alt_seq.

Usage:
  python score_utrgen_zeroshot.py \
    --pairs outputs/02_reference_variant_pairs.tsv \
    --pretrain_ckpt path/to/pretrained.ckpt \
    --vocab_file ../../vocab.txt \
    --output_dir outputs --output_name 03_all_variant_scores.tsv \
    [--ids_file sel.tsv] [--limit N] [--device cpu] [--batch_size 32]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

SEP_ID = 3
PAD_ID = 0

REQ_COLS = [
    "variant_id", "transcript_id", "clinsig", "utr_length", "utr_pos_0based",
    "window_start_0based", "window_end_0based", "window_len_nt",
    "variant_pos_window_0based", "is_full_utr", "ref_window", "alt_window",
    "ll_ref_no_eos", "ll_alt_no_eos", "ll_ref_eos", "ll_alt_eos", "site_llr",
    "delta_ll_no_eos", "delta_ll_with_eos", "site_status", "run_status",
    "error_reason",
]


def load_vocab(vocab_file):
    """Build char->id from the line order of vocab.txt (same as NucleotideTokenizer)."""
    with open(vocab_file) as f:
        tokens = [line.strip() for line in f if line.strip()]
    return {t: i for i, t in enumerate(tokens)}


def load_model(checkpoint, vocab_file, device):
    from transformers import GPT2Config, GPT2LMHeadModel
    vocab = load_vocab(vocab_file)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    cleaned = {k[len("model."):] if k.startswith("model.") else k: v
               for k, v in sd.items()}
    config = GPT2Config(vocab_size=len(vocab), n_positions=256, n_ctx=256,
                        n_embd=384, n_layer=8, n_head=16, bos_token_id=None,
                        eos_token_id=SEP_ID, pad_token_id=PAD_ID)
    model = GPT2LMHeadModel(config)
    model.load_state_dict(cleaned, strict=True)  # fail loudly on any key mismatch
    model.eval()
    model.to(device)
    return model, vocab


def window_sequence(utr, pos, window_nt=255):
    """Return (window, start, end, pos_window, is_full). utr is uppercase DNA."""
    L = len(utr)
    if L <= window_nt:
        return utr, 0, L, pos, True
    start = min(max(pos - 127, 0), L - window_nt)
    end = start + window_nt
    return utr[start:end], start, end, pos - start, False


def encode(seq, char2id):
    """DNA string -> list of nt ids; raises ValueError on illegal characters."""
    ids = []
    for ch in seq:
        if ch == "U":
            ch = "T"
        if ch not in char2id:
            raise ValueError(f"illegal char {ch!r}")
        ids.append(char2id[ch])
    return ids


@torch.inference_mode()
def score_batch(model, ids, mask, device):
    """ids [B, L], mask [B, L]. Returns (ll_nt [B], ll_eos [B])."""
    logits = model(input_ids=ids, attention_mask=mask).logits  # [B, L, 9]
    logp = logits[:, :-1, :].float().log_softmax(dim=-1)       # [B, L-1, 9]
    tgt = ids[:, 1:]                                           # [B, L-1]
    token_logp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    is_nt = (tgt >= 5) & (tgt <= 8)
    is_eos = (tgt == SEP_ID)
    ll_nt = (token_logp * is_nt.float()).sum(dim=1)   # exclude x_0 and EOS
    ll_eos = (token_logp * is_eos.float()).sum(dim=1)
    return ll_nt, ll_eos


@torch.inference_mode()
def score_site_llr(model, ref_ids_batch, p):
    """site_llr from logits[p-1] of the REF input (prefix identical to ALT)."""
    ids = ref_ids_batch.to(model.device)
    mask = (ids != PAD_ID).long()
    logits = model(input_ids=ids, attention_mask=mask).logits
    logp_p = logits[:, p - 1, :].float().log_softmax(dim=-1)  # [B, 9] predicts position p
    return logp_p


def pad_batch(list_of_ids):
    L = max(len(x) for x in list_of_ids)
    ids = torch.zeros(len(list_of_ids), L, dtype=torch.long)
    mask = torch.zeros(len(list_of_ids), L, dtype=torch.long)
    for i, x in enumerate(list_of_ids):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        mask[i, :len(x)] = 1
    return ids, mask


def score_pair(model, char2id, utr_ref, utr_alt, pos, window_nt, device):
    """Score one ref/alt 5'UTR pair; returns the score fields (no variant metadata)."""
    if len(utr_ref) != len(utr_alt):
        raise ValueError("ref/alt length mismatch")
    ref_win, ws, we, pos_w, is_full = window_sequence(utr_ref, pos, window_nt)
    alt_win = utr_alt[ws:we]
    if len(ref_win) != len(alt_win):
        raise ValueError("window length mismatch")
    diff = [k for k in range(len(ref_win)) if ref_win[k] != alt_win[k]]
    if len(diff) != 1 or diff[0] != pos_w:
        raise ValueError(f"window diff not single at pos: {diff}")

    ref_ids = encode(ref_win, char2id) + [SEP_ID]
    alt_ids = encode(alt_win, char2id) + [SEP_ID]
    ids, mask = pad_batch([ref_ids, alt_ids])
    ids, mask = ids.to(device), mask.to(device)
    ll_nt, ll_eos = score_batch(model, ids, mask, device)
    ll_ref_nt, ll_alt_nt = float(ll_nt[0]), float(ll_nt[1])
    ll_ref_eos, ll_alt_eos = float(ll_eos[0]), float(ll_eos[1])

    delta_no_eos = ll_alt_nt - ll_ref_nt
    delta_with_eos = (ll_alt_nt + ll_alt_eos) - (ll_ref_nt + ll_ref_eos)

    site_llr = np.nan
    site_status = ""
    if pos_w >= 1:
        logp_p = score_site_llr(model, ids[0:1], pos_w)
        ref_id = char2id[ref_win[pos_w]]
        alt_id = char2id[alt_win[pos_w]]
        site_llr = float(logp_p[0, alt_id] - logp_p[0, ref_id])
        site_status = "ok"
    else:
        site_status = "first_token_unscorable"

    return {
        "window_start_0based": ws, "window_end_0based": we,
        "window_len_nt": len(ref_win), "variant_pos_window_0based": pos_w,
        "is_full_utr": is_full, "ref_window": ref_win, "alt_window": alt_win,
        "ll_ref_no_eos": ll_ref_nt, "ll_alt_no_eos": ll_alt_nt,
        "ll_ref_eos": ll_ref_eos, "ll_alt_eos": ll_alt_eos,
        "site_llr": site_llr, "delta_ll_no_eos": delta_no_eos,
        "delta_ll_with_eos": delta_with_eos, "site_status": site_status,
    }


def run(args):
    model, vocab = load_model(args.pretrain_ckpt, args.vocab_file, args.device)
    char2id = {k: v for k, v in vocab.items() if k in ("A", "T", "C", "G", "U")}
    char2id["U"] = char2id["T"]

    pairs = pd.read_csv(args.pairs, sep="\t")
    if args.ids_file:
        sel = pd.read_csv(args.ids_file, sep="\t")
        ids_set = set(sel.iloc[:, 0].astype(str))
        pairs = pairs[pairs["variant_id"].isin(ids_set)].reset_index(drop=True)
    if args.limit:
        pairs = pairs.head(args.limit).reset_index(drop=True)

    print(f"# variants to score: {len(pairs)}", flush=True)
    rows = []
    for i, r in pairs.iterrows():
        vid = r["variant_id"]
        try:
            utr_ref = str(r["ref_seq"]).upper().replace("U", "T")
            utr_alt = str(r["alt_seq"]).upper().replace("U", "T")
            pos = int(r["utr_pos_0based"])
            sc = score_pair(model, char2id, utr_ref, utr_alt, pos,
                            args.window_nt, args.device)
            rows.append({
                "variant_id": vid, "transcript_id": r["transcript_id"],
                "clinsig": r["clinsig"], "utr_length": int(r["utr_length"]),
                "utr_pos_0based": pos, **sc,
                "run_status": "ok", "error_reason": "",
            })
        except Exception as e:
            rows.append({
                "variant_id": vid, "transcript_id": r.get("transcript_id", ""),
                "clinsig": r.get("clinsig", ""),
                "utr_length": r.get("utr_length", np.nan),
                "utr_pos_0based": r.get("utr_pos_0based", np.nan),
                "window_start_0based": np.nan, "window_end_0based": np.nan,
                "window_len_nt": np.nan, "variant_pos_window_0based": np.nan,
                "is_full_utr": np.nan, "ref_window": "", "alt_window": "",
                "ll_ref_no_eos": np.nan, "ll_alt_no_eos": np.nan,
                "ll_ref_eos": np.nan, "ll_alt_eos": np.nan,
                "site_llr": np.nan, "delta_ll_no_eos": np.nan,
                "delta_ll_with_eos": np.nan, "site_status": "error",
                "run_status": "error", "error_reason": str(e),
            })
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(pairs)}", flush=True)

    out = pd.DataFrame(rows, columns=REQ_COLS)
    outfile = os.path.join(args.output_dir, args.output_name)
    out.to_csv(outfile, sep="\t", index=False, na_rep="NaN")
    n_ok = int((out.run_status == "ok").sum())
    n_first = int((out.site_status == "first_token_unscorable").sum())
    print(f"done: {n_ok} ok / {len(out)} total; site first-token NaN = {n_first}")
    print(f"written: {outfile}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="UTRGen 5'UTR SNV zero-shot scoring (Phase 3)")
    ap.add_argument("--pairs", required=True,
                    help="Phase 2 pair table (02_reference_variant_pairs.tsv)")
    ap.add_argument("--pretrain_ckpt", required=True, help="UTRGen pretrained Lightning checkpoint")
    ap.add_argument("--vocab_file", required=True, help="Path to vocab.txt")
    ap.add_argument("--output_dir", required=True, help="Output directory")
    ap.add_argument("--output_name", default="03_smoke_test_scores.tsv", help="Output TSV name")
    ap.add_argument("--ids_file", default=None, help="TSV whose first column lists variant_ids to score")
    ap.add_argument("--limit", type=int, default=None, help="Only score the first N variants")
    ap.add_argument("--device", default="cpu", help="Device (e.g. cpu, cuda)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (unused, kept for CLI parity)")
    ap.add_argument("--window_nt", type=int, default=255, help="Window length in nucleotides")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    print("command:", " ".join(sys.argv), flush=True)
    run(args)


if __name__ == "__main__":
    main()
