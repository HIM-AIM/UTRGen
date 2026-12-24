#!/usr/bin/env python3
"""Gate 3.1 -- scoring-alignment unit tests (loads the real checkpoint, PASS/FAIL per item).

Usage:
  python test_scoring_alignment.py \
    --pretrain_ckpt path/to/pretrained.ckpt \
    --vocab_file ../../vocab.txt
"""
import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import score_utrgen_zeroshot as S  # noqa: E402


def manual_ll(seq, char2id, model, device):
    """Manual token-by-token next-token log-prob (O(N^2), for tests only)."""
    ids = S.encode(seq, char2id) + [S.SEP_ID]
    nt = eos = 0.0
    for i in range(1, len(ids)):
        prefix = torch.tensor([ids[:i]], device=device)
        with torch.inference_mode():
            logits = model(input_ids=prefix).logits
        lp = float(logits[0, -1, :].log_softmax(-1)[ids[i]])
        if ids[i] == S.SEP_ID:
            eos += lp
        else:
            nt += lp
    return nt, eos


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def main():
    ap = argparse.ArgumentParser(description="Gate 3.1: scoring alignment unit tests")
    ap.add_argument("--pretrain_ckpt", required=True, help="UTRGen pretrained Lightning checkpoint")
    ap.add_argument("--vocab_file", required=True, help="Path to vocab.txt")
    args = ap.parse_args()

    device = "cpu"
    model, vocab = S.load_model(args.pretrain_ckpt, args.vocab_file, device)
    char2id = {k: v for k, v in vocab.items() if k in ("A", "T", "C", "G", "U")}
    char2id["U"] = char2id["T"]
    results = []

    # T1: window rule
    r = S.window_sequence("A" * 300, 150, 255)
    results.append(check("T1a short<=255 full", S.window_sequence("A" * 100, 30, 255)[4] is True))
    results.append(check("T1b long center", r == ("A" * 255, 23, 278, 127, False), str(r)))
    r5 = S.window_sequence("A" * 300, 5, 255)      # near 5' end
    results.append(check("T1c long 5prime", r5[0:5] == ("A" * 255, 0, 255, 5, False), str(r5)))
    r3 = S.window_sequence("A" * 300, 299, 255)    # near 3' end
    results.append(check("T1d long 3prime", r3[0:5] == ("A" * 255, 45, 300, 254, False), str(r3)))

    # T2: encode illegal characters and U->T
    try:
        S.encode("ACGTU", char2id)
        enc_ok = True
    except ValueError:
        enc_ok = False
    results.append(check("T2a encode ACGTU ok", enc_ok))
    try:
        S.encode("ACGN", char2id)
        ill_ok = False
    except ValueError:
        ill_ok = True
    results.append(check("T2b encode illegal raises", ill_ok))

    # T3: REF==ALT control -> delta=0
    seq = "GATCGATCGGATCGATGCTAGCTAGC"
    ids = S.encode(seq, char2id) + [S.SEP_ID]
    b, m = S.pad_batch([ids, ids])
    ll_nt, ll_eos = S.score_batch(model, b, m, device)
    results.append(check("T3a ref==alt delta_no_eos=0",
                         abs(float(ll_nt[1]) - float(ll_nt[0])) < 1e-5))
    results.append(check("T3b ref==alt delta_with_eos=0",
                         abs((float(ll_nt[1]) + float(ll_eos[1])) -
                             (float(ll_nt[0]) + float(ll_eos[0]))) < 1e-5))

    # T4: manual loop vs vectorized (tolerance 1e-5)
    m_nt, m_eos = manual_ll(seq, char2id, model, device)
    results.append(check("T4a manual==vec ll_nt", abs(m_nt - float(ll_nt[0])) < 1e-5,
                         f"{m_nt:.6f} vs {float(ll_nt[0]):.6f}"))
    results.append(check("T4b manual==vec ll_eos", abs(m_eos - float(ll_eos[0])) < 1e-5,
                         f"{m_eos:.6f} vs {float(ll_eos[0]):.6f}"))

    # T5: site_llr p==0 -> NaN + first_token_unscorable (real scoring path)
    sc0 = S.score_pair(model, char2id, "ACGTACGTACGTACGT", "CCGTACGTACGTACGT",
                       0, 255, device)
    results.append(check("T5a site_llr p0 is NaN", bool(np.isnan(sc0["site_llr"])),
                         f"site_llr={sc0['site_llr']}"))
    results.append(check("T5b site_status first_token_unscorable",
                         sc0["site_status"] == "first_token_unscorable"))
    results.append(check("T5c window delta still finite",
                         bool(np.isfinite(sc0["delta_ll_no_eos"])) and
                         bool(np.isfinite(sc0["delta_ll_with_eos"])),
                         f"delta_no_eos={sc0['delta_ll_no_eos']}"))

    # T6: site_llr p>=1 matches manual
    p = 5
    ref_ids = torch.tensor([ids], device=device)
    ref_alt = list(seq)
    alt_ch = "A" if ref_alt[p] != "A" else "C"
    alt_seq = seq[:p] + alt_ch + seq[p + 1:]
    logp_p = S.score_site_llr(model, ref_ids, p)
    ref_id, alt_id = char2id[seq[p]], char2id[alt_ch]
    site = float(logp_p[0, alt_id] - logp_p[0, ref_id])
    # manual: prefix=seq[:p] next-position probability
    pref = torch.tensor([S.encode(seq[:p], char2id)], device=device)
    with torch.inference_mode():
        lp = model(input_ids=pref).logits[0, -1, :].log_softmax(-1)
    site_man = float(lp[alt_id] - lp[ref_id])
    results.append(check("T6 site_llr p>=1 == manual", abs(site - site_man) < 1e-5,
                         f"{site:.6f} vs {site_man:.6f}"))

    # T7: single SNV Hamming=1
    results.append(check("T7 single SNV hamming=1",
                         sum(a != b for a, b in zip(seq, alt_seq)) == 1))

    # T8: deterministic repeat
    b2, m2 = S.pad_batch([ids, ids])
    ll_nt2, _ = S.score_batch(model, b2, m2, device)
    results.append(check("T8 deterministic", bool(torch.allclose(ll_nt, ll_nt2))))

    # T9: NaN/Inf check
    n_nan = int(torch.isnan(ll_nt).sum()) + int(torch.isinf(ll_nt).sum())
    results.append(check("T9 finite ll_nt", n_nan == 0, f"nan/inf={n_nan}"))

    n_pass = sum(results)
    print(f"\n===== {n_pass}/{len(results)} PASS =====")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
