#!/usr/bin/env python3
"""Gate 3.0 -- checkpoint loading audit (weight alignment, strict load, determinism, dtype).

Usage:
  python audit_checkpoint.py --pretrain_ckpt path/to/pretrained.ckpt
"""
import argparse

import torch
from transformers import GPT2Config, GPT2LMHeadModel


def main():
    ap = argparse.ArgumentParser(description="Gate 3.0: checkpoint loading audit")
    ap.add_argument("--pretrain_ckpt", required=True, help="UTRGen pretrained Lightning checkpoint")
    args = ap.parse_args()

    print("loading checkpoint ...", flush=True)
    ck = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    print("epoch:", ck.get("epoch"), "global_step:", ck.get("global_step"),
          "pl:", ck.get("pytorch-lightning_version"), flush=True)

    cleaned = {k[len("model."):] if k.startswith("model.") else k: v
               for k, v in sd.items()}
    n_params = sum(v.numel() for v in cleaned.values())
    dtypes = sorted({str(v.dtype) for v in cleaned.values()})
    print(f"cleaned tensors={len(cleaned)} params={n_params} dtypes={dtypes}",
          flush=True)

    tied = torch.equal(cleaned["transformer.wte.weight"],
                       cleaned["lm_head.weight"])
    print("wte == lm_head (weight tied):", tied, flush=True)

    config = GPT2Config(vocab_size=9, n_positions=256, n_ctx=256, n_embd=384,
                        n_layer=8, n_head=16, bos_token_id=None,
                        eos_token_id=3, pad_token_id=0)
    model = GPT2LMHeadModel(config)
    model.eval()
    n_model = sum(pp.numel() for pp in model.parameters())
    print("model params:", n_model, flush=True)

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print("MISSING:", missing if missing else "NONE", flush=True)
    print("UNEXPECTED:", unexpected if unexpected else "NONE", flush=True)

    torch.manual_seed(0)
    ids = torch.tensor([[5, 6, 7, 8, 3]])  # A T C G SEP
    with torch.inference_mode():
        l1 = model(input_ids=ids).logits
        l2 = model(input_ids=ids).logits
    print("logits shape:", tuple(l1.shape), flush=True)
    print("deterministic:", bool(torch.equal(l1, l2)),
          "finite:", bool(torch.isfinite(l1).all().item()), flush=True)
    print("logits[0,0,:] (pos0 -> predicts token1):",
          [round(float(x), 4) for x in l1[0, 0, :].tolist()], flush=True)
    print("AUDIT_OK" if (not missing and not unexpected and tied) else "AUDIT_HAS_NOTES",
          flush=True)


if __name__ == "__main__":
    main()
