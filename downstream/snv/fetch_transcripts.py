#!/usr/bin/env python3
"""Phase 2a -- fetch RefSeq transcript GenBank flatfiles via NCBI E-utilities.

Reads the unique transcript_ids (NM_*.Y) from the Phase 1 candidate manifest,
fetches their GenBank flatfiles (VERSION / CDS feature / mRNA ORIGIN sequence)
in chunks with `efetch` and concatenates them into one `.gb` file.

Outputs (in --output_dir):
  refseq_transcripts.gb
  fetch_log.tsv

Requirements: the NCBI EDirect `efetch` executable, either on PATH or
passed via --efetch.

Usage:
  python fetch_transcripts.py \
    --manifest outputs/01_candidate_manifest.tsv \
    --output_dir reference
"""
import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Phase 2a: fetch RefSeq transcripts")
    ap.add_argument("--manifest", required=True,
                    help="Phase 1 candidate manifest (01_candidate_manifest.tsv)")
    ap.add_argument("--output_dir", default="reference", help="Output directory")
    ap.add_argument("--efetch", default="efetch",
                    help="Path to the NCBI EDirect `efetch` executable")
    ap.add_argument("--chunk", type=int, default=100, help="IDs per efetch call")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="Seconds to sleep between efetch calls")
    ap.add_argument("--timeout", type=int, default=600, help="efetch timeout (s)")
    args = ap.parse_args()

    if os.sep in args.efetch and not os.path.exists(args.efetch):
        raise SystemExit(f"efetch executable not found: {args.efetch}")
    if os.sep not in args.efetch and shutil.which(args.efetch) is None:
        raise SystemExit(f"efetch executable not found on PATH: {args.efetch}")
    efetch_cwd = os.path.dirname(os.path.abspath(args.efetch)) if os.sep in args.efetch else None

    REF = Path(args.output_dir)
    REF.mkdir(parents=True, exist_ok=True)
    OUT_GB = REF / "refseq_transcripts.gb"
    OUT_LOG = REF / "fetch_log.tsv"

    man = pd.read_csv(args.manifest, sep="\t")
    txs = sorted(man.transcript_id.unique())
    print(f"unique transcripts: {len(txs)}", flush=True)

    chunks = [txs[i:i + args.chunk] for i in range(0, len(txs), args.chunk)]
    print(f"chunks (size {args.chunk}): {len(chunks)}", flush=True)

    log_rows = []
    n_ok = 0
    with open(OUT_GB, "w") as fh:
        for ci, chunk in enumerate(chunks, 1):
            ok = False
            for attempt in range(1, 4):
                cmd = [args.efetch, "-db", "nuccore", "-id", ",".join(chunk), "-format", "gb"]
                p = subprocess.run(cmd, cwd=efetch_cwd, capture_output=True, text=True,
                                   timeout=args.timeout)
                if p.returncode == 0 and p.stdout.strip():
                    fh.write(p.stdout)
                    if not p.stdout.endswith("\n"):
                        fh.write("\n")
                    fh.flush()
                    ok = True
                    break
                print(f"  chunk {ci}/{len(chunks)} attempt {attempt} rc={p.returncode} "
                      f"err={p.stderr[:120]}", flush=True)
                time.sleep(args.sleep * attempt)
            n_ok += int(ok)
            log_rows.append({
                "chunk": ci, "n_ids": len(chunk),
                "first_id": chunk[0], "last_id": chunk[-1],
                "ok": ok, "n_attempts": attempt,
            })
            if not ok:
                print(f"  !! chunk {ci} FAILED after retries: {chunk}", flush=True)
            time.sleep(args.sleep)

    pd.DataFrame(log_rows).to_csv(OUT_LOG, sep="\t", index=False)
    print(f"\nchunks ok: {n_ok}/{len(chunks)}", flush=True)

    # count records fetched
    n_locus = 0
    if OUT_GB.exists():
        n_locus = sum(1 for line in open(OUT_GB) if line.startswith("LOCUS"))
    print(f"fetched LOCUS records: {n_locus}")
    print(f"written: {OUT_GB} ({OUT_GB.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
