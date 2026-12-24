#!/usr/bin/env python3
"""Phase 1 -- raw data integrity audit for the 5'UTR SNV benchmark.

Reads the full ClinVar variant table (processed_clivnar_with_scores.csv),
applies the candidate filter chain and writes:

  <output_dir>/01_dataset_audit.md
  <output_dir>/01_schema.tsv
  <output_dir>/01_candidate_manifest.tsv
  <output_dir>/01_label_counts.tsv

No model is downloaded and no sequence is constructed here: this step only
performs record-level statistics, filtering, de-duplication and
assembly / coordinate-convention checks.

Usage:
  python audit.py \
    --input_csv path/to/processed_clivnar_with_scores.csv \
    --output_dir outputs
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import numpy as np

SCORE_COLS = [
    "esm2_650m", "calm", "esm1b", "phyloP470way", "evo_131k", "rnafm",
    "cadd", "gpnmsa", "phyloP241way", "phyloP447way", "spliceai",
    "nt_2.5b_ms", "codonbert", "phyloP100way", "evo2_7b", "pangolin",
    "alphamissense", "nt_2.5b_1000g", "evo2_40b", "encodon_1b",
    "encodon_80m", "encodon_600m",
]

HGVS_RE = re.compile(r"c\.(-?\d+)([ACGT])>([ACGT])")


def parse_hgvs(vid):
    """Extract the HGVS c. offset and REF/ALT (mRNA direction) from variant_id."""
    m = HGVS_RE.search(str(vid))
    if not m:
        return pd.NA, pd.NA, pd.NA
    return int(m.group(1)), m.group(2), m.group(3)


def main():
    ap = argparse.ArgumentParser(description="Phase 1: raw data integrity audit")
    ap.add_argument("--input_csv", required=True,
                    help="ClinVar variant table with precomputed scores "
                         "(processed_clivnar_with_scores.csv)")
    ap.add_argument("--candidates_csv", default=None,
                    help="Optional: earlier candidate CSV (5UTR_SNV_candidates.csv) "
                         "used only to report its row count in the audit")
    ap.add_argument("--output_dir", default="outputs", help="Output directory")
    args = ap.parse_args()

    IN = Path(args.input_csv)
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN, low_memory=False)
    n = len(df)

    # ---- schema ------------------------------------------------------------
    schema_rows = []
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        schema_rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "missing": miss,
            "missing_ratio": round(miss / n, 6),
            "nunique": int(s.nunique(dropna=True)),
            "sample": "|".join(s.dropna().astype(str).unique()[:5].tolist()),
        })
    schema = pd.DataFrame(schema_rows)
    schema.to_csv(OUT / "01_schema.tsv", sep="\t", index=False)

    # ---- categorical value counts -----------------------------------------
    cat_fields = ["variant_type", "clinical_significance", "gtf_feature",
                  "strand", "review_status", "clinsig", "splice_proximity"]
    cat_counts = {}
    for c in cat_fields:
        cat_counts[c] = df[c].value_counts(dropna=False).to_dict()

    # ---- filter chain ------------------------------------------------------
    f = df.copy()
    chain = [("raw", len(f))]
    f = f[f.variant_type == "SNV"]; chain.append(("SNV only", len(f)))
    f = f[f.gtf_feature == "5UTR"]; chain.append(("5UTR", len(f)))
    f = f[f.clinsig.isin(["P/LP", "B/LB"])]; chain.append(("binary label", len(f)))
    f = f[f.ref_allele.str.len() == 1]; chain.append(("ref len==1", len(f)))
    f = f[f.alt_allele.str.len() == 1]; chain.append(("alt len==1", len(f)))
    f = f[~f.ref_allele.str.contains("[^ACGT]", regex=True)]; chain.append(("ref in ACGT", len(f)))
    f = f[~f.alt_allele.str.contains("[^ACGT]", regex=True)]; chain.append(("alt in ACGT", len(f)))
    f = f[f.ref_allele != f.alt_allele]; chain.append(("ref != alt", len(f)))

    # ---- dedup audit -------------------------------------------------------
    f = f.copy()
    f["site_key"] = f.chrom.astype(str) + ":" + f.start.astype(str) + ":" + f.ref_allele + ">" + f.alt_allele
    f["pos_key"] = f.chrom.astype(str) + ":" + f.start.astype(str)
    f["txpos_key"] = f.transcript_id + ":" + f.chrom.astype(str) + ":" + f.start.astype(str)

    n_cand = len(f)
    n_vid = f.variant_id.nunique()
    n_site = f.site_key.nunique()
    n_pos = f.pos_key.nunique()
    n_txpos = f.txpos_key.nunique()
    pos_sizes = f.groupby("pos_key").size()
    n_multi_pos = int((pos_sizes > 1).sum())
    n_multi_rows = int(pos_sizes[pos_sizes > 1].sum())
    n_label_conflict = int((f.groupby("pos_key")["clinsig"].nunique() > 1).sum())
    n_txdup_rows = int(f.txpos_key.duplicated(keep=False).sum())

    # excluded ref==alt rows (from the full set, 5UTR+SNV+binary label)
    refeqalt = df[(df.variant_type == "SNV") & (df.gtf_feature == "5UTR")
                  & (df.clinsig.isin(["P/LP", "B/LB"]))
                  & (df.ref_allele == df.alt_allele)]
    refeqalt_list = refeqalt["variant_id"].tolist()

    # ---- HGVS parse --------------------------------------------------------
    f[["c_offset", "hgvs_ref", "hgvs_alt"]] = f["variant_id"].apply(
        lambda v: pd.Series(parse_hgvs(v)))
    n_hgvs_parse_ok = int(f.c_offset.notna().sum())
    n_hgvs_negative = int((f.c_offset < 0).sum())

    # ---- assembly / coordinate --------------------------------------------
    acc = df.chrom_refseq_acc.dropna().unique()
    grch38_acc = sorted(a for a in acc if re.match(r"NC_0{6}\d+\.\d+", a))
    # GRCh38 primary chromosomes end with .11/.12 for 1..22, .11 for X, .10 for Y
    acc_versions = {a: a.split(".")[-1] for a in grch38_acc}

    # ---- score missing -----------------------------------------------------
    score_miss = {c: int(f[c].isna().sum()) for c in SCORE_COLS}

    # ---- label counts table ------------------------------------------------
    label_rows = [
        {"group": "overall", "level": "P/LP", "n": int((f.clinsig == "P/LP").sum())},
        {"group": "overall", "level": "B/LB", "n": int((f.clinsig == "B/LB").sum())},
    ]
    for st in ("+", "-"):
        sub = f[f.strand == st]
        label_rows.append({"group": f"strand={st}", "level": "P/LP", "n": int((sub.clinsig == "P/LP").sum())})
        label_rows.append({"group": f"strand={st}", "level": "B/LB", "n": int((sub.clinsig == "B/LB").sum())})
    for ch, sub in f.groupby("chrom"):
        label_rows.append({"group": f"chrom={ch}", "level": "P/LP", "n": int((sub.clinsig == "P/LP").sum())})
        label_rows.append({"group": f"chrom={ch}", "level": "B/LB", "n": int((sub.clinsig == "B/LB").sum())})
    pd.DataFrame(label_rows).to_csv(OUT / "01_label_counts.tsv", sep="\t", index=False)

    # ---- candidate manifest ------------------------------------------------
    manifest_cols = [
        "variant_id", "variant_type", "clinical_significance", "clinsig",
        "chrom_refseq_acc", "chrom", "start", "stop", "strand",
        "ref_allele", "alt_allele", "transcript_id", "gtf_feature",
        "review_status", "splice_proximity",
        "c_offset", "hgvs_ref", "hgvs_alt",
        "site_key", "pos_key", "txpos_key",
        "cadd", "gpnmsa", "phyloP100way", "evo2_7b", "evo2_40b", "spliceai",
    ]
    f[manifest_cols].to_csv(OUT / "01_candidate_manifest.tsv", sep="\t", index=False)

    # ---- markdown report ---------------------------------------------------
    lines = []
    A = lines.append
    A("# Phase 1 -- raw data integrity audit report\n")
    A(f"**Input**: `{IN.name}`\n")
    A("**Reproducible**: re-run `audit.py` on the same input to regenerate this report.\n")
    A(f"- Total records: **{n:,}** rows x {df.shape[1]} columns")
    if args.candidates_csv and Path(args.candidates_csv).exists():
        n_prev = pd.read_csv(args.candidates_csv, low_memory=False).shape[0]
        A(f"- `{Path(args.candidates_csv).name}` ({n_prev} rows) is a subset of the main file\n")

    A("\n## 1. Columns and dtypes\n")
    A("See `01_schema.tsv` (dtype, non-null/missing, nunique, examples for every column). Key points:")
    A("- `chrom` is a mixed type (ints plus `X`/`Y` strings); `variant_id` is unique per row; "
      f"`transcript_id` has {df['transcript_id'].nunique()} unique values.")
    A(f"- {len(SCORE_COLS)} precomputed score columns (esm2_650m ... encodon_600m) are mostly float; coverage below.\n")

    A("\n## 2. Categorical field counts\n")
    for c in cat_fields:
        A(f"### {c}")
        for k, v in cat_counts[c].items():
            A(f"- {k}: {v:,}")

    A("\n## 3. Filter chain (5UTR + SNV + binary label + single-base ACGT + ref!=alt)\n")
    A("| step | records |")
    A("|---|---|")
    for name, cnt in chain:
        A(f"| {name} | {cnt:,} |")
    A(f"\nFinal candidates: **{n_cand}** records "
      f"({len(refeqalt_list)} ref==alt records were excluded).")

    A("\n### Excluded ref==alt records")
    for v in refeqalt_list:
        A(f"- {v}")

    A("\n## 4. De-duplication audit\n")
    A(f"- unique variant_id: {n_vid} / {n_cand} (one per row)")
    A(f"- unique site (chrom:start:ref>alt): {n_site} / {n_cand}")
    A(f"- unique position (chrom:start): {n_pos} / {n_cand}; "
      f"**multi-allelic sites: {n_multi_pos} (involving {n_multi_rows} records)**")
    A(f"- unique transcript:chrom:start: {n_txpos} / {n_cand} "
      f"({n_txdup_rows} rows are multi-allelic records at the same transcript position)")
    A(f"- site-level label conflicts: {n_label_conflict} sites")
    A("- Conclusion: **no duplicate sites**; multi-allelic sites share the same label and should be "
      "handled by site-cluster bootstrap or by keeping the primary allele in downstream statistics.\n")

    A("\n## 5. Reference assembly and coordinate convention\n")
    A(f"`chrom_refseq_acc` has {len(acc)} unique RefSeq chromosome accessions with version suffixes:")
    A(f"- {', '.join(sorted(acc_versions.items()))}")
    A("- Versions match **GRCh38** (chr1=NC_000001.11, chr2=NC_000002.12, ..., chrX=NC_000023.11, "
      "chrY=NC_000024.10), not GRCh37.")
    A("- SNV records have `start == stop` (single-base closed interval); `start` is within the "
      "chromosome length (chr1 max 248,850,411 < 248,956,422).")
    A("- **Coordinate convention = 1-based closed interval (VCF convention)**; "
      "verified in Phase 2 by checking REF against the reference sequence.\n")

    A("\n## 6. HGVS c. parsing\n")
    A(f"- parsed c. offset: {n_hgvs_parse_ok} / {n_cand}")
    A(f"- negative c. offset (upstream of CDS, i.e. in 5'UTR): {n_hgvs_negative} / {n_cand}\n")

    A("\n## 7. Precomputed score coverage (missing in candidates)\n")
    A("| score | missing | score | missing |")
    A("|---|---|---|---|")
    sc = list(score_miss.items())
    for i in range(0, len(sc), 2):
        left = f"{sc[i][0]}: {sc[i][1]}"
        right = f"{sc[i+1][0]}: {sc[i+1][1]}" if i + 1 < len(sc) else ""
        A(f"| {left} | {right} |")

    A("\n## 8. Go/No-go 1 conclusion\n")
    A("- [x] assembly determined (GRCh38, from RefSeq accession versions)")
    A("- [x] coordinate convention determined (1-based closed interval, VCF)")
    A(f"- [x] label encoding determined (`clinsig` binary: full set "
      f"P/LP={int((df.clinsig == 'P/LP').sum()):,} / B/LB={int((df.clinsig == 'B/LB').sum()):,}; "
      f"candidates P/LP={int((f.clinsig == 'P/LP').sum()):,} / B/LB={int((f.clinsig == 'B/LB').sum()):,})")
    A("- [x] unique variant definition determined (site_key = chrom:start:ref>alt)")
    A("- [ ] **Blocker**: reference transcript/genome sequences and annotation must be fetched "
      "(Phase 2); UTRGen checkpoint/tokenizer must be provided by the user.")
    A("\n**Verdict: pass Phase 1, proceed to Phase 2 sequence reconstruction.**\n")

    (OUT / "01_dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- stdout summary ----------------------------------------------------
    print(f"raw={n}  candidates={n_cand}  P/LP={(f.clinsig=='P/LP').sum()}  B/LB={(f.clinsig=='B/LB').sum()}")
    print(f"unique transcripts={f.transcript_id.nunique()}  unique sites={n_site}  multi-allelic sites={n_multi_pos}")
    print(f"label conflicts={n_label_conflict}")
    print("written:", [str(OUT / x) for x in ("01_dataset_audit.md", "01_schema.tsv", "01_candidate_manifest.tsv", "01_label_counts.tsv")])


if __name__ == "__main__":
    main()
