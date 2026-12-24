# UTRGen 5'UTR SNV variant-effect benchmark

Zero-shot evaluation of the pre-trained UTRGen model on ClinVar 5'UTR single-nucleotide
variants. See the top-level `README.md` (section "SNV Task") for full usage and parameters.

## Scripts

| # | Script | Stage | Role |
|---|--------|-------|------|
| 1 | `audit.py` | Phase 1 — data audit | Reads the ClinVar table (`processed_clivnar_with_scores.csv`), applies the filter chain (SNV + 5'UTR + binary `clinsig` P/LP vs. B/LB + single-base ACGT + ref != alt), audits de-duplication / multi-allelic sites / label conflicts / assembly (GRCh38) / coordinate convention / HGVS parsing; writes `01_candidate_manifest.tsv` (1,905 candidates with precomputed baseline score columns), `01_schema.tsv`, `01_label_counts.tsv` and `01_dataset_audit.md`. |
| 2 | `fetch_transcripts.py` | Phase 2a — reference sequences | Takes the 1,234 unique RefSeq transcript IDs from the candidate manifest and downloads their GenBank flatfiles (mature mRNA sequence + CDS feature) in chunks via NCBI EDirect `efetch`; writes `reference/refseq_transcripts.gb` and `fetch_log.tsv` (`--efetch` points to the `efetch` executable). |
| 3 | `reconstruct_utr.py` | Phase 2b/2c — mature 5'UTR reconstruction | Cuts the mature 5'UTR at the GenBank CDS start (`5'UTR = mRNA[:cds_start]`), maps HGVS `c.-N` offsets to the 0-based UTR position, verifies the REF allele with strand handling (reverse complement on the minus strand) and builds same-length Hamming-1 REF/ALT pairs; writes `02_reference_variant_pairs.tsv`, `02_ref.fa`, `02_alt.fa`, `02_mapped_variants.tsv` and `02_reconstruction_qc.md` (1,905/1,905 pass). |
| 4 | `audit_checkpoint.py` | Gate 3.0 — checkpoint audit | Pre-scoring self-check of the model weights: strips the `model.` prefix from `state_dict`, reports parameter count / dtype, checks weight tying (wte == lm_head), strict loading with no missing/unexpected keys, and deterministic repeated forward passes; prints `AUDIT_OK` before official scoring. |
| 5 | `test_scoring_alignment.py` | Gate 3.1 — scoring unit tests | 15 checks that the scoring implementation is correct: window rule (<= 255 full length; > 255 variant-centered 255 nt), U->T encoding and illegal-character errors, delta = 0 when REF == ALT, vectorized vs. manual token-by-token log-probability, `site_llr` NaN at p = 0, p >= 1 matches manual, single-SNV Hamming = 1, determinism, no NaN/Inf. |
| 6 | `score_utrgen_zeroshot.py` | Phase 3 — zero-shot scoring (main) | Loads the original pre-trained UTRGen weights (`strict=True`, `eval()`, `inference_mode`; no training, no labels) and computes `ll_nt` / `ll_eos` on "255 nt window + EOS (`[SEP]` = 3, no `[CLS]`)" input: outputs `delta_ll_no_eos`, `delta_ll_with_eos` and the single-base `site_llr` (from `logits[p-1]`, NaN at the first token); writes `03_all_variant_scores.tsv`. `--ids_file` / `--limit` run a subset. |
| 7 | `compare_baselines.py` | Phase 4 — statistics | Orients all scores so that higher = more pathogenic (UTRGen scores are negated), compares UTRGen with the precomputed baselines in the input table (Evo 2 7B/40B, phyloP100way, CADD, GPN-MSA) on the same subsets: AUROC / AP with 3000-resample stratified bootstrap 95% CIs (variant-level and site-cluster), GPN-MSA subset, splice-proximal sensitivity analysis, and ROC/PR curves; writes `04_benchmark_metrics.tsv`, `04_bootstrap_intervals.tsv`, `04_sensitivity_splice.tsv` and `04_roc_pr_curves.pdf/png` (GEMORNA / UTR-LM / mRNABERT score tables are optional inputs). |

## Data flow

```
processed_clivnar_with_scores.csv
  -> audit.py                                  (Phase 1: 01_* manifest)
  -> fetch_transcripts.py + reconstruct_utr.py (Phase 2: 02_* REF/ALT pairs)
  -> audit_checkpoint.py, test_scoring_alignment.py   (Gates 3.0 / 3.1: PASS/FAIL checks, no data)
  -> score_utrgen_zeroshot.py                  (Phase 3: 03_all_variant_scores.tsv)
  -> compare_baselines.py                      (Phase 4: 04_* metrics and figures)
```
