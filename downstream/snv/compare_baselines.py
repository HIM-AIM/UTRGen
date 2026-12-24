#!/usr/bin/env python3
"""Phase 4 -- compare UTRGen zero-shot scores with precomputed variant-effect baselines.

All scores are oriented so that higher = more likely pathogenic (frozen convention,
independent of the clinical labels):
  - UTRGen: -site_llr, -delta_ll_no_eos (primary), -delta_ll_with_eos (auxiliary)
  - evo2_7b / evo2_40b / phyloP100way / cadd / spliceai: already risk-oriented in the
    input CSV, used as-is
  - gpnmsa: negative = pathogenic, negated for alignment (secondary subset)
  - GEMORNA / UTR-LM / mRNABERT baseline score tables are optional: if the
    corresponding TSV (03_gemorna_scores.tsv etc.) is present in --work_dir it is
    merged and evaluated, otherwise those models are skipped.

Input (in --work_dir, i.e. the Phase 1-3 outputs directory):
  01_candidate_manifest.tsv, 02_mapped_variants.tsv, 03_all_variant_scores.tsv
  [optional] 03_gemorna_scores.tsv, 03_utrlm_site_scores.tsv, 03_mrnabert_site_scores.tsv

Outputs (written to --work_dir):
  04_benchmark_metrics.tsv, 04_bootstrap_intervals.tsv, 04_benchmark_common_set.tsv,
  04_sensitivity_splice.tsv, 04_roc_pr_curves.pdf/png

Usage:
  python compare_baselines.py --work_dir outputs
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

N_BOOT = 3000
SEED = 0


def _merge_optional_score(df, work_dir, fname, src_col, out_col, negate):
    """Merge an optional baseline score table; fill with NaN when absent."""
    path = os.path.join(work_dir, fname)
    if os.path.exists(path):
        extra = pd.read_csv(path, sep="\t")[["variant_id", src_col]]
        extra = extra.rename(columns={src_col: f"__{out_col}"})
        df = df.merge(extra, on="variant_id", how="left")
        df[out_col] = -df[f"__{out_col}"] if negate else df[f"__{out_col}"]
        df = df.drop(columns=[f"__{out_col}"])
    else:
        df[out_col] = np.nan
        print(f"[info] optional baseline table not found, skipped: {fname}")
    return df


def load(work_dir):
    sc = pd.read_csv(os.path.join(work_dir, "03_all_variant_scores.tsv"), sep="\t")
    mv = pd.read_csv(os.path.join(work_dir, "02_mapped_variants.tsv"), sep="\t")
    man = pd.read_csv(os.path.join(work_dir, "01_candidate_manifest.tsv"), sep="\t")
    df = sc.merge(mv[["variant_id", "cadd", "gpnmsa", "phyloP100way", "evo2_7b",
                      "evo2_40b", "spliceai"]],
                  on="variant_id", how="left", suffixes=("", "_mv"))
    df = df.merge(man[["variant_id", "splice_proximity"]], on="variant_id", how="left")
    # risk-oriented UTRGen scores (higher = pathogenic)
    df["utrgen_site"] = -df["site_llr"]
    df["utrgen_dll"] = -df["delta_ll_no_eos"]
    df["utrgen_dll_eos"] = -df["delta_ll_with_eos"]
    # optional external baseline models (third-party weights are not shipped here)
    df = _merge_optional_score(df, work_dir, "03_gemorna_scores.tsv",
                               "delta_ll", "gemorna_dll", negate=True)
    df = _merge_optional_score(df, work_dir, "03_utrlm_site_scores.tsv",
                               "site_score", "utrlm_site", negate=True)
    df = _merge_optional_score(df, work_dir, "03_mrnabert_site_scores.tsv",
                               "site_score", "mrnabert_site", negate=True)
    for c in ["cadd", "gpnmsa", "phyloP100way", "evo2_7b", "evo2_40b", "spliceai"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gpnmsa_risk"] = -df["gpnmsa"]
    df["y"] = (df["clinsig"] == "P/LP").astype(int)
    # site key from chrom + start (robust to variant_id formatting)
    mkey = man[["variant_id", "chrom", "start"]].copy()
    mkey["site_key"] = mkey.chrom.astype(str) + ":" + mkey.start.astype(str)
    df = df.merge(mkey[["variant_id", "site_key"]], on="variant_id", how="left")
    return df


def auroc_ap(y, s):
    y = np.asarray(y); s = np.asarray(s)
    return roc_auc_score(y, s), average_precision_score(y, s)


def bootstrap_ci(y, s, n_boot=N_BOOT, seed=SEED, clusters=None):
    """Stratified bootstrap (optionally site-clustered).
    Returns (auroc_lo, auroc_hi, ap_lo, ap_hi, auroc_mean, ap_mean)."""
    y = np.asarray(y); s = np.asarray(s)
    rng = np.random.default_rng(seed)
    aurocs, aps = [], []
    if clusters is None:
        idx_pos = np.where(y == 1)[0]; idx_neg = np.where(y == 0)[0]
        for _ in range(n_boot):
            ip = rng.choice(idx_pos, len(idx_pos), replace=True)
            ine = rng.choice(idx_neg, len(idx_neg), replace=True)
            idx = np.concatenate([ip, ine])
            au, ap = auroc_ap(y[idx], s[idx])
            aurocs.append(au); aps.append(ap)
    else:
        clusters = np.asarray(clusters)
        uniq = np.unique(clusters)
        c2idx = {c: np.where(clusters == c)[0] for c in uniq}
        pos_cl = [c for c in uniq if y[c2idx[c]].max() == 1]
        neg_cl = [c for c in uniq if y[c2idx[c]].max() == 0]
        for _ in range(n_boot):
            cp = rng.choice(pos_cl, len(pos_cl), replace=True)
            cn = rng.choice(neg_cl, len(neg_cl), replace=True)
            idx = np.concatenate([c2idx[c] for c in cp] + [c2idx[c] for c in cn])
            au, ap = auroc_ap(y[idx], s[idx])
            aurocs.append(au); aps.append(ap)
    aurocs, aps = np.array(aurocs), np.array(aps)
    return (np.percentile(aurocs, 2.5), np.percentile(aurocs, 97.5),
            np.percentile(aps, 2.5), np.percentile(aps, 97.5),
            aurocs.mean(), aps.mean())


def eval_metric(df, score_col, site_cluster=False):
    sub = df[df[score_col].notna()].copy()
    y = sub.y.to_numpy(); s = sub[score_col].to_numpy()
    if len(np.unique(y)) < 2 or np.isnan(s).any():
        return None
    au, ap = auroc_ap(y, s)
    ci = bootstrap_ci(y, s, clusters=(sub.site_key.to_numpy() if site_cluster else None))
    return {"N": len(y), "N_pos": int(y.sum()), "prevalence": y.mean(),
            "AUROC": au, "AP": ap,
            "AUROC_lo": ci[0], "AUROC_hi": ci[1], "AP_lo": ci[2], "AP_hi": ci[3],
            "AUROC_boot_mean": ci[4], "AP_boot_mean": ci[5]}


def main():
    ap = argparse.ArgumentParser(description="Phase 4: benchmark UTRGen vs baselines")
    ap.add_argument("--work_dir", default="outputs",
                    help="Directory with Phase 1-3 outputs; Phase 4 outputs are written here too")
    args = ap.parse_args()
    OUT = args.work_dir

    df = load(OUT)
    print(f"loaded {len(df)} variants; P/LP={df.y.sum()}")

    # ---- comparison sets ----
    # primary: delta_ll_no_eos (all 1905); site_llr (1891, first-token NaN removed)
    sets = {
        "delta_ll_no_eos (N=1905)": ("utrgen_dll", df),
        "site_llr (N=1891, excl. first token)": ("utrgen_site", df[df.site_llr.notna()]),
        "delta_ll_with_eos (aux, N=1905)": ("utrgen_dll_eos", df),
    }
    baselines = ["evo2_7b", "evo2_40b", "phyloP100way", "cadd"]
    metrics_rows, ci_rows = [], []
    for tag, (utr_col, sub) in sets.items():
        for mcol, label in [(utr_col, "UTRGen")] + [(b, b) for b in baselines]:
            r = eval_metric(sub, mcol)
            if r is None:
                continue
            metrics_rows.append({"metric_set": tag, "model": label, **r})
            # site-cluster sensitivity (primary comparisons only)
            if mcol in (utr_col, "evo2_7b", "evo2_40b", "phyloP100way"):
                rc = eval_metric(sub, mcol, site_cluster=True)
                ci_rows.append({"metric_set": tag, "model": label,
                                "bootstrap": "variant-level",
                                "AUROC_lo": r["AUROC_lo"], "AUROC_hi": r["AUROC_hi"],
                                "AP_lo": r["AP_lo"], "AP_hi": r["AP_hi"]})
                if rc is not None:
                    ci_rows.append({"metric_set": tag, "model": label,
                                    "bootstrap": "site-cluster",
                                    "AUROC_lo": rc["AUROC_lo"], "AUROC_hi": rc["AUROC_hi"],
                                    "AP_lo": rc["AP_lo"], "AP_hi": rc["AP_hi"]})

    # GPN-MSA secondary subset
    g = df[df.gpnmsa_risk.notna()].copy()
    r = eval_metric(g, "gpnmsa_risk")
    if r is not None:
        metrics_rows.append({"metric_set": f"gpnmsa secondary (N={len(g)})", "model": "gpnmsa", **r})
    for utr_col in ("utrgen_dll", "utrgen_site"):
        rr = eval_metric(g, utr_col)
        if rr is not None:
            metrics_rows.append({"metric_set": f"gpnmsa secondary (N={len(g)})",
                                 "model": "UTRGen_" + utr_col, **rr})

    # GEMORNA 3-mer dLL (only when the optional GEMORNA score table is present)
    gem_ok = df[df.gemorna_dll.notna()].copy()
    if len(gem_ok):
        for mcol, label in [("utrgen_dll", "UTRGen"), ("gemorna_dll", "GEMORNA"),
                            ("evo2_7b", "evo2_7b"), ("evo2_40b", "evo2_40b"),
                            ("phyloP100way", "phyloP100way"), ("cadd", "cadd")]:
            r = eval_metric(gem_ok, mcol)
            if r is not None:
                metrics_rows.append({"metric_set": f"delta_ll (GEMORNA scoreable N={len(gem_ok)})",
                                     "model": label, **r})

    # single-site score comparison (UTRGen site_llr + optional masked-site baselines)
    site_ok = df[df.utrgen_site.notna()].copy()
    for mcol, label in [("utrgen_site", "UTRGen site_llr"),
                        ("utrlm_site", "UTR-LM masked"),
                        ("mrnabert_site", "mRNABERT masked"),
                        ("evo2_7b", "evo2_7b"), ("evo2_40b", "evo2_40b"),
                        ("phyloP100way", "phyloP100way"), ("cadd", "cadd")]:
        r = eval_metric(site_ok, mcol)
        if r is not None:
            metrics_rows.append({"metric_set": f"site score (N={len(site_ok)})",
                                 "model": label, **r})

    mdf = pd.DataFrame(metrics_rows)
    mdf.to_csv(os.path.join(OUT, "04_benchmark_metrics.tsv"), sep="\t", index=False)
    cdf = pd.DataFrame(ci_rows)
    cdf.to_csv(os.path.join(OUT, "04_bootstrap_intervals.tsv"), sep="\t", index=False)

    # ---- common set output (primary delta set) ----
    common = df[["variant_id", "clinsig", "site_key", "utrgen_dll", "utrgen_site",
                 "utrgen_dll_eos", "gemorna_dll", "utrlm_site", "mrnabert_site",
                 "evo2_7b", "evo2_40b", "phyloP100way",
                 "cadd", "gpnmsa_risk", "spliceai", "splice_proximity"]].copy()
    common.to_csv(os.path.join(OUT, "04_benchmark_common_set.tsv"), sep="\t", index=False)

    # ---- sensitivity: exclude splice-proximal variants ----
    near = df.splice_proximity.isin(["exonic_near_donor_site", "exonic_near_acceptor"])
    sub_far = df[~near].copy()
    sens_rows = []
    for mcol in ["utrgen_dll", "evo2_7b", "evo2_40b", "phyloP100way", "cadd"]:
        r = eval_metric(sub_far, mcol)
        if r is not None:
            sens_rows.append({"model": mcol, "subset": f"exclude splice-proximal (N={len(sub_far)})", **r})
    r = eval_metric(sub_far, "utrgen_site")
    if r is not None:
        sens_rows.append({"model": "utrgen_site",
                          "subset": f"exclude splice-proximal site (N={len(sub_far[sub_far.site_llr.notna()])})",
                          **r})
    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT, "04_sensitivity_splice.tsv"), sep="\t", index=False)

    # ---- print summary ----
    print("\n=== Main comparison (AUROC / AP, higher = pathogenic) ===")
    for _, r in mdf.iterrows():
        print(f"{r.metric_set:38s} {r.model:18s} N={r.N:5.0f} pos={r.N_pos:3.0f} "
              f"AUROC={r.AUROC:.3f} [{r.AUROC_lo:.3f},{r.AUROC_hi:.3f}] AP={r.AP:.3f}")

    # ---- figures ----
    plot_curves(df, OUT)


def plot_curves(df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = df[df.utrgen_dll.notna()]
    models = [("utrgen_dll", "UTRGen (dLL no-EOS)", "#4C78A8"),
              ("evo2_7b", "Evo 2 7B", "#E07B39"),
              ("evo2_40b", "Evo 2 40B", "#D05A2E"),
              ("phyloP100way", "phyloP100way", "#58A995"),
              ("cadd", "CADD", "#7A73B5")]
    y = sub.y.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for m, lab, c in models:
        s = sub[m].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=c, lw=1.8, label=f"{lab} (AUC={roc_auc_score(y,s):.3f})")
        prec, rec, _ = precision_recall_curve(y, s)
        axes[1].plot(rec, prec, color=c, lw=1.8, label=f"{lab} (AP={average_precision_score(y,s):.3f})")
    for ax, t, xl, yl in [(axes[0], "ROC (P/LP vs B/LB)", "FPR", "TPR"),
                          (axes[1], "Precision-Recall", "Recall", "Precision")]:
        ax.set_title(t); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.plot([0, 1], [0, 1] if xl == "FPR" else [y.mean(), y.mean()], "k--", lw=0.8, alpha=0.5)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("5'UTR SNV zero-shot variant prioritization (N=1905, P/LP=35)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"04_roc_pr_curves.{ext}"), dpi=200, bbox_inches="tight")
    print("saved 04_roc_pr_curves.pdf/png")


if __name__ == "__main__":
    main()
