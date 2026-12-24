# UTRGen

UTRGen is a unified framework for full-spectrum design of mRNA 5' UTRs based on the GPT-2 architecture. It integrates sequence generation, multi-property prediction, and function-guided optimization within a single system.

## Installation

Installation typically takes approximately **30 minutes** on a standard Linux workstation with a stable internet connection.

```bash
conda create -n utrgen python=3.10
conda activate utrgen
pip install -r requirements.txt
```

## Project Structure

```
utrgen_release/
├── pretrain/           # Stage I: Autoregressive pre-training
├── downstream/         # Stage II: Downstream task fine-tuning
│   ├── te_el/          #   TE and EL prediction (10-fold CV)
│   ├── mrl/            #   MRL prediction (ranking split)
│   ├── ires/           #   IRES classification (10-fold CV)
│   ├── rbp/            #   RBP binding / motif recognition (fine-tune & linear probe)
│   └── snv/            #   Zero-shot 5'UTR SNV variant-effect benchmark
├── rl/                 # Stage III: Reinforcement learning (GRPO)
├── generate/           # Sequence generation
├── ckpts/              # Model checkpoints (download separately)
└── data/               # Data directory (download separately)
```

Each module is self-contained. `cd` into any module directory and run the scripts directly.

## Usage

### 1. Pre-training

Pre-trains a GPT-2 model on large-scale 5' UTR sequences using next-token prediction. The model learns nucleotide-level sequence patterns and long-range dependencies, providing a general-purpose backbone for downstream tasks. Training uses AdamW optimizer with cosine annealing learning rate schedule.

```bash
cd pretrain
python pretrain.py \
  --vocab_file ../vocab.txt \
  --train_files ../data/pretrain/utr5_train_nr_0.8_c0.8.fasta \
  --test_files ../data/pretrain/utr5_val_nr_0.8_c0.8.fasta \
  --n_embd 384 --n_layer 8 --n_head 16 --n_ctx 256 \
  --batch_size 512 --lr 3e-3 --epoch 100 --n_gpu 2
```

| Key Parameters | Description |
|----------------|-------------|
| `--vocab_file` | Path to `vocab.txt` (required) |
| `--train_files` / `--test_files` | Training/validation FASTA files (required) |
| `--n_embd` / `--n_layer` / `--n_head` | Model architecture (default: 384/8/16) |
| `--n_ctx` | Max sequence length (default: 256) |
| `--batch_size` / `--lr` / `--epoch` | Training hyperparameters |
| `--n_gpu` | Number of GPUs (default: 1) |
| `--checkpoint_dir` | Output directory for checkpoints |
| `--resume_from_checkpoint` | Resume training from a checkpoint |

**Expected Output:**

```
checkpoints_pretrain/
├── UTRGen-8layer-16head-384embd-length256-...ckpt   # best (by val_loss)
└── last.ckpt                                         # latest
```

**Reference Runtime:** ~12 days on 2× NVIDIA A100 GPUs.

### 2. Downstream Fine-tuning

Attaches lightweight prediction heads (1D-CNN or MLP) to the pre-trained backbone and fine-tunes on downstream tasks with Huber loss. All scripts support loading pre-trained weights and optional encoder freezing.

**Reference Runtime:** ~0.5–2 hours per fold on a single NVIDIA A40 or A100 GPU (varies by dataset size).

#### TE/EL Tasks

Predicts Translation Efficiency (TE) or Expression Level (EL) from endogenous 5' UTR sequences. Uses 10-fold cross-validation to evaluate performance across multiple cell lines (HEK, Muscle, PC3). The `--label_column` parameter selects the target: `te_log` for TE, `rnaseq_log` for EL.

```bash
cd downstream/te_el
python downstream_10fold_cv_train.py \
  --data_path ../../data/te_el/HEK_sequence.csv \
  --label_column te_log --data_column utr \
  --vocab_file ../../vocab.txt \
  --pretrain_ckpt path/to/pretrained.ckpt \
  --batch_size 64 --epochs 200 --lr 2e-4
```

| Key Parameters | Description |
|----------------|-------------|
| `--data_path` | CSV file with sequences and labels (required) |
| `--label_column` | `te_log` for TE, `rnaseq_log` for EL (required) |
| `--data_column` | Sequence column name, e.g. `utr` (required) |
| `--pretrain_ckpt` | Pre-trained checkpoint path |
| `--regressor` | Head type: 1=CNN, 2=ResNet, 3=MLP (default: 1) |
| `--n_splits` | Number of CV folds (default: 10) |

**Expected Output:**

```
checkpoints_downstream/
├── HEK_sequence_te_log_utr_...csv          # per-fold metrics with mean ± std
└── HEK_sequence_te_log_utr__epoch=200_bs=64_lr=0.0002_regressor=1_unfreeze_gpu/
    └── fold_0..9/
        └── gpt2-reg-*.ckpt                 # best checkpoint per fold
```

#### MRL Task

Predicts Mean Ribosome Load (MRL) from synthetic 5' UTR libraries. Uses separate train/test CSV files (ranking-based split) rather than cross-validation. Supports multiple GSM datasets with different nucleotide modification conditions.

```bash
cd downstream/mrl
python downstream_mrl_ranking_split_finetuned.py \
  --train_path ../../data/mrl/4.1_train_data_GSM3130435_egfp_unmod_1.csv \
  --test_path ../../data/mrl/4.1_test_data_GSM3130435_egfp_unmod_1.csv \
  --label_column label --data_column utr \
  --vocab_file ../../vocab.txt \
  --pretrain_ckpt path/to/pretrained.ckpt
```

| Key Parameters | Description |
|----------------|-------------|
| `--train_path` / `--test_path` | Training/test CSV paths (required) |
| `--label_column` | Label column name (required) |
| `--data_column` | Sequence column name (required) |
| `--pretrain_ckpt` | Pre-trained checkpoint path |
| `--regressor` | Head type: 1=CNN, 2=ResNet, 3=MLP (default: 1) |

**Expected Output:**

```
checkpoints_downstream/
├── 4.1_train_data_GSM3130435_egfp_unmod_1_label_utr_...csv   # final metrics
└── 4.1_train_data_GSM3130435_egfp_unmod_1_label_utr_seed42_no_pretrain_unfreeze_epoch=.../
    └── gpt2-reg-*.ckpt                                        # top-3 checkpoints
```

#### IRES Task

Fine-tunes the pre-trained model as a binary classifier to identify Internal Ribosome Entry Sites (IRES) within 5' UTRs. Uses a CNN-based classification head and 10-fold cross-validation. The `--train_ratio` parameter supports few-shot learning experiments by subsampling the training set.

```bash
cd downstream/ires
python train_ires_cls_cv.py \
  --data_path ../../data/ires/ires_merged_clean.csv \
  --sequence_column sequence --label_column label \
  --vocab_file ../../vocab.txt \
  --pretrained path/to/pretrained.ckpt \
  --epochs 5 --batch_size 16 --lr 1e-5
```

| Key Parameters | Description |
|----------------|-------------|
| `--data_path` | IRES CSV data path (required) |
| `--sequence_column` | Sequence column (default: `sequence`) |
| `--label_column` | Binary label column (default: `label`) |
| `--pretrained` | Pre-trained checkpoint path |
| `--train_ratio` | Fraction of training data (default: 1.0) |

**Expected Output:**

```
checkpoints_ires/
├── ires_merged_clean_label_classification_cv_epoch=5_bs=16_ratio=1.0.csv   # per-fold metrics with mean ± std
└── fold_0..9/
    └── gpt2-cls-*.ckpt                                                     # best checkpoint per fold
```

#### RBP Task

Evaluates how much RNA-binding-protein (RBP) information the pre-trained representations encode. Two difficulty levels are provided, and both use 5-fold stratified cross-validation with AUROC / AUPR / ACC (mean ± std) as metrics:

- **Level A — motif presence (33 RBPs)**: for each RBP, matched positive/negative 5' UTR samples; positives contain the RBP motif, negatives do not.
- **Level B — real binding (10 RBPs)**: eCLIP-validated bound vs. unbound 5' UTR segments for 10 RBPs. Level B has far fewer samples (125–586 per RBP), so full fine-tuning under-trains with the default settings; use `--epochs 40 --lr 3e-5`.

Two readouts are available for UTRGen:
- `utrgen_probe.py` — frozen backbone, **linear probe**: logistic regression on mean-pooled / EOS-pooled final-layer embeddings, plus composition and 4-mer frequency baselines.
- `utrgen_finetune.py` — **full-parameter fine-tuning**: backbone + CNN classification head trained end-to-end, early stopping on validation AUROC, rollback to the best epoch for evaluation.

**Data format:** `--samples_dir` contains one TSV per RBP named `<RBP>.tsv` with columns `seq` (RNA sequence; U is converted to T) and `label` (0/1). Extra columns are ignored.

**Level A — full-parameter fine-tuning:**

```bash
cd downstream/rbp
python utrgen_finetune.py \
  --pretrain_ckpt path/to/pretrained.ckpt \
  --vocab_file ../../vocab.txt \
  --samples_dir path/to/rbp/samples \
  --output_file rbp_finetune_levelA.tsv
```

**Level B — full-parameter fine-tuning** (smaller data, more epochs and larger LR):

```bash
python utrgen_finetune.py \
  --pretrain_ckpt path/to/pretrained.ckpt \
  --vocab_file ../../vocab.txt \
  --samples_dir path/to/rbp/samples_binding10 \
  --output_file rbp_finetune_levelB.tsv \
  --epochs 40 --lr 3e-5
```

**Frozen linear probe** (works for both levels, e.g. Level A shown):

```bash
python utrgen_probe.py \
  --pretrain_ckpt path/to/pretrained.ckpt \
  --vocab_file ../../vocab.txt \
  --samples_dir path/to/rbp/samples \
  --output_file rbp_probe_levelA.tsv
```

| Key Parameters | Description |
|----------------|-------------|
| `--pretrain_ckpt` | Pre-trained checkpoint path (required) |
| `--vocab_file` | Path to `vocab.txt` (required) |
| `--samples_dir` | Directory with `<RBP>.tsv` sample files (required) |
| `--output_file` | Output TSV path (required) |
| `--rbps` | RBPs to run (default: all `.tsv` files in `--samples_dir`) |
| `--folds` | Number of stratified CV folds (default: 5) |
| `--epochs` | Max epochs per fold, fine-tuning only (default: 10; Level B: 40) |
| `--patience` | Early-stopping patience on validation AUROC (default: 3) |
| `--lr` | Learning rate (default: 1e-5; Level B: 3e-5) |
| `--weight_decay` | AdamW weight decay (default: 1e-4) |
| `--batch_size` | Batch size (default: 32 for fine-tuning, 64 for the probe) |
| `--max_length` | Max sequence length (default: 256) |
| `--seed` | Random seed (default: 42) |
| `--gpu` | Visible GPU index for fine-tuning (default: 0) |

**Expected Output:**

```
rbp_finetune_levelA.tsv   # fine-tuning: one row per RBP
rbp_probe_levelA.tsv      # probe: one row per (RBP, feature), features = UTRGen_mean / UTRGen_EOS / composition / 4mer
```

Fine-tuning columns: `RBP, feature, n, n_pos, n_neg, auroc_mean, auroc_std, aupr_mean, aupr_std, acc_mean, acc_std, auroc_per_fold, best_epoch_per_fold`. Probe columns: `RBP, feature, n, auroc_mean, auroc_std, aupr_mean, aupr_std, acc_mean, acc_std`.

#### SNV Task (Zero-shot Variant Effect)

Zero-shot evaluation of the pre-trained UTRGen model on 5'UTR single-nucleotide variants (SNVs) from ClinVar: for each reference/alternative mature 5'UTR pair, the sequence log-likelihood change is computed with the original pre-trained weights (no fine-tuning on variant labels, no use of clinical labels for scoring). The pipeline has four phases:

1. **Phase 1 — data audit** (`audit.py`): filter ClinVar records (`gtf_feature=5UTR`, `variant_type=SNV`, binary `clinsig` P/LP vs. B/LB), de-duplicate, check assembly / coordinate convention, and write the candidate manifest (`01_*.tsv`, `01_dataset_audit.md`).
2. **Phase 2 — mature 5'UTR reconstruction** (`fetch_transcripts.py`, `reconstruct_utr.py`): fetch RefSeq mRNA GenBank flatfiles (NCBI EDirect `efetch`), reconstruct mature 5'UTRs from the CDS start, map variants (`c.-N` → 0-based UTR position), verify the REF allele, and build Hamming-1 REF/ALT pairs (`02_*.tsv`, `02_ref.fa`, `02_alt.fa`, `02_reconstruction_qc.md`).
3. **Phase 3 — zero-shot scoring** (`score_utrgen_zeroshot.py`): `delta_ll_no_eos`, `delta_ll_with_eos` and `site_llr` per variant. 5'UTRs longer than 255 nt use a variant-centered 255 nt window (255 nt + EOS = 256 tokens). `audit_checkpoint.py` (weight alignment / strict load) and `test_scoring_alignment.py` (scoring unit tests) are the verification gates.
4. **Phase 4 — statistics** (`compare_baselines.py`): AUROC / AP with 3000-resample bootstrap CIs (variant-level and site-cluster) against precomputed variant-effect baselines in the input table (Evo 2 7B/40B, phyloP100way, CADD, GPN-MSA). Optional GEMORNA / UTR-LM / mRNABERT score tables (`03_gemorna_scores.tsv`, `03_utrlm_site_scores.tsv`, `03_mrnabert_site_scores.tsv`) are merged and evaluated if present in `--work_dir`.

```bash
cd downstream/snv
# Phase 1
python audit.py --input_csv path/to/processed_clivnar_with_scores.csv --output_dir outputs
# Phase 2
python fetch_transcripts.py --manifest outputs/01_candidate_manifest.tsv --output_dir reference
python reconstruct_utr.py --manifest outputs/01_candidate_manifest.tsv \
  --genbank reference/refseq_transcripts.gb --output_dir outputs
# Phase 3
python audit_checkpoint.py --pretrain_ckpt path/to/pretrained.ckpt
python test_scoring_alignment.py --pretrain_ckpt path/to/pretrained.ckpt --vocab_file ../../vocab.txt
python score_utrgen_zeroshot.py \
  --pairs outputs/02_reference_variant_pairs.tsv \
  --pretrain_ckpt path/to/pretrained.ckpt \
  --vocab_file ../../vocab.txt \
  --output_dir outputs --output_name 03_all_variant_scores.tsv --device cpu
# Phase 4
python compare_baselines.py --work_dir outputs
```

| Key Parameters | Description |
|----------------|-------------|
| `--input_csv` | ClinVar variant table with precomputed scores (Phase 1, required) |
| `--manifest` | Phase 1 candidate manifest (Phase 2, required) |
| `--genbank` | RefSeq transcripts GenBank flatfile (Phase 2b/2c, required) |
| `--efetch` | Path to the NCBI EDirect `efetch` executable (default: `efetch` on PATH) |
| `--pairs` | Phase 2 REF/ALT pair table (Phase 3, required) |
| `--pretrain_ckpt` | UTRGen pre-trained checkpoint (required) |
| `--vocab_file` | Path to `vocab.txt` (required) |
| `--output_dir` | Output directory of each phase |
| `--output_name` | Output TSV name for scoring (default: `03_smoke_test_scores.tsv`) |
| `--ids_file` / `--limit` | Score only a subset of variants |
| `--window_nt` | Window length in nucleotides (default: 255; +EOS = 256 tokens) |
| `--device` | Scoring device (default: `cpu`) |
| `--work_dir` | Directory holding Phase 1–3 outputs for Phase 4 (default: `outputs`) |

**Expected Output:**

```
outputs/
├── 01_candidate_manifest.tsv, 01_schema.tsv, 01_label_counts.tsv, 01_dataset_audit.md
├── 02_mapped_variants.tsv, 02_reference_variant_pairs.tsv, 02_ref.fa, 02_alt.fa, 02_reconstruction_qc.md
├── 03_all_variant_scores.tsv     # per-variant scores (delta_ll_no_eos, delta_ll_with_eos, site_llr, ...)
└── 04_benchmark_metrics.tsv, 04_bootstrap_intervals.tsv, 04_sensitivity_splice.tsv, 04_roc_pr_curves.pdf/png
```

### 3. Reinforcement Learning Fine-tuning (GRPO)

Optimizes the pre-trained generator toward specific functional objectives (high TE or EL) using Group Relative Policy Optimization (GRPO). The policy model generates candidate sequences from single-nucleotide prompts (A/T/C/G), and a composite reward function scores them using:
- **Functional reward**: TE/EL predictor (frozen downstream oracle models)
- **GC penalty**: Constrains GC content to [0.4, 0.6] range
- **MFE reward**: Penalizes excessive secondary structure stability

A KL divergence term regularizes the policy against a frozen reference model to maintain sequence diversity and biological plausibility.

```bash
cd rl
python train.py \
  --vocab_file ../vocab.txt \
  --pretrained_ckpt path/to/pretrained.ckpt \
  --reward_func te gc mfe \
  --reward_func_weights 1.0 1.5 1.0 \
  --te_ckpt_paths path/to/oracle_1.ckpt path/to/oracle_2.ckpt path/to/oracle_3.ckpt \
  --min_gen_length 150 --max_gen_length 200 \
  --epochs 2000 --batch_size 32 --lr 1e-4 \
  --num_generations 8 --kl_beta 0.4 \
  --task_name hek_te_grpo
```

| Key Parameters | Description |
|----------------|-------------|
| `--pretrained_ckpt` | Pre-trained Lightning checkpoint (required) |
| `--reward_func` | Reward functions: `te`, `mrl`, `ires`, `gc`, `gc_mse`, `gc_tmse`, `mfe` |
| `--reward_func_weights` | Weight for each reward function |
| `--te_ckpt_paths` | TE oracle checkpoint(s) for reward scoring |
| `--num_generations` | Sequences per prompt for group advantage (G in GRPO, default: 4) |
| `--kl_beta` | KL penalty weight against reference model (default: 0.1) |
| `--min/max_gen_length` | Generation length range |
| `--task_name` | Task name for logging and checkpointing (required) |

**Expected Output:**

```
<output_dir>/<task_name>/
├── UTRGen-RL-*.ckpt                  # best checkpoint (by val_reward)
├── args.json                         # CLI arguments dump
├── rewards_over_epochs.csv           # per-epoch reward means
└── reward_weighted_over_epochs.csv   # per-epoch weighted rewards + total
```

**Reference Runtime:** ~4.5 hours on a single NVIDIA A100 GPU.

### 4. Sequence Generation

Generates de novo 5' UTR sequences from a trained model (pre-trained or RL-finetuned). Uses A/T/C/G as single-nucleotide prompts and generates autoregressively with configurable sampling parameters (top-k, top-p, temperature, repetition penalty). Outputs unique sequences in FASTA format.

```bash
cd generate
python generate.py \
  --ckp path/to/model.ckpt \
  --vocab_path ../vocab.txt \
  --num_sample 10000 \
  --min_gen_length 100 --max_gen_length 150 \
  --top_k 50 --top_p 0.9 --temperature 1.0 \
  --output_dir output/generated
```

| Key Parameters | Description |
|----------------|-------------|
| `--ckp` | Lightning checkpoint path (required) |
| `--vocab_path` | Vocab file path |
| `--num_sample` | Target number of unique sequences (default: 3000) |
| `--min/max_gen_length` | Generation length range |
| `--top_k` / `--top_p` | Sampling truncation parameters |
| `--temperature` | Sampling temperature (>1 more random, <1 more conservative) |
| `--repetition_penalty` | Repetition penalty (>1 reduces repetitive fragments) |
| `--output_dir` | Output directory for FASTA files |

**Expected Output:**

```
<output_dir>/
└── *.fasta   # unique generated sequences in FASTA format
```

Example FASTA content:

```
>seq_1
ATCGATCGATCG...
>seq_2
GCTAGCTAGCTA...
```

## Data & Checkpoints

The data used in this project can be downloaded from [link](https://drive.google.com/drive/folders/1E4TYXN48wdDru_-ETVxu2UWYSEKvO0wr?usp=sharing) and placed in the data/ directory after being unzipped. The ckpts files for this project can be downloaded from [link](https://drive.google.com/drive/folders/1E4TYXN48wdDru_-ETVxu2UWYSEKvO0wr?usp=sharing) and placed in the ckpts/ directory after being unzipped.

## Model Architecture

- **Backbone**: GPT-2 decoder (8 layers, 16 heads, 384 hidden dim, max 256 tokens)
- **Tokenizer**: Character-level nucleotide tokenizer (A, T, C, G + special tokens)
- **Downstream heads**: 1D-CNN, MLP, or ResNet18-style for regression; CNN for classification
- **RL**: GRPO with composite reward (TE/EL predictor + GC penalty + MFE constraint)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
