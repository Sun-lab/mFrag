# mFrag

**mFrag: External Methylation-Informed Deep Learning Improves Early Lung Cancer Detection by Low-Depth cfDNA Fragmentomics Without Patient Methylation Assays**

Reusable software + pretrained lung-cancer models accompanying Cui *et al.*  
Primary training: LUCAS shallow WGS. Primary testing: independent case–control set (385 non-cancer + 46 lung cancers).

<p align="center">
  <img src="docs/figures/Figure1.png" alt="mFrag overview (Figure 1)" width="92%"/>
</p>

<p align="center"><em>Figure 1.</em> Study overview. Low-depth cfDNA WGS is summarized in 5&nbsp;Mb windows as fragment-length and end-motif features. External WGBS references (non-cancer cfDNA and lung tumor) inform <strong>mFrag-Weight</strong> (explicit methylation coupling + PCA/Lasso) and <strong>mFrag-Net</strong> (multi-channel CNN). The primary score is the equal average of the matched-modality pair: <strong>mFrag (Frag length)</strong> or <strong>mFrag (Motif)</strong>.</p>

## What mFrag provides

| Component | Role |
|-----------|------|
| **mFrag-Weight (Frag length)** | Window S/L ratios × HealthyRef coupling weights (α = 0.75) → PCA + Lasso |
| **mFrag-Weight (Motif)** | Window MDS × HealthyRef coupling weights (λ = 0.5) → PCA + Lasso |
| **mFrag-Net (Frag length)** / **mFrag-Net (Motif)** | CNN over fragment / motif channels + external methylation maps |
| **mFrag (Frag length)** / **mFrag (Motif)** | `0.5 × (mFrag-Weight + mFrag-Net)` for that modality |

The framework is **cancer-type reusable**: swap the external WGBS tumor reference and retrain (or reuse coupling recipes) for other indications. This repo ships the **lung** pretrained artifacts used in the manuscript.

## Repository layout

```
mFrag/
├── software/                 # Installable package + pretrained checkpoints
│   ├── mfrag/                # import mfrag (preprocess, Weight, Net, score)
│   ├── mfrag_weight/         # joblib Lasso pipelines + pretrained_params/
│   ├── mfrag_net/            # torch CNN checkpoints
│   ├── preprocessing/        # CLI helpers
│   └── examples/             # predict_lung_cancer.py
├── analysis/                 # Manuscript figure / ablation scripts
├── data/
│   ├── mfrag_weight/healthyref/   # ★ coupling weights + parameters.csv
│   ├── lung_cancer/               # feature matrices (when present)
│   ├── predictions/ bootstrap/ …
│   └── supplementary_file_1_coupling_weights.csv
├── docs/figures/Figure1.png
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
git clone https://github.com/Sun-lab/mFrag.git
cd mFrag
conda create -n mfrag python=3.10
conda activate mfrag
pip install -r requirements.txt
pip install -e .

export MFRAG_ROOT=/path/to/mFrag
export PYTHONPATH=$MFRAG_ROOT/software:$PYTHONPATH
```

External tools for BAM mode: `samtools`, hg19 FASTA + `.fai`.

## mFrag-Weight weights & parameters (HealthyRef)

Manuscript-primary coupling weights and classifier hyperparameters:

| File | Contents |
|------|----------|
| [`data/mfrag_weight/healthyref/parameters.csv`](data/mfrag_weight/healthyref/parameters.csv) | α / λ, `n_pcs`, Lasso `C`, CV ROC-AUC |
| [`…/mfrag_weight_frag_length_coupling_weights.csv`](data/mfrag_weight/healthyref/mfrag_weight_frag_length_coupling_weights.csv) | per-window S/L weights (α = 0.75) |
| [`…/mfrag_weight_motif_mds_coupling_weights.csv`](data/mfrag_weight/healthyref/mfrag_weight_motif_mds_coupling_weights.csv) | per-window MDS weights (λ = 0.5) |
| [`…/coupling_weights.csv`](data/mfrag_weight/healthyref/coupling_weights.csv) | both modalities side-by-side |

Mirrored under [`software/mfrag_weight/pretrained_params/`](software/mfrag_weight/pretrained_params/) for package-adjacent use.  
See [`data/mfrag_weight/healthyref/README.md`](data/mfrag_weight/healthyref/README.md).

Quick look:

```bash
column -s, -t data/mfrag_weight/healthyref/parameters.csv | less -S
head data/mfrag_weight/healthyref/coupling_weights.csv
```

| Model | Coupling | Key hyperparameter | PCA / Lasso |
|-------|----------|--------------------|-------------|
| mFrag-Weight (Frag length) | HealthyRef shrink | α = 0.75 | 66 PCs, C ≈ 0.316 |
| mFrag-Weight (Motif) | HealthyRef filled | λ = 0.5 | 54 PCs, C ≈ 215.4 |

## How to use

### A. Inference on bundled testing matrices (fastest check)

```bash
python software/examples/predict_lung_cancer.py
```

### B. From Python (pre-built window matrices)

```python
from mfrag import (
    MFragNetFragLength,
    MFragWeightSL,
    average_proba,
)
from mfrag.paths import LUNG_TEST_FRAG, LUNG_TEST_HREF, LUNG_TEST_LREF

sample = "CGPLLU1P_lung_cancer"

net = MFragNetFragLength.from_pretrained(
    main_dir=LUNG_TEST_FRAG,
    healthy_ref_dir=LUNG_TEST_HREF,
    lung_ref_dir=LUNG_TEST_LREF,
)
p_net = float(net.predict_proba(sample))

# Wide S/L table from build_mfrag_weight_inputs() (row-zscored)
weight = MFragWeightSL.from_pretrained()
# probs, names = weight.predict_proba_from_wide_csv(sl_wide_csv)
# p_weight = float(probs[names.index(sample)])
# p_mfrag = average_proba(p_weight, p_net)   # mFrag (Frag length)
```

### C. BAM → features → score

```python
from pathlib import Path
from mfrag import prepare_fragment_csv, build_mfrag_net_inputs, build_mfrag_weight_inputs
from mfrag.paths import POOLED_HEALTHY_CPG, POOLED_LUNG_CPG, WEIGHTS_TESTING

sample = "MY_SAMPLE"
out = Path("work") / sample
frag = prepare_fragment_csv(bam_path, out / f"{sample}.csv")  # see package docs
build_mfrag_net_inputs(frag, out / "net", healthy_cpg=POOLED_HEALTHY_CPG, lung_cpg=POOLED_LUNG_CPG)
build_mfrag_weight_inputs(frag, out / "weight")
# then load MFrag-Net / mFrag-Weight as above
```

Workflow summary:

| Stage | Output | Used by |
|-------|--------|---------|
| Fragments from BAM | `chromosome,start,end,fragment_length,gc_content` | all |
| + GC / motifs / ref. β | annotated fragments | all |
| Window matrices (z-scored) | length / motif / healthy β / lung β | **mFrag-Net** |
| Wide tables (row-zscored) | S/L, MDS | **mFrag-Weight** |
| Average probabilities | **mFrag (Frag length)** or **mFrag (Motif)** | reporting |

## Analysis (manuscript figures)

Scripts under [`analysis/`](analysis/) reproduce main and supplementary figure panels.  
Current manuscript numbering: main Figures 1–6; Additional file Figures S1–S7 (fusion, permutation/meth ablation, PCA/CNN–MLP, classifier/ensemble controls, etc.). See [`analysis/README.md`](analysis/README.md).

## Data availability

Processed matrices, predictions, and bootstrap summaries: [`data/`](data/) · [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md).  
Raw LUCAS / testing BAMs: as described in the manuscript (EGA / published cohorts).

## Citation

Cui S, et al. *mFrag: External Methylation-Informed Deep Learning Improves Early Lung Cancer Detection by Low-Depth cfDNA Fragmentomics Without Patient Methylation Assays.* (manuscript).

```
@software{mfrag,
  title = {mFrag: External Methylation-Informed Deep Learning Improves Early Lung Cancer Detection by Low-Depth cfDNA Fragmentomics Without Patient Methylation Assays},
  author = {Cui, Saishi and Sun, Wei and others},
  url = {https://github.com/Sun-lab/mFrag},
  year = {2026}
}
```

## License

This repository is released under the [MIT License](LICENSE). Pretrained models are for research use consistent with source-cohort data-use agreements.
