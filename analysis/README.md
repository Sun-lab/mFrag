# analysis/

Manuscript figure and ablation scripts (reproduction / exploratory plotting).

| Directory | Manuscript |
|-----------|------------|
| `figure2/` | Figure 2 — external methylation vs S/L |
| `figure3/` | Figure 3 — external methylation vs MDS / motifs |
| `figure4/` | Figure 4 — mFrag (Frag length) vs DELFI-style |
| `figure5/` | Figure 5 — stage-specific diagnostics / IG |
| `figure6/` | Figure 6 — benchmarks, depth, sens@spec |
| `supplementary_figure2/` … `supplementary_figure6/` | Legacy folder names from earlier drafts |
| `mfrag_combine_weight_net/` | Weight–Net fusion / stacking controls |

**Current Additional file figure map (GM manuscript):**

| AF figure | Content |
|-----------|---------|
| Fig. S1 | Window-size sensitivity |
| Fig. S2 | Motif-model performance (parallel to Fig. 4) |
| Fig. S3 | Cohort-wide IG maps |
| Fig. S4 | Multimodal fusion / concatenation |
| Fig. S5 | Weight permutation + methylation-channel ablation |
| Fig. S6 | PCA ablation + CNN→MLP |
| Fig. S7 | Classifier / unweighted / stacking |

Run from repository root with:

```bash
export MFRAG_ROOT=/path/to/mFrag
export PYTHONPATH=$MFRAG_ROOT/software:$PYTHONPATH
```

Assembled PNGs for the paper live outside this repo (e.g. `mFrag_Figures/`); scripts here regenerate panel components.
