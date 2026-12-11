# mFrag-Weight pretrained coupling weights (HealthyRef)

Primary lung-cancer **mFrag-Weight** settings used in the manuscript:

| Modality | Coupling | Key hyperparameter | Classifier |
|----------|----------|--------------------|------------|
| Frag length (S/L ratio) | HealthyRef shrink | α = 0.75 | PCA (`n_pcs=66`) + Lasso (`C≈0.316`) |
| Motif (MDS) | HealthyRef filled | λ = 0.5 | PCA (`n_pcs=54`) + Lasso (`C≈215.4`) |

## Files

- `parameters.csv` — hyperparameters for both modalities
- `mfrag_weight_frag_length_coupling_weights.csv` — per-window weights for S/L (`window_id`, `weight`, `r_raw`)
- `mfrag_weight_motif_mds_coupling_weights.csv` — per-window weights for MDS
- `coupling_weights.csv` — side-by-side frag-length and MDS weights

Same files are mirrored under `software/mfrag_weight/pretrained_params/` for package-adjacent use.
