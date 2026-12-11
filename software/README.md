# software/

Installable **mFrag** package, CLI preprocessing helpers, and pretrained lung-cancer checkpoints.

## Install (editable)

```bash
export MFRAG_ROOT=/path/to/mFrag
pip install -e .
export PYTHONPATH=$MFRAG_ROOT/software:$PYTHONPATH
```

## Layout

```
software/
├── mfrag/                      # import mfrag
│   ├── coupling_weights.py     # build / load coupling weights
│   ├── paths.py
│   ├── preprocessing/          # BAM → Weight / Net feature tables
│   ├── mfrag_weight/           # MFragWeightSL, MFragWeightMDS
│   ├── mfrag_net/              # MFragNetFragLength, MFragNetEnd4Motif
│   └── score.py                # average_proba → mFrag score
├── mfrag_weight/
│   ├── pretrained_params/      # HealthyRef weights + parameters.csv
│   ├── mfrag_weight_sl_ratio/lung_cancer/models/
│   └── mfrag_weight_mds/lung_cancer/models/
├── mfrag_net/…/models/         # torch .pt checkpoints
├── preprocessing/              # CLI scripts
├── scripts/
└── examples/predict_lung_cancer.py
```

## Pretrained mFrag-Weight parameters

See [`mfrag_weight/pretrained_params/`](mfrag_weight/pretrained_params/) and  
[`../data/mfrag_weight/healthyref/`](../data/mfrag_weight/healthyref/).

## Example

```bash
python software/examples/predict_lung_cancer.py
```
