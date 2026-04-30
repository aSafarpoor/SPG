# SPG 

This repository contains the implementation of SPG and related experiments, including the main experimental pipeline, ablation studies, and runtime analysis experiments.

---

# Main Training Scripts

The following files are used for the main experimental pipeline:

- `Runner.py`
- `SPG.py`
- `OtherModels.py`
- `ReadData.py`
- `TrainingTesting.py`

Main responsibilities:

- `Runner.py` handles the complete experimental pipeline, hyperparameter search, training, runtime measurement, and result saving.
- `SPG.py` implements the SPG architectures, anchor computation, and model wrappers.
- `OtherModels.py` contains baseline GNN implementations and auxiliary architectures.
- `ReadData.py` loads datasets and predefined train/validation/test splits.
- `TrainingTesting.py` provides training and evaluation utilities.

---

# Example Usage

Example command for running the main experiment pipeline:

```bash
python Runner.py --dataset Cora
python Runner.py --dataset Chameleon
```

Supported datasets include:

- `Texas`
- `Cornell`
- `Wisconsin`
- `Chameleon`
- `Cora`
- `Citeseer`
- `PubMed`
- `Actor`
- `Squirrel`
- `ogbn-arxiv`

---

# Ablation and Runtime Scripts

The following scripts are mainly intended for ablation studies, runtime analysis, and exploratory experiments:

### `ablation_on_k.py`
Performs ablation experiments on the number of anchors ($k$) for multiple SPG variants across datasets.

Usage:

```bash
python ablation_on_k.py
```

Notes:
- Largely self-contained and does not require `OtherModels.py`.

---

### `ablation_spg_l.py`
Performs depth ablation experiments by varying the number of layers ($L$) for baseline and SPG models.

Usage:

```bash
python ablation_spg_l.py
```

Notes:
- Largely self-contained and does not require `OtherModels.py`.
---

### `RuntimeSpectral.py`
Measures runtime overhead and scalability of SPG models compared to baseline architectures.

Usage:

```bash
python RuntimeSpectral.py
```

---

### `RuntimeSpectral_ChangingLayers.py`
Measures runtime behavior while varying the number of network layers.

Usage:

```bash
python RuntimeSpectral_ChangingLayers.py
```

---

# Requirements

The experiments were tested with the following environment:

| Library | Version |
|---|---|
| matplotlib | 3.10.0 |
| numpy | 1.26.4 |
| ogb | 1.3.6 |
| scipy | 1.17.0 |
| scikit-learn | 1.4.2 |
| torch | 2.4.1+cu121 |
| torch_geometric | 2.6.1 |
| tqdm | 4.67.1 |

Python version:
- Python 3.11.14

GPU used during experiments:
- NVIDIA GeForce RTX 3090

---

# Hero
- The HEROpy direcroty is specifically for Hero model and include specific README.
 
---
# Notes

- The experiments were conducted using CUDA-enabled GPUs.
- Some datasets require predefined split files stored in the `data/` directory (need to be unzipped).
- Anchor matrices may be cached and stored as `.pkl` files for faster reuse across runs.

---

# License

This project is licensed under the MIT License.
