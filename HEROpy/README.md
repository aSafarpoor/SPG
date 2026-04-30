````markdown
# HeroFilter Reproduction and Extended Experiments

This repository contains reproduction code and extended experiments for the HeroFilter framework.

Original HeroFilter source code:
https://github.com/zshuai8/HeroFilter/tree/main

Our implementation keeps the original architecture and experimental design while introducing several practical fixes and improvements for stability, reproducibility, and compatibility with recent PyTorch/PyG versions without changing the actual function.


The code supports:

Run a single dataset experiment examples:

```bash
python run.py --dataset Cora
python run.py --dataset PubMed
```


Compared to the original implementation, this version includes several practical fixes:

- Proper parameter registration using `nn.Parameter`
- Correct device-aware tensor allocation
- Stable tensor cloning behavior
- Improved compatibility with modern PyTorch/PyG versions

These modifications preserve the original architecture while improving training correctness and reproducibility.
