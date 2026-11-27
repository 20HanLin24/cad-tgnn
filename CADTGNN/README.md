# CAD-TGNN

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)

**中文版本**: [README_ZH.md](README_ZH.md)

A dual-stream framework for primitive-level semantic segmentation of CAD drawings, combining scale-adaptive sampling, cascaded graph neural networks, and adaptive gated fusion. See the paper for full methodological and experimental details.

## Features

- Scale-adaptive trajectory sampling with hybrid pooling for both extended and compact primitives
- GAT-ChebNet×2 geometric branch for local attention and multi-hop topological dependencies
- Primitive-instance-level adaptive gated fusion to balance structure and texture features
- Decoupled preprocessing pipeline with equipment detection and vector filtering

## Repository Structure

```
CADTGNN/
├── cadtgnn/          # Models: backbones, sampling, GCN, gated fusion and decoder
├── evaluator/        # Datasets and evaluation
├── config/           # yacs configuration
├── pre_process/      # SVG preprocessing and rendering
└── train.py          # Training entry point
```

## Installation

```bash
conda create -n cadtgnn python=3.10
conda activate cadtgnn

pip install torch torchvision
pip install torch-geometric timm yacs
pip install numpy pillow tqdm scipy
pip install svgpathtools cairosvg beautifulsoup4 pandas matplotlib
```

## Data Preparation

The repository supports data preparation, training, and evaluation on public CAD datasets such as [FloorPlanCAD](https://floorplancad.github.io/), and the preprocessing scripts also apply to other SVG-format drawings. Organize the data as follows:

```
<data_root>/
├── training/
│   ├── npy/
│   └── png/
├── val/
│   ├── npy/
│   └── png/
└── test/
    ├── npy/
    └── png/
```

Preprocessing:

```bash
# SVG → NPY (graph and primitive features)
python -m pre_process.han_process_svg -i <svg_dir> -o <npy_output_dir>

# SVG → PNG (rasterized rendering)
python -m pre_process.svg2png --data_save_dir <data_root>
```

## Quick Start

```bash
# Full model
python train.py --mulpts --scale_dist --fusion GF --amp --data_root <data_root>

# Raster baseline
python train.py --fusion add --data_root <data_root>
```

Common options (learning rate, epochs, sampling points, etc.) can be adjusted through the command line or configuration files; see `python train.py -h` for details.

## Results

On the public FloorPlanCAD dataset, the model reaches an 85.4% F1-score with 61.16M parameters and an average processing latency of about 6.32 seconds per drawing. Refer to the paper for the full comparison and ablation results.

## Citation

If this repository is helpful to your work, please cite the corresponding paper:

```bibtex
@article{lin2025cadtgnn,
  title   = {CAD-TGNN: A Primitive-Level Segmentation Method for Substation Electrical General Layout Drawing},
  author  = {Lin, Han and Zheng, Song and Song, Qianyun and Zhang, Yulong and Chi, Juntong and Zhu, Yuhang and Xu, Zhezhuang},
  journal = {Under review},
  year    = {2025}
}
```

## License

This project is released under an open-source license; see the `LICENSE` file for details.
