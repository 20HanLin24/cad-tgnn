# CAD-TGNN

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)

**English version**: [README_EN.md](README)

面向 CAD 图纸图元级语义分割的双流框架，结合尺度自适应采样、级联图神经网络与自适应门控融合。更多方法与实验细节请参见论文。

## 特性

- 尺度自适应轨迹采样与混合池化，兼顾长结构与紧凑图元
- GAT-ChebNet×2 几何分支，建模局部注意力与多跳拓扑依赖
- 图元实例级自适应门控融合，动态平衡结构与纹理特征
- 解耦的预处理流水线，支持设备检测与矢量过滤

## 目录结构

```
CADTGNN/
├── cadtgnn/          # 模型：主干、采样、GCN、门控融合与解码器
├── evaluator/        # 数据集与评估
├── config/           # yacs 配置
├── pre_process/      # SVG 预处理与渲染
└── train.py          # 训练入口
```

## 安装

```bash
conda create -n cadtgnn python=3.10
conda activate cadtgnn

pip install torch torchvision
pip install torch-geometric timm yacs
pip install numpy pillow tqdm scipy
pip install svgpathtools cairosvg beautifulsoup4 pandas matplotlib
```

## 数据准备

仓库可在公开 CAD 数据集（如 [FloorPlanCAD](https://floorplancad.github.io/)）上完成数据准备、训练与评估，预处理脚本同样适用于其他 SVG 格式的图纸。请按如下组织数据：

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

预处理：

```bash
# SVG → NPY（图与图元特征）
python -m pre_process.han_process_svg -i <svg目录> -o <npy输出目录>

# SVG → PNG（栅格化渲染）
python -m pre_process.svg2png --data_save_dir <数据根目录>
```

## 快速开始

```bash
# 完整模型
python train.py --mulpts --scale_dist --fusion GF --amp --data_root <数据根目录>

# 栅格基线
python train.py --fusion add --data_root <数据根目录>
```

常用参数（如学习率、训练轮数、采样点数等）可通过命令行或配置文件调整，详见 `python train.py -h`。

## 结果

在公开 FloorPlanCAD 数据集上 F1 达 85.4%，模型参数量 61.16M，平均处理延迟约 6.32 秒/图纸。完整对比与消融结果请参见论文。

## 引用

若本仓库对您的工作有帮助，请引用对应论文：

```bibtex
@article{lin2025cadtgnn,
  title   = {CAD-TGNN: A Primitive-Level Segmentation Method for Substation Electrical General Layout Drawing},
  author  = {Lin, Han and Zheng, Song and Song, Qianyun and Zhang, Yulong and Chi, Juntong and Zhu, Yuhang and Xu, Zhezhuang},
  journal = {Under review},
  year    = {2025}
}
```

## 许可证

本项目采用开源许可证发布，具体条款见仓库 `LICENSE` 文件。
