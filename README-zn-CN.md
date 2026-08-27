# CrossFusion-Vision
> 面向深度伪造视频检测的多模态自适应融合研究

[![Python](https://img.shields.io/badge/Python-3.11.4-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-red.svg)](https://pytorch.org/)
[![Anaconda](https://img.shields.io/badge/Anaconda-2023.07-green.svg)](https://www.anaconda.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenBayes](https://img.shields.io/badge/OpenBayes-Dataset-orange.svg)](https://openbayes.com/console/public/datasets/k9JO8VSo5JO/1/overview)

---

## 📌 项目简介

本项目提出 **CrossFusion-Vision**，一个面向深度伪造视频检测的多模态自适应融合框架。

该框架从四个层面系统构建检测方案：

- **数据平衡与特征增强（SMART-Balance+）**
- **单模态基准模型（MonoBenchmark）**
- **跨模态自适应融合（CrossAdaptiveFusion）**
- **筛选式动态融合决策（FDFS）**

在 FaceForensics++ 数据集上取得具有竞争力的检测性能。

---

## 🎯 核心贡献

| 模块 | 核心方法 |
| --- | --- |
| SMART-Balance+ | 面向视频时序特性的数据平衡与增强策略 |
| MonoBenchmark | RGB + 光流单模态基准模型 |
| CrossAdaptiveFusion | 基于特征质量的跨模态自适应融合 |
| FDFS | 筛选式动态融合决策策略 |

---

## 📊 实验结果

| 模型 | 准确率 | F1分数 | AUC-ROC |
| --- | --- | --- | --- |
| EfficientNet-RGB（单模态） | ~94% | ~94% | >0.97 |
| Flow-ResNet18（单模态） | ~92% | ~92% | >0.96 |
| Multimodal Transformer | ~95% | ~95% | >0.96 |
| **FDFS 集成（Ours）** | **~98%** | **~98%** | **>0.99** |

---

## 📁 项目结构

```text
CrossFusion-Vision/
│
├── checkpoints/                              # 模型权重目录
│   └── high_accuracy_training/
│       └── plots/
│
├── config/                                   # 配置文件
│   ├── default.yaml
│   └── train_config.yaml
│
├── data/                                     # 数据集目录
│   └── processed/
│       └── splits/
│           ├── train/
│           ├── val/
│           ├── test/
│           ├── data_info.json
│           └── data_splits.csv
│
├── docs/                                     # 文档
│   ├── data_structure.md
│   └── model_details.md
│
├── experiments/                              # 实验输出
│   ├── alpha_sensitivity/
│   ├── reports/
│   └── results/
│
├── src/                                      # 核心源代码
│   ├── data_loader/
│   ├── data_preprocessing/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── utils/
│
├── phase1_data_preprocessing.py              # 数据平衡
├── phase2_data_split.py                      # 数据划分
├── phase3_rgb_single_modal.py                # RGB单模态训练
├── phase4_multimodal_fusion.py               # 多模态融合
├── phase5_backbone_ablation.py               # 骨干网络消融
├── phase6_flow_single_modal.py               # 光流单模态训练
├── phase7_model_evaluation.py                # 模型评估
├── phase8_hyperparameter_ablation.py         # 超参数消融
├── phase9_ensemble_fdfs.py                   # FDFS集成
├── phase10_high_accuracy.py                  # 高精度微调
│
├── experiment_alpha_sensitivity.py           # α参数实验
├── experiment_flow_params.py                 # 光流参数实验
├── experiment_dataset_ratio.py               # 数据量实验
├── experiment_contribution.py                # 方法贡献度
├── experiment_validate_100percent.py         # 100%数据验证
├── experiment_data_augmentation.py           # 数据增强实验
│
├── evaluate_backbone_model.py                # 骨干网络评估
├── visualize_alpha_results.py                # α结果可视化
├── visualize_flow_params.py                  # 光流参数可视化
│
├── requirements.txt                          # Python依赖
├── README.md                                 # 项目说明
└── LICENSE                                   # MIT许可证
```

---

## 🚀 快速开始

### 环境配置

使用 Anaconda：

```bash
# 克隆仓库
git clone https://github.com/Knight-Ki/CrossFusion-Vision.git
cd CrossFusion-Vision

# 创建 Conda 环境
conda create -n crossfusion python=3.11.4
conda activate crossfusion

# 安装依赖
pip install -r requirements.txt
```

### 已测试依赖环境

| 类别 | 包名 | 版本 |
| --- | --- | --- |
| Python | python | 3.11.4 |
| 深度学习 | torch | 2.0.1 |
| 深度学习 | torchvision | 0.15.2 |
| 科学计算 | numpy | 1.24.0+ |
| 科学计算 | scikit-learn | 1.3.0+ |
| 计算机视觉 | opencv-python | 4.8.0+ |
| 可视化 | matplotlib | 3.7.0+ |
| 可视化 | seaborn | 0.12.0+ |
| 数据处理 | tqdm | 4.65.0 |
| 数据处理 | PyYAML | 6.0+ |

---

## 📦 数据集准备

### 下载数据集

**推荐来源：OpenBayes 公共数据集**

- 数据集链接：[Deepfake Detection 视频识别数据集](https://openbayes.com/console/public/datasets/k9JO8VSo5JO/1/overview)
- 数据集规模：
  - 363 个原创视频片段（28 位演员，16 个不同场景）
  - 3,000+ 个 DeepFake 方法生成的伪造视频
- 使用方式：在 OpenBayes 平台注册后，可直接挂载到在线项目中使用

**备用来源：FaceForensics++ 官方**

| 来源 | 链接 | 说明 |
| --- | --- | --- |
| FaceForensics++ | [GitHub 官方仓库](https://github.com/ondyari/FaceForensics) | 原始数据集及处理工具 |
| FaceForensics++ (Google Drive) | [下载链接](https://drive.google.com/drive/folders/1PvL1PzT_t9DkyIFkfAK0pSPEXhQj1b8j) | 包含原始和操作视频 |

### 数据组织

```text
data/
├── raw/
│   ├── real/
│   └── fake/
└── processed/
    ├── balanced_fixed/
    │   ├── real/
    │   └── fake/
    ├── faces/
    │   ├── real/
    │   └── fake/
    ├── flow/
    │   ├── real/
    │   └── fake/
    └── splits/
        ├── train/
        ├── val/
        ├── test/
        ├── data_info.json
        └── data_splits.csv
```

---

## 📥 预训练模型权重

> ⏳ 模型权重将于论文正式发表后随代码一并开源，敬请期待。

如需提前获取模型权重用于学术研究，请联系作者。

```bash
# 创建权重目录
mkdir -p checkpoints/high_accuracy_training
```

---

## ▶️ 运行实验

### 完整训练流程

```bash
# 1. 数据平衡与预处理
python phase1_data_preprocessing.py --strategy augment_real

# 2. 数据划分
python phase2_data_split.py --batch_size 8

# 3. 训练 RGB 单模态模型
python phase3_rgb_single_modal.py --model efficientnet --epochs 20 --batch_size 8

# 4. 训练光流单模态模型
python phase6_flow_single_modal.py --backbone resnet18 --epochs 20 --batch_size 8

# 5. 训练多模态融合模型
python phase4_multimodal_fusion.py --epochs 15 --batch_size 4

# 6. 骨干网络消融实验
python phase5_backbone_ablation.py --backbone efficientnet --epochs 10

# 7. 模型评估
python phase7_model_evaluation.py --batch_size 4

# 8. FDFS 集成学习
python phase9_ensemble_fdfs.py --min_accuracy 0.95 --target_accuracy 0.97

# 9. 高精度微调
python phase10_high_accuracy.py \
    --checkpoint checkpoints/multimodal_best.pth \
    --epochs 100 \
    --lr 5e-6
```

### 消融实验

```bash
# α参数敏感性分析
python experiment_alpha_sensitivity.py \
    --alpha_values 0.1 0.2 0.4 0.6 0.8 1.0 \
    --repeats 2

# 光流参数优化
python experiment_flow_params.py \
    --splits_dir data/processed/splits \
    --max_frames 16

# 数据量比例实验
python experiment_dataset_ratio.py \
    --ratios 0.2 0.4 0.6 0.8 1.0 \
    --runs 5

# 方法贡献度分析
python experiment_contribution.py
```

### 可视化

```bash
# α参数结果可视化
python visualize_alpha_results.py

# 光流参数可视化
python visualize_flow_params.py
```

---

## 🔧 配置说明

### 主要超参数

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 学习率（RGB单模态） | 1e-4 | AdamW优化器 |
| 学习率（多模态） | 5e-5 | AdamW优化器 |
| 学习率（高精度微调） | 5e-6 | 极小学习率 |
| 权重衰减（单模态） | 1e-4 | 正则化参数 |
| 权重衰减（高精度） | 0.01 | 强正则化 |
| 批次大小 | 8 | 根据GPU调整 |
| 最大帧数 | 8 | 每个视频采样帧数 |
| MixUp α | 0.2 | Beta分布参数 |
| 噪声概率 | 0.5 | 数据增强概率 |
| 精度阈值 θ | 0.95 | 模型筛选阈值 |

### 模型选择

| 骨干网络 | 参数量 | 适用场景 |
| --- | --- | --- |
| SimpleCNN | ~5M | 快速实验 |
| ResNet18 | 11M | 中等精度 |
| EfficientNet-B0 | 5M | 轻量级高精度 |

---

## 📝 脚本功能索引

| 脚本 | 功能 |
| --- | --- |
| phase1_data_preprocessing.py | SMART-Balance 数据平衡策略 |
| phase3_rgb_single_modal.py | RGB 单模态训练 |
| phase6_flow_single_modal.py | 光流生成与训练 |
| phase4_multimodal_fusion.py | CrossAdaptiveFusion 跨模态融合 |
| phase9_ensemble_fdfs.py | FDFS 筛选式动态融合决策 |
| phase5_backbone_ablation.py | 骨干网络消融实验 |
| phase7_model_evaluation.py | 模型评估与指标计算 |
| phase8_hyperparameter_ablation.py | 超参数敏感性分析 |
| experiment_alpha_sensitivity.py | α 融合权重参数实验 |
| experiment_flow_params.py | 光流参数优化实验 |
| experiment_contribution.py | 各模块贡献度分析 |

---

## 🛠️ 常见问题

### 显存不足（OOM）

```bash
# 减小批次大小
python phase4_multimodal_fusion.py --batch_size 2

# 减少帧数
python phase4_multimodal_fusion.py --max_frames 4
```

### 数据集路径问题

```bash
python phase3_rgb_single_modal.py --splits_dir /path/to/data/processed/splits
```

### CUDA 版本不兼容

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

### Windows 下多进程问题

```python
# DataLoader 中设置
num_workers = 0   # Windows 必须为 0
pin_memory = False
```

---

## 📄 许可证

本项目采用 MIT 许可证，详情见 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- [FaceForensics++](https://github.com/ondyari/FaceForensics) - 数据集提供
- [OpenBayes](https://openbayes.com/) - 数据集托管平台
- [PyTorch](https://pytorch.org/) - 深度学习框架

---
⭐ 如果这个项目对您有帮助，欢迎 Star！
