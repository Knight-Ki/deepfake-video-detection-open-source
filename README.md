# CrossFusion-Vision
> A Study on Multimodal Adaptive Fusion for Deepfake Video Detection

[![Python](https://img.shields.io/badge/Python-3.11.4-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-red.svg)](https://pytorch.org/)
[![Anaconda](https://img.shields.io/badge/Anaconda-2023.07-green.svg)](https://www.anaconda.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenBayes](https://img.shields.io/badge/OpenBayes-Dataset-orange.svg)](https://openbayes.com/console/public/datasets/k9JO8VSo5JO/1/overview)

---

## 📌 Project Overview

We propose **CrossFusion-Vision**, a multimodal adaptive fusion framework for deepfake video detection.

The framework systematically builds the detection pipeline across four levels:

- **Data Balancing & Feature Enhancement (SMART-Balance+)**
- **Single-Modal Baseline Models (MonoBenchmark)**
- **Cross-Modal Adaptive Fusion (CrossAdaptiveFusion)**
- **Filtered Dynamic Fusion Strategy (FDFS)**

It achieves competitive detection performance on the FaceForensics++ dataset.

---

## 🎯 Core Contributions

| Module | Core Method |
| --- | --- |
| SMART-Balance+ | Data balancing and augmentation strategy tailored for video temporal characteristics |
| MonoBenchmark | RGB + Optical Flow single-modal baseline models |
| CrossAdaptiveFusion | Cross-modal adaptive fusion based on feature quality |
| FDFS | Filtered dynamic fusion decision strategy |

---

## 📊 Experimental Results

| Model | Accuracy | F1 Score | AUC-ROC |
| --- | --- | --- | --- |
| EfficientNet-RGB (Single-modal) | ~94% | ~94% | >0.97 |
| Flow-ResNet18 (Single-modal) | ~92% | ~92% | >0.96 |
| Multimodal Transformer | ~95% | ~95% | >0.96 |
| **FDFS Ensemble (Ours)** | **~98%** | **~98%** | **>0.99** |

---

## 📁 Project Structure

```text
CrossFusion-Vision/
│
├── checkpoints/                              # Model checkpoint directory
│   └── high_accuracy_training/
│       └── plots/
│
├── config/                                   # Configuration files
│   ├── default.yaml
│   └── train_config.yaml
│
├── data/                                     # Dataset directory
│   └── processed/
│       └── splits/
│           ├── train/
│           ├── val/
│           ├── test/
│           ├── data_info.json
│           └── data_splits.csv
│
├── docs/                                     # Documentation
│   ├── data_structure.md
│   └── model_details.md
│
├── experiments/                              # Experiment outputs
│   ├── alpha_sensitivity/
│   ├── reports/
│   └── results/
│
├── src/                                      # Core source code
│   ├── data_loader/
│   ├── data_preprocessing/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── utils/
│
├── phase1_data_preprocessing.py              # Data balancing
├── phase2_data_split.py                      # Data splitting
├── phase3_rgb_single_modal.py                # RGB single-modal training
├── phase4_multimodal_fusion.py               # Multimodal fusion
├── phase5_backbone_ablation.py               # Backbone ablation
├── phase6_flow_single_modal.py               # Optical flow single-modal training
├── phase7_model_evaluation.py                # Model evaluation
├── phase8_hyperparameter_ablation.py         # Hyperparameter ablation
├── phase9_ensemble_fdfs.py                   # FDFS ensemble
├── phase10_high_accuracy.py                  # High-accuracy fine-tuning
│
├── experiment_alpha_sensitivity.py           # Alpha parameter experiments
├── experiment_flow_params.py                 # Optical flow parameter experiments
├── experiment_dataset_ratio.py               # Data ratio experiments
├── experiment_contribution.py                # Method contribution analysis
├── experiment_validate_100percent.py         # 100% data validation
├── experiment_data_augmentation.py           # Data augmentation experiments
│
├── evaluate_backbone_model.py                # Backbone model evaluation
├── visualize_alpha_results.py                # Alpha result visualization
├── visualize_flow_params.py                  # Optical flow parameter visualization
│
├── requirements.txt                          # Python dependencies
├── README.md                                 # Project documentation
└── LICENSE                                   # MIT License
```

---

## 🚀 Quick Start

### Environment Setup

Using Anaconda:

```bash
# Clone the repository
git clone https://github.com/Knight-Ki/CrossFusion-Vision.git
cd CrossFusion-Vision

# Create Conda environment
conda create -n crossfusion python=3.11.4
conda activate crossfusion

# Install dependencies
pip install -r requirements.txt
```

### Tested Dependencies

| Category | Package | Version |
| --- | --- | --- |
| Python | python | 3.11.4 |
| Deep Learning | torch | 2.0.1 |
| Deep Learning | torchvision | 0.15.2 |
| Scientific Computing | numpy | 1.24.0+ |
| Scientific Computing | scikit-learn | 1.3.0+ |
| Computer Vision | opencv-python | 4.8.0+ |
| Visualization | matplotlib | 3.7.0+ |
| Visualization | seaborn | 0.12.0+ |
| Data Processing | tqdm | 4.65.0 |
| Data Processing | PyYAML | 6.0+ |

---

## 📦 Dataset Preparation

### Download Dataset

**Recommended Source: OpenBayes Public Dataset**

- Dataset Link: [Deepfake Detection Video Recognition Dataset](https://openbayes.com/console/public/datasets/k9JO8VSo5JO/1/overview)
- Dataset Scale:
  - 363 original video clips (28 actors, 16 different scenes)
  - 3,000+ fake videos generated by DeepFake methods
- Usage: After registering on the OpenBayes platform, the dataset can be directly mounted for use in online projects

**Alternative Source: FaceForensics++ Official**

| Source | Link | Description |
| --- | --- | --- |
| FaceForensics++ | [GitHub Official Repository](https://github.com/ondyari/FaceForensics) | Original dataset and processing tools |
| FaceForensics++ (Google Drive) | [Download Link](https://drive.google.com/drive/folders/1PvL1PzT_t9DkyIFkfAK0pSPEXhQj1b8j) | Contains original and manipulated videos |

### Data Organization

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

## 📥 Pretrained Model Weights

> ⏳ Model weights will be open-sourced along with the code after the paper is officially published. Stay tuned.

For early access to model weights for academic research, please contact the authors.

```bash
# Create checkpoint directory
mkdir -p checkpoints/high_accuracy_training
```

---

## ▶️ Running Experiments

### Complete Training Pipeline

```bash
# 1. Data balancing and preprocessing
python phase1_data_preprocessing.py --strategy augment_real

# 2. Data splitting
python phase2_data_split.py --batch_size 8

# 3. Train RGB single-modal model
python phase3_rgb_single_modal.py --model efficientnet --epochs 20 --batch_size 8

# 4. Train optical flow single-modal model
python phase6_flow_single_modal.py --backbone resnet18 --epochs 20 --batch_size 8

# 5. Train multimodal fusion model
python phase4_multimodal_fusion.py --epochs 15 --batch_size 4

# 6. Backbone ablation experiments
python phase5_backbone_ablation.py --backbone efficientnet --epochs 10

# 7. Model evaluation
python phase7_model_evaluation.py --batch_size 4

# 8. FDFS ensemble learning
python phase9_ensemble_fdfs.py --min_accuracy 0.95 --target_accuracy 0.97

# 9. High-accuracy fine-tuning
python phase10_high_accuracy.py \
    --checkpoint checkpoints/multimodal_best.pth \
    --epochs 100 \
    --lr 5e-6
```

### Ablation Experiments

```bash
# Alpha parameter sensitivity analysis
python experiment_alpha_sensitivity.py \
    --alpha_values 0.1 0.2 0.4 0.6 0.8 1.0 \
    --repeats 2

# Optical flow parameter optimization
python experiment_flow_params.py \
    --splits_dir data/processed/splits \
    --max_frames 16

# Data ratio experiments
python experiment_dataset_ratio.py \
    --ratios 0.2 0.4 0.6 0.8 1.0 \
    --runs 5

# Method contribution analysis
python experiment_contribution.py
```

### Visualization

```bash
# Alpha result visualization
python visualize_alpha_results.py

# Optical flow parameter visualization
python visualize_flow_params.py
```

---

## 🔧 Configuration Guide

### Key Hyperparameters

| Parameter | Value | Description |
| --- | --- | --- |
| Learning Rate (RGB Single-modal) | 1e-4 | AdamW optimizer |
| Learning Rate (Multimodal) | 5e-5 | AdamW optimizer |
| Learning Rate (High-accuracy Fine-tuning) | 5e-6 | Very small learning rate |
| Weight Decay (Single-modal) | 1e-4 | Regularization parameter |
| Weight Decay (High-accuracy) | 0.01 | Strong regularization |
| Batch Size | 8 | Adjust based on GPU memory |
| Max Frames | 8 | Frames sampled per video |
| MixUp α | 0.2 | Beta distribution parameter |
| Noise Probability | 0.5 | Data augmentation probability |
| Accuracy Threshold θ | 0.95 | Model filtering threshold |

### Model Selection

| Backbone | Parameters | Use Case |
| --- | --- | --- |
| SimpleCNN | ~5M | Quick experiments |
| ResNet18 | 11M | Moderate accuracy |
| EfficientNet-B0 | 5M | Lightweight high accuracy |

---

## 📝 Script Function Index

| Script | Function |
| --- | --- |
| phase1_data_preprocessing.py | SMART-Balance data balancing strategy |
| phase3_rgb_single_modal.py | RGB single-modal training |
| phase6_flow_single_modal.py | Optical flow generation and training |
| phase4_multimodal_fusion.py | CrossAdaptiveFusion cross-modal fusion |
| phase9_ensemble_fdfs.py | FDFS filtered dynamic fusion decision |
| phase5_backbone_ablation.py | Backbone ablation experiments |
| phase7_model_evaluation.py | Model evaluation and metric computation |
| phase8_hyperparameter_ablation.py | Hyperparameter sensitivity analysis |
| experiment_alpha_sensitivity.py | Alpha fusion weight parameter experiments |
| experiment_flow_params.py | Optical flow parameter optimization experiments |
| experiment_contribution.py | Module contribution analysis |

---

## 🛠️ Frequently Asked Questions

### Out of Memory (OOM)

```bash
# Reduce batch size
python phase4_multimodal_fusion.py --batch_size 2

# Reduce number of frames
python phase4_multimodal_fusion.py --max_frames 4
```

### Dataset Path Issues

```bash
python phase3_rgb_single_modal.py --splits_dir /path/to/data/processed/splits
```

### CUDA Version Incompatibility

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

### Windows Multi-processing Issues

```python
# Set in DataLoader
num_workers = 0   # Must be 0 on Windows
pin_memory = False
```

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [FaceForensics++](https://github.com/ondyari/FaceForensics) - Dataset provider
- [OpenBayes](https://openbayes.com/) - Dataset hosting platform
- [PyTorch](https://pytorch.org/) - Deep learning framework

---

⭐ If this project is helpful to you, feel free to give it a Star!
```