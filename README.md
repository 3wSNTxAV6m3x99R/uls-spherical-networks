# Uniform Latitudinal Seeding (ULS)

This repository contains the official, anonymous implementation of the **Uniform Latitudinal Seeding (ULS)** framework for Spherical Convolutional and Prototype Networks.

## 📂 Repository Structure
* `uls_seeding.py`: Implements analytical coordinate seed generation (Proposition 1) and deterministic prototype initialization (Theorem 1).
* `spherical_cnn.py`: Implements the deep Algebraic Spherical Convolution architecture and embedding backbone (Lemma 1, Theorem 2).
* `projections.py`: Implements the high-dimensional scaling functionality using isometric random projections (Remark 3).
* `train_few_shot.py`: Simulates the complete episodic few-shot classification training pipeline on CUB-200.
* `ablation_study.py`: Executes the empirical verification of target dimensionality versus distortion error (Table 3).

## ⚙️ Prerequisites & Environment Setup
The code is designed to run on standard PyTorch configurations. We recommend using Python 3.10+ and a CUDA-enabled GPU. 

To install the mathematical and deep learning dependencies, execute:
```bash
pip install torch>=2.0.0 numpy>=1.22.0 scipy>=1.7.0
```

## 📊 Dataset Preparation
Before running the few-shot experiments, ensure the **CUB-200-2011** dataset is structured correctly.
* Download the dataset from the official source.
* Place the extracted images under a `./data/CUB_200_2011/` directory (or modify the data path argument inside `train_few_shot.py`).
*(Note: A minimal synthetic data generator is embedded inside the scripts to allow structural testing without the full dataset setup).*

## 🚀 How to Run Experiments

### 1. Execute Backbone Verification and Training Simulation
To run the full model instantiation, execute the forward/backward passes, and verify gradient uniformity bounds (Theorem 2), execute:
```bash
python train_few_shot.py --dataset cub200 --gpu 0
```
*Expected output: Training loss convergence logs matching the trajectories in Figure 4(b).*

### 2. Replicate High-Dimensional Scaling Ablation Study
To verify the structural compression properties of the Johnson-Lindenstrauss projections and regenerate the validation metrics presented in Table 3 (Section 3.3), execute:
```bash
python ablation_study.py
```
*Expected output: A printed terminal table containing the empirical distortion error ($\epsilon_{emp}$) for dimensions $d \in \{128, 256, 512, 768\}$.*

## 💻 Hardware Requirements
* **Minimum configuration:** Standard CPU/GPU for testing structural integrity via `ablation_study.py`.
* **Recommended configuration:** For full episodic training on CUB-200, a CUDA-compatible GPU with at least 12GB VRAM is recommended to match the reported batch properties.