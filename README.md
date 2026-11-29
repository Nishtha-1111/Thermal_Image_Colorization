# Thermal Image Colorization using Gated U-Net

A PyTorch deep learning framework for translating nighttime thermal infrared imagery into realistic full-color visible (RGB) images in real time.

---

## Project Overview

In low-light and nighttime environments, standard optical sensors fail, whereas long-wave infrared (thermal) cameras clearly detect human subjects via emitted body heat. However, thermal sensors produce single-channel intensity maps lacking natural color and chromatic detail.

This project implements a generative deep learning pipeline to reconstruct three-channel RGB imagery from single-channel thermal inputs:

```
[Thermal Input (1-channel)] ---> [Gated U-Net Generator] ---> [Colorized RGB Output (3-channel)]
```

---

## Motivation and Methodology

- **The Problem:** Standard U-Net architectures connect the encoder directly to the decoder via unweighted skip connections. In thermal-to-visible translation, this indiscriminately propagates thermal background noise (such as residual ground heat and warm engines) into the synthesis path, causing spatial blur and color bleed artifacts around pedestrians.
- **The Solution:** We introduce **Spatial Attention Gates** into the skip connections. These gates utilize high-level decoder features as gating signals to selectively suppress irrelevant thermal background clutter and highlight salient pedestrian silhouettes prior to feature concatenation.
- **Supervision:** The network is trained with a composite structural loss combining pixel-level L1 loss, Multi-Scale SSIM (MS-SSIM), Sobel gradient edge loss, and color distribution regularization.

---

## Key Benchmark Results

All four ablation models (E1–E4) were trained for 100 epochs on LLVIP (10,823 training pairs) and evaluated on two benchmarks:

### 1. LLVIP Test Set (3,463 withheld nighttime images)

| Model | Architecture | Sobel Loss | Params | RGB PSNR | RGB SSIM | Gray PSNR | Gray SSIM | Edge F1 | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | Standard U-Net | No | 54.41M | **13.9750** | 0.2319 | **14.3700** | 0.2752 | 0.2337 | 13.34 ms |
| **E2** | Standard U-Net | Yes | 54.41M | 13.4603 | 0.2196 | 13.7866 | 0.2596 | 0.2363 | **7.02 ms** |
| **E3** | Gated U-Net | No | 55.55M | 13.2850 | 0.2335 | 13.6330 | 0.2757 | 0.2016 | 8.26 ms |
| **E4 (Proposed)** | **Gated U-Net** | **Yes** | **55.55M** | 13.6908 | **0.2347** | 14.1556 | **0.2770** | **0.2450** | 8.16 ms |

### 2. KAIST Zero-Shot Cross-Dataset (1,000 unseen images)

| Model | Architecture | Sobel Loss | RGB PSNR | RGB SSIM | Gray PSNR | Gray SSIM | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | Standard U-Net | No | 12.9766 | 0.3294 | 12.8426 | 0.3409 | 7.08 ms |
| **E2** | Standard U-Net | Yes | 12.8961 | 0.3185 | 12.7353 | 0.3266 | **6.95 ms** |
| **E3** | Gated U-Net | No | 12.5694 | **0.3470** | 12.4135 | **0.3584** | 8.35 ms |
| **E4 (Proposed)** | **Gated U-Net** | **Yes** | **13.4954** | 0.3465 | **13.4202** | 0.3571 | 8.28 ms |

* **Highest Structural & Boundary Fidelity:** E4 achieves the best RGB SSIM (`0.2347`), Grayscale SSIM (`0.2770`), and Edge F1 (`0.2450`, `+21.54%` over E3 and `+4.86%` over E1) on LLVIP, with only **+2.10%** parameter overhead.
* **Strong Zero-Shot Generalization:** On unseen KAIST sensors, E4 delivers the highest RGB PSNR (`13.4954 dB`, `+4.00%` over E1 / `+4.65%` over E2) and `+8.78%` higher RGB SSIM than E2 without fine-tuning.

---

## Project Structure

```text
├── configs/                  # Experiment configuration files (YAML)
│   ├── E1_baseline.yaml      # Baseline U-Net (L1 loss)
│   ├── E2_sobel.yaml         # Baseline U-Net + Sobel edge loss
│   ├── E3_gated.yaml         # Gated U-Net (L1 loss)
│   └── E4_proposed.yaml      # Proposed Gated U-Net + Multi-Scale Structural loss
├── datasets/                 # Dataset split indices
│   └── llvip_pairs.csv
├── results/                  # Benchmark evaluation summaries
│   ├── four_model_comparison.csv
│   ├── llvip_evaluation_summary.json
│   └── kaist_zero_shot_summary.json
├── src/                      # Core implementation
│   ├── attention_gate.py     # Additive Spatial Attention Gate module
│   ├── dataset.py            # Dataset loading and transforms
│   ├── evaluate_kaist.py     # KAIST zero-shot evaluation pipeline
│   ├── evaluate_models.py    # LLVIP evaluation pipeline (PSNR, SSIM, Edge F1)
│   ├── gated_models.py       # Proposed Gated U-Net generator
│   ├── losses.py             # Multi-scale structural and edge losses
│   ├── models.py             # Baseline U-Net and PatchGAN discriminator
│   └── train_experiment.py   # Training script with validation and checkpointing
├── requirements.txt          # Dependencies
└── README.md
```

---

## Installation and Usage

### 1. Requirements

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 2. Evaluate Models on LLVIP

Evaluate the models on the 3,463 withheld LLVIP test images to report PSNR, SSIM, Edge F1, and latency:

```bash
python src/evaluate_models.py
```

### 3. Zero-Shot Evaluation on KAIST

Evaluate cross-dataset generalization on KAIST:

```bash
python src/evaluate_kaist.py --kaist_dir KAIST
```

### 4. Training from Scratch

To train the proposed Gated U-Net model:

```bash
python src/train_experiment.py --exp E4
```

To resume training from an existing checkpoint:

```bash
python src/train_experiment.py --exp E4 --resume
```
