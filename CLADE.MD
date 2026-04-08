# CLADE - CNN Learning for Astronomical Detection of Exoplanets

> Inspired by: *"Exoplanet Detection from Starshade Images using Convolutional Neural Networks"*
> Ahmed, D'Amico, Hu, Damiano — Stanford University / JPL (SPIE 2023)

## Concept

This project implements a **modified U-Net CNN** to detect and localize astronomical objects
in space imagery using a consumer GPU (NVIDIA RTX 3090). The core idea comes from Stanford's
work that showed a CNN can outperform traditional background-subtraction pipelines (SDI, ICA)
for detecting faint exoplanet signals in starshade images — achieving **92.5% precision** and
**92.3% recall** versus 19.7%/22.3% for SDI and 60%/49% for ICA.

### Key Insight from the Paper

Traditional astronomical image processing relies on multi-step pipelines:
1. Background estimation (KLIP, LOCI, ADI/SDI sequences)
2. PSF subtraction
3. Matched filtering / SNR mapping
4. Visual inspection (human-in-the-loop)

The CNN approach **replaces this entire pipeline** with a single end-to-end model that:
- Works on **single images** (no differential imaging sequences needed)
- Directly **regresses object coordinates** (not just classification)
- Runs inference in **~4ms per image** on a consumer GPU
- Eliminates the human-in-the-loop bottleneck

## Architecture

### Modified U-Net for Object Detection

```
Input (64x64x1)
    |
    v
[Encoder Pathway]
    Double Conv Block (64 channels) --> skip connection 1
    MaxPool 2x2
    Double Conv Block (128 channels) --> skip connection 2
    MaxPool 2x2
    Double Conv Block (256 channels) --> skip connection 3
    MaxPool 2x2
    Double Conv Block (512 channels)  -- bottleneck (8x8x512)
    |
    v
[Decoder Pathway]
    Upsample + Concat skip 3
    Double Conv Block (256 channels)
    Upsample + Concat skip 2
    Double Conv Block (128 channels)
    Upsample + Concat skip 1
    Double Conv Block (64 channels)
    |
    v
[Detection Head]
    1x1 Conv --> 3 channels --> Sigmoid
    Output: (p, x, y) per pixel
        p = detection confidence [0, 1]
        x = fractional x-coordinate [0, 1]
        y = fractional y-coordinate [0, 1]
```

- **Double Conv Block**: 3x3 Conv -> BatchNorm -> ReLU -> 3x3 Conv -> BatchNorm -> ReLU
- **Total parameters**: ~6.02 million
- **Depth reduced** from standard U-Net (3 downsamples vs 4) for small input images

### Loss Function

Combined loss for simultaneous localization and confidence:

```
L_total = L_MSE + L_focal

L_MSE = (1/n) * sum(||r_i - r_hat_i||^2)     # location accuracy (true positives only)
L_focal = focal_loss(p, p_hat, gamma=2, alpha=25)  # confidence with class imbalance handling
```

- **Focal loss** (gamma=2.0) down-weights well-classified pixels, focuses on hard examples
- **Alpha=25** compensates for extreme class imbalance (most pixels have no object)
- **MSE** only computed for pixels matching ground truth locations

### Inference Pipeline

1. Forward pass -> 64x64x3 output map
2. Apply sigmoid activation
3. Threshold confidence: keep pixels where p > tau (tau=0.5)
4. Extract (x, y) coordinates from surviving pixels
5. Un-normalize coordinates to absolute pixel positions

## Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA RTX 3090 (24GB VRAM) |
| Framework | PyTorch |
| Training | Adam optimizer, lr=1e-4, batch_size=16, 200 epochs |
| Augmentation | Random flips (H/V), random 90-degree rotations |
| Validation | 8-fold cross validation |

The RTX 3090 has 3x the VRAM of the RTX 2080 Ti used in the original paper, enabling
larger batch sizes, higher resolution inputs, and deeper architectures.

## Datasets

### Training Pipeline (Progressive)

#### Stage 1: Galaxy10 DECaLS (Quick Start)
- **Size**: 17,736 images, 256x256 px, 3 bands (g/r/z), ~2.54 GB
- **Source**: DESI Legacy Imaging Surveys + Galaxy Zoo labels
- **Classes**: 10 galaxy morphology types
- **Format**: Single HDF5 file
- **Download**: `wget https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5`
- **Purpose**: Validate architecture, establish training pipeline

#### Stage 2: Galaxy Zoo Challenge (Scale Up)
- **Size**: 61,578 images, 424x424 px, ~4 GB
- **Source**: SDSS imaging + Galaxy Zoo vote fractions
- **Labels**: 37 continuous morphological probabilities (regression targets)
- **Download**: Via Kaggle CLI
- **Purpose**: Multi-task regression training, closer to detection task

#### Stage 3: GalaxiesML (Production)
- **Size**: 286,401 images, 5 bands (g/r/i/z/y), 64x64 or 127x127 px, ~116 GB
- **Source**: Hyper Suprime-Cam Survey PDR2
- **Labels**: Spectroscopic redshifts, photometry, Sersic indices, ellipticity
- **Download**: Zenodo (DOI: 10.5281/zenodo.11117528)
- **Purpose**: Full-scale multi-band training with rich ground truth

### Data Augmentation Strategy
- Random horizontal/vertical flips
- Random 90-degree rotations
- Photometric augmentation (brightness, contrast jitter)
- Noise injection (Poisson noise to simulate detector characteristics)

## Project Structure

```
life/
├── CLADE.MD                    # This file
├── data/
│   ├── raw/                    # Downloaded datasets
│   ├── processed/              # Preprocessed/normalized images
│   └── download_datasets.py    # Dataset download script
├── src/
│   ├── model/
│   │   ├── unet.py             # Modified U-Net architecture
│   │   ├── loss.py             # Focal + MSE combined loss
│   │   └── inference.py        # Inference pipeline with thresholding
│   ├── data/
│   │   ├── dataset.py          # PyTorch Dataset classes
│   │   └── augmentation.py     # Data augmentation transforms
│   └── train.py                # Training loop with k-fold CV
├── notebooks/
│   └── exploration.ipynb       # Dataset exploration and visualization
├── configs/
│   └── default.yaml            # Hyperparameter config
├── checkpoints/                # Saved model weights
└── results/                    # Evaluation outputs, plots
```

## Evaluation Metrics

Following the original paper:

| Metric | Definition | Paper Baseline |
|--------|-----------|----------------|
| Precision | TP / (TP + FP) | 0.925 +/- 0.012 |
| Recall | TP / (TP + FN) | 0.923 +/- 0.018 |
| Mean L2 Error | Avg pixel distance of true positives | 0.584 +/- 0.017 px |

True positive criteria: detection within 2 pixels of ground truth signal.

## Roadmap

- [ ] **Phase 1 - Data Pipeline**: Download Galaxy10, build DataLoader, verify GPU training
- [ ] **Phase 2 - Architecture**: Implement modified U-Net with 3-channel detection head
- [ ] **Phase 3 - Training**: Train on Galaxy10 with k-fold CV, tune focal loss hyperparameters
- [ ] **Phase 4 - Scale**: Move to Galaxy Zoo (61K images) and GalaxiesML (286K images)
- [ ] **Phase 5 - Evaluation**: Precision/recall/L2 benchmarks, feature map visualization
- [ ] **Phase 6 - Extend**: Experiment with deeper architectures leveraging RTX 3090 VRAM

## References

1. Ahmed, Z., D'Amico, S., Hu, R., Damiano, M. "Exoplanet Detection from Starshade Images
   using Convolutional Neural Networks." SPIE 2023.
2. Ronneberger, O., Fischer, P., Brox, T. "U-Net: Convolutional Networks for Biomedical
   Image Segmentation." 2015.
3. Lin, T-Y., et al. "Focal Loss for Dense Object Detection." 2020.
4. Ribera, J., et al. "Locating Objects Without Bounding Boxes." CVPR 2019.
5. Walmsley, M., et al. "Galaxy Zoo DECaLS." Galaxy Zoo Data Portal.
