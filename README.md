# PhysWave

**Lightweight Wavelet-Frequency Feature Extraction for Cross-Modal Underwater Acoustic Fish Recognition**

> Improving the CMAF framework by replacing its visual and signal branches with a Haar DWT + SE lightweight CNN (VisualDWANet) and an STFT + 2D CNN signal encoder (SignalTFNet).

---

## Highlights

- **+3.29 pp accuracy** (87.65% → 90.94%) and **+4.30 pp macro-F1** (83.92% → 88.22%) over the CMAF baseline
- **73% fewer parameters** (18.8M → 5.0M) and **94% fewer FLOPs** (957M → 55M)
- Signal branch contribution confirmed via Fisher discriminant analysis (ratio improved 26.5×)
- Robust to Gaussian noise down to 0 dB SNR (only 0.45 pp accuracy degradation)

## System Overview

PhysWave operates as the recognition stage (Stage 3) in a three-stage pipeline for DIDSON sonar fish classification:

```
Stage 1: Target Strength Generator (Python)
   DIDSON annotations → K-means brightness extraction → DNN-based TS prediction
   
Stage 2: Sonar Emulator (MATLAB)
   TS values + fish locations → Physics-based sonar simulation (100 kHz, multipath)
   → 300-d synthetic acoustic signal
   
Stage 3: PhysWave Recognition Model (this work)
   Image (40×40×3)  → VisualDWANet  → 512-d  ─┐
                                                ├→ Cross-Modal Fusion → Classification
   Signal (300-d)   → SignalTFNet   → 300-d  ─┘
```

Stages 1–2 follow the procedure established in the [CMAF paper](https://doi.org/10.1016/j.inffus.2023.101847) and are included in `upstream/` for reproducibility. **Our contribution is Stage 3 only.**

## Architecture

### VisualDWANet (Visual Branch)
Replaces VGG16 (14.7M params) with a lightweight pipeline (0.5M params):
1. **Haar DWT** — fixed 2×2 wavelet filters decompose each RGB channel into 4 sub-bands (LL, LH, HL, HH), producing 12 channels at half resolution
2. **SE Attention** — squeeze-and-excitation learns adaptive sub-band weighting
3. **Lightweight CNN** — 3-layer Conv2D (64→128→256) with LeakyReLU, SpatialDropout, GAP → 512-d

### SignalTFNet (Signal Branch)
Replaces raw 300-d pass-through (no feature extraction) with a learned time-frequency encoder:
1. **STFT** — Short-Time Fourier Transform (n_fft=32, hop=8) converts 300-d signal to 17×34 magnitude spectrogram
2. **SpecAugment** — random frequency/time masking during training
3. **2D CNN** — 3-layer Conv2D (32→64→128) with MaxPool → 300-d

### Shared Components (unchanged from CMAF)
- Cross-modal fusion (self-attention + cross-attention)
- Complementary masking strategy
- Three-path classification with MBFL loss

## Project Structure

```
PhysWave/
├── physwave/                          # Core recognition model (Stage 3)
│   ├── model.py                       #   VisualDWANet, SignalTFNet, PhysWaveModel
│   ├── train.py                       #   Training script with full pipeline
│   ├── layers/                        #   Cross-modal fusion layers (from CMAF)
│   │   ├── cross_modal_fusion.py
│   │   ├── feature_mining.py
│   │   └── masking_strategy.py
│   └── functions/                     #   Data loading, loss, utilities
│       ├── split_data.py
│       ├── dataloader.py
│       ├── loss_function.py
│       └── plot.py
├── upstream/                          # Data generation pipeline (Stages 1-2)
│   ├── target_strength_generator/     #   Stage 1: TS prediction (Python)
│   │   ├── main.py
│   │   ├── predictor.py
│   │   └── tools/
│   └── sonar_emulator/                #   Stage 2: Sonar simulation (MATLAB)
│       ├── main.m
│       ├── sonar_emulator.m
│       ├── channel_model.m
│       └── helperSphericalProjector.m
├── requirements.txt
└── README.md
```

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA (RTX 4090 tested)
- TensorFlow 2.15–2.18

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/PhysWave.git
cd PhysWave
pip install -r requirements.txt
```

### Dataset Setup

1. Download the [Annotated DIDSON Fishery Dataset](https://doi.org/10.6084/m9.figshare.12851927)
2. Run the upstream pipeline (Stages 1–2) to generate acoustic signals, or use pre-generated CSV files
3. Place the output CSV files in `dataset/`:

```
dataset/
├── smbass_output_1fish.csv
├── carp_output_1fish.csv
├── walleye_output_1fish.csv
├── sucker_output_1fish.csv
├── lamprey_output_1fish.csv
└── pike_output_1fish.csv
```

Each CSV contains: `[image_path, signal_dim_0, signal_dim_1, ..., signal_dim_300]`

### Training

```bash
cd physwave
python -u train.py
```

Training takes approximately 19–23 hours on a single RTX 4090 with AMP (mixed_float16).

Key hyperparameters (all defined in `train.py`):

| Parameter | Value |
|---|---|
| Optimizer | AdamW (lr=1e-4, wd=5e-4) |
| Schedule | Warmup(10ep) + Cosine Annealing |
| Batch size | 32 |
| Max epochs | 350 (EarlyStopping patience=50) |
| Mixup α | 0.2 |
| Label smoothing | 0.1 |
| SWA start | Epoch 220 |
| Seed | 10 |

### Inference

After training, the best model weights are saved to `best_model_weights.weights.h5`. The script automatically evaluates on the test set and prints per-class metrics.

## Results

### Main Comparison (seed=10, test set n=5,740)

| Model | Accuracy | Macro-F1 | Balanced Acc | Params | FLOPs |
|---|---|---|---|---|---|
| M0 (CMAF baseline) | 87.65% | 83.92% | 84.77% | 18.8M | 957M |
| **M3 (PhysWave)** | **90.94%** | **88.22%** | **88.52%** | **5.0M** | **55M** |
| **Δ** | **+3.29** | **+4.30** | **+3.75** | **−73%** | **−94%** |

### Per-class F1

| Class | M0 | M3 | Δ |
|---|---|---|---|
| Smbass | 78.4% | 81.0% | +2.6 |
| Carp | 87.7% | 90.1% | +2.4 |
| Walleye | 90.5% | 92.1% | +1.6 |
| Sucker | 91.0% | 93.3% | +2.3 |
| **Lamprey** | 80.8% | **90.7%** | **+9.9** |
| **Pike** | 75.0% | **82.1%** | **+7.1** |

### Multi-seed Validation (seeds 10, 42, 123)

| Model | Accuracy (mean±std) | Macro-F1 (mean±std) |
|---|---|---|
| M0 (baseline) | 88.48 ± 0.59% | — |
| **M3 (PhysWave)** | **90.72 ± 0.32%** | — |

PhysWave consistently outperforms the baseline across all seeds with lower variance.

## Upstream Pipeline

The `upstream/` directory contains the data generation pipeline from the original CMAF work:

### Stage 1: Target Strength Generator

```bash
cd upstream/target_strength_generator
# Edit PATH in main.py to point to your DIDSON dataset
python main.py
```

Requires: Python 3.x, TensorFlow, scikit-learn, OpenCV, pandas

### Stage 2: Sonar Emulator

```matlab
% In MATLAB (R2022b+ with Phased Array System Toolbox)
cd upstream/sonar_emulator
% Edit PATH in main.m to point to your dataset
main
```

Sonar parameters: fc=100 kHz, channel depth=30m, propagation speed=1520 m/s, rectangular pulse waveform.

## Citation

If you use this code, please cite:

```bibtex
@article{physwave2026,
  title={PhysWave: Lightweight Wavelet-Frequency Feature Extraction for Cross-Modal Underwater Acoustic Fish Recognition},
  author={Your Name},
  journal={Engineering Applications of Artificial Intelligence},
  year={2026},
}
```

## Acknowledgements

This work builds upon the [CMAF framework](https://doi.org/10.1016/j.inffus.2023.101847). The cross-modal fusion layer, masking strategy, and MBFL loss function in `physwave/layers/` are adapted from the original CMAF implementation. The upstream data generation pipeline (`upstream/`) follows the CMAF paper's procedure.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
