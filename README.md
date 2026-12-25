<div align="center">

# Multi-Label Retinal Disease Screening from a Single Fundus Image Using Deep Learning with Cross-Dataset Validation

**A multi-label retinal screening study comparing CNNs and Transformers through cross-dataset evaluation, probability calibration, Grad-CAM interpretability, and Monte Carlo Dropout.**

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Albumentations](https://img.shields.io/badge/Albumentations-2E7D32?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Proposed Architecture: EfficientNet-B4 + CBAM + Label Correlation Head](#proposed-architecture-efficientnet-b4--cbam--label-correlation-head)
- [Tech Stack](#tech-stack)
- [Datasets & External Evaluation Protocol](#datasets--external-evaluation-protocol)
- [Reproducibility & Experiment Configuration](#reproducibility--experiment-configuration)
- [Experimental Results](#experimental-results)
- [Per-Class AUC Breakdown](#per-class-auc-breakdown)
- [Calibration & Ablation Study](#calibration--ablation-study)
- [Figures Gallery](#figures-gallery)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Single-Image Inference](#single-image-inference)
- [Limitations & Clinical Disclaimer](#limitations--clinical-disclaimer)
- [References](#references)
- [License](#license)

---

## Overview

Most automated retinal screening projects classify a single disease and evaluate only on internal splits of one archive. In clinical settings, however, patients often present with multiple co-existing retinal findings, and models encounter different cameras, lighting conditions, and grading protocols than those seen during training.

In this project, we implement and evaluate a multi-label deep learning pipeline in a single standalone notebook ([`notebook.ipynb`](notebook.ipynb)). Four architectures—`ResNet-50`, `DenseNet-121`, `Swin Transformer`, and `EfficientNet-B4 + CBAM + LabelCorrelationHead`—are trained under a **fixed-budget comparison** (`12` epochs, `224 × 224`) using class-balanced binary cross-entropy loss. Grad-CAM visualizations are generated for the `EfficientNet-B4 + CBAM + LabelCorrelationHead` model for qualitative inspection, while Monte Carlo dropout (`T = 20`) is used to estimate prediction variability across all four models.

To measure generalization beyond the training distribution, every trained checkpoint is evaluated **zero-shot** on the multi-center **ODIR-5K** dataset with no fine-tuning and no target-dataset threshold tuning.

---

## Proposed Architecture: EfficientNet-B4 + CBAM + Label Correlation Head

The diagram below illustrates the `EfficientNet-B4 + CBAM + LabelCorrelationHead` model. The same preprocessing, loss function, optimizer, Monte Carlo dropout, and `RFMiD → ODIR-5K` evaluation protocol are applied to the three baseline architectures.

![EfficientNet-B4 + CBAM Architecture](results/figures/architecture_diagram_horizontal.png)

### Component Summary

- **Backbone (`EfficientNet-B4`):** Feature-extraction mode (`global_pool=""`), outputting a `1,792`-channel spatial feature map.
- **Attention (`CBAM`):** Sequential channel attention and `7 × 7` spatial attention applied directly to the backbone feature map.
- **Projection:** `GlobalAvgPool → Dropout(0.3) → Linear(1792, 256) → LayerNorm(256) → GELU → Dropout(0.3)`.
- **Label Correlation Head (`LCH`):** Custom multi-label head with a fixed architectural design and **learnable label-context mixing parameters**. Below, tables abbreviate `EfficientNet-B4 + CBAM + LabelCorrelationHead` as **`EfficientNet-B4 + CBAM + LCH`**. Given projection embedding $e \in \mathbb{R}^{256}$ and $C = 6$ modeled classes:
  $$z_0 = W_c e + b_c \in \mathbb{R}^{C}, \qquad c = \sigma(z_0)\,\sigma(M) \in \mathbb{R}^{C}, \qquad z = z_0 + \alpha \cdot g(c)$$
  - **Matrix multiplication:** $\sigma(z_0)\,\sigma(M)$ multiplies the probability vector $\sigma(z_0) \in \mathbb{R}^{1 \times C}$ by the sigmoid-transformed learnable matrix $A = \sigma(M) \in (0, 1)^{C \times C}$. *(Note: this acts as a learnable label-context mixing layer; without matrix analysis or post-hoc clinical validation, its entries should not be interpreted as validated clinical disease correlations.)*
  - **Initialization:** $M$ is initialized to $0.5\,I$, so $A = \sigma(M)$ starts with diagonal entries $\sigma(0.5) \approx 0.6225$ and off-diagonal entries $\sigma(0) = 0.5000$ (a dense initial mixing matrix with a small diagonal preference; it is not identity-initialized or row-normalized). The entries of $M$ are unconstrained trainable parameters, while $A = \sigma(M)$ remains bounded in $(0, 1)$.
  - **Gate network $g(\cdot)$:** Two-layer MLP `Linear(C, C) → GELU → Dropout(0.3) → Linear(C, C)` that transforms the propagated label context $c$ into a residual logit adjustment.
  - **Residual scale $\alpha$:** Learnable scalar parameter initialized to `0.2` for stable optimization.

### Baseline Architectures

- **`ResNet-50` (`24.03M` params):** Pretrained `TorchVision` weights with head `Dropout(0.3) → Linear(2048, 256) → ReLU → Dropout(0.3) → Linear(256, 6)`.
- **`DenseNet-121` (`7.22M` params):** Pretrained `TorchVision` weights with head `Dropout(0.3) → Linear(1024, 256) → ReLU → Dropout(0.3) → Linear(256, 6)`.
- **`Swin Transformer` (`27.52M` params):** Pretrained `timm` `swin_tiny_patch4_window7_224` (`drop_rate=0.3`) with head `Dropout(0.3) → Linear(768, 6)`.

---

## Tech Stack

| Category | Technology | Role |
| :--- | :--- | :--- |
| **Language** | Python | Core implementation |
| **Deep Learning** | PyTorch + CUDA | Training, AMP mixed precision, `fp32` evaluation, autograd |
| **Vision Models** | TorchVision / `timm` | Pretrained `ResNet-50`, `DenseNet-121`, `Swin-Tiny`, `EfficientNet-B4` |
| **Augmentation** | Albumentations | Geometric & photometric fundus augmentations |
| **Image Processing** | OpenCV / Pillow | Image I/O, `224 × 224` cache generation, Grad-CAM blending |
| **Metrics & Evaluation** | scikit-learn | ROC-AUC, Average Precision (mAP), Macro-F1, Precision, Recall, Confusion Matrices |
| **Numerical & Tabular** | NumPy / Pandas | Label parsing, statistics, structured metrics output |
| **Visualization** | Matplotlib | Training curves, ROC/PR curves, comparison bars, Grad-CAM & uncertainty plots |
| **Environment** | Jupyter Notebook | Single self-contained executable notebook |

---

## Datasets & External Evaluation Protocol

### Dataset Splits

| Dataset | Source | Role | Images | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **RFMiD** | [Kaggle](https://www.kaggle.com/datasets/andrewmvd/retinal-disease-classification) | Train / Val / Internal Test | **3,200** | Official splits: `1,920` Train / `640` Val / `640` Test (`45` disease columns; `6` modeled) |
| **ODIR-5K** | [Kaggle](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) | External Zero-Shot Evaluation | **6,392** | Preprocessed labeled eye images across `3,358` unique patient IDs in `full_df.csv` |

### Modeled Classes & Predefined Label Correspondences

| RFMiD Code | Condition | RFMiD Train / Val / Test | ODIR-5K Column | Relationship |
| :---: | :--- | :---: | :---: | :--- |
| `DR` | Diabetic Retinopathy | `376 / 132 / 124` | `D` | Direct correspondence |
| `ARMD` | Age-Related Macular Degeneration | `100 / 38 / 31` | `A` | Direct correspondence |
| `MH` | Media Haze | `317 / 102 / 104` | — | Internal only |
| `DN` | Drusen | `138 / 46 / 46` | — | Internal only |
| `MYA` | Myopia | `101 / 34 / 32` | `M` | Direct correspondence |
| `ODC` | Optic Disc Cupping | `282 / 72 / 91` | `G` | **Proxy mapping** |

**Why only 6 RFMiD classes?** All 45 RFMiD disease columns fall into **mutually exclusive** categories, with exclusions applied in the order listed below:
- **6 modeled** (`DR`, `ARMD`, `MH`, `DN`, `MYA`, `ODC`): each has `>= 100` training, `>= 34` validation, and `>= 31` test positives.
- **9 excluded** for having zero test positives (`ODPM, MNF, CRAO, PTCR, MCA, VS, BRAO, PLQ, HPED`).
- **29 excluded** among the remaining labels for having `< 100` training positives (including `CWS` with `3` train positives and `HR` with `0` train / `0` val positives).
- **1 excluded** (`TSLN`, Tessellation, `186 / 65 / 53`): omitted as a predefined target-set design choice rather than a universally consistent clinical taxonomy.

**ODIR-5K image-level label protocol:** This benchmark evaluates `full_df.csv`, where each row corresponds to a single preprocessed eye image (`filename`, e.g., `0_left.jpg`, `0_right.jpg`) and carries the dataset-supplied multi-label columns (`N, D, G, C, A, H, M, O`). All `6,392` files are checked for existence before evaluation (zero missing images). Note that in the original ODIR-2019 release, diagnostic labels were annotated at the patient level; propagating them to individual eye rows introduces label noise whenever only one eye exhibits the condition. **The external evaluation is image-level, not patient-level:** multiple eye images may belong to the same patient (`6,392` images across `3,358` unique patient IDs), so the reported image count does not represent an equivalent number of independent patient observations.

**Justification and caveat for `ODC → G`:** Optic disc cupping (`ODC`) in RFMiD is a key structural feature commonly associated with glaucoma, making ODIR-5K's glaucoma label (`G`) the closest available external counterpart. However, `ODC` and `G` are **not** clinically equivalent—optic disc cupping can occur in non-glaucomatous conditions—so external performance on `ODC → G` must be interpreted strictly as a **proxy correspondence**, not a direct clinical equivalence.

---

## Reproducibility & Experiment Configuration

All training and evaluation settings are defined directly inside [`notebook.ipynb`](notebook.ipynb) (Sections 1–5):

| Setting | Value |
| :--- | :--- |
| **Random Seed** | `42` (Python, NumPy, PyTorch CPU & CUDA) |
| **Input Resolution** | `224 × 224 × 3` (ImageNet mean/std normalization) |
| **Training Augmentations** | `HorizontalFlip(0.5)`, `VerticalFlip(0.3)`, `RandomRotate90(0.3)`, `ShiftScaleRotate(±15°, 0.05/0.10, p=0.5)`, `ColorJitter(p=0.5)`. *Geometric flips and 90° rotations are used as image-level robustness augmentations; their clinical validity was not independently assessed.* |
| **Loss Function** | Class-balanced `BCEWithLogitsLoss`, $w_i = \min(\text{neg}_i / \text{pos}_i,\, 10.0)$ computed on RFMiD train only |
| **Optimizer & Scheduler** | `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `CosineAnnealingLR` (`T_max=12`, `eta_min=1e-6`) |
| **Batch Size / Epochs** | `16` / `12` epochs (fixed-budget comparison), gradient clipping `max_norm=2.0` |
| **Precision** | AMP (`fp16`) during training; **`fp32`** during validation and test evaluation |
| **Pretrained Weights** | `TorchVision` `DEFAULT` (`ResNet-50`, `DenseNet-121`) · `timm` (`swin_tiny_patch4_window7_224`, `efficientnet_b4`) |
| **Checkpoint Selection** | Best epoch selected strictly by **RFMiD validation Mean ROC-AUC** (`fp32`) |
| **Threshold Protocol** | Single global threshold $t^* \in [0.20, 0.80]$ (step `0.025`) maximizing Macro-F1 on **RFMiD validation only**, then applied **untouched** to RFMiD test and External Zero-Shot Evaluation (ODIR-5K) |
| **Metric Definitions** | **AUC & mAP:** computed independently per class and macro-averaged across evaluated classes (`6` on RFMiD; `4` on ODIR-5K). **Macro-F1:** computed per class at the model's global threshold $t^*$ and averaged equally across evaluated classes. **Label Acc:** element-wise binary accuracy `(preds == labels).mean()` across all `(image, class)` pairs (not strict exact-match subset accuracy); *reported as a supplementary metric only and should be interpreted alongside Macro-F1, mAP, and per-class AUC because negative labels dominate.* |
| **MC Dropout (`T = 20`)** | Keeps `nn.Dropout*` layers active while keeping `BatchNorm`/`LayerNorm` in eval mode. **MC Std** is the mean predictive standard deviation across all evaluated `(image, class)` predictions (`640 × 6 = 3,840` on RFMiD test). Binary entropy is computed from the mean probability across `T` passes. |
| **Hardware** | NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB` VRAM), Windows 11, Python `3.11` |

*Note:* RFMiD's official splits are used as provided. Independent patient-level deduplication was not performed beyond the supplied split files.

---

## Experimental Results

Metrics below are recorded from the executed [`notebook.ipynb`](notebook.ipynb) run (`fp32` evaluation) and stored in [`results/metrics.json`](results/metrics.json). **ODIR-5K F1 uses each model's RFMiD-validation threshold untouched** (strict zero-shot evaluation; no ODIR-based training, fine-tuning, or threshold selection). Because all four models share a fixed 12-epoch, `224 × 224` budget, this is a **controlled fixed-budget comparison**, not a bound on each architecture's maximum achievable performance.

| Model | Params | Best Ep | RFMiD AUC | RFMiD mAP | RFMiD F1 (`t*`) | `t*` | RFMiD Label Acc | RFMiD Test MC Std (`T=20`) | ODIR-5K AUC (4-cls) | ODIR-5K mAP | ODIR-5K F1 (RFMiD `t*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | 24.03M | 12 | `0.9348` | `0.7328` | `0.6573` | `0.700` | `93.46%` | `0.0264` | `0.7556` | `0.3876` | `0.3075` |
| **DenseNet-121** | **7.22M** | 11 | **`0.9476`** | **`0.7701`** | **`0.6976`** | `0.575` | `93.46%` | `0.0347` | `0.7542` | `0.3699` | `0.2954` |
| **Swin Transformer** | 27.52M | 11 | `0.9402` | `0.7267` | `0.6582` | `0.800` | **`93.85%`** | **`0.0211`** | **`0.7743`** | **`0.4153`** | **`0.3391`** |
| **EfficientNet-B4 + CBAM + LCH** | 18.41M | 10 | `0.9066` | `0.6533` | `0.5945` | `0.550` | `90.47%` | `0.0455` | `0.7029` | `0.2791` | `0.2302` |

### Summary of Findings

- **Best In-Domain Performance:** **`DenseNet-121`** (`0.9476` RFMiD AUC, `0.7701` mAP, `0.6976` Macro-F1) with the smallest parameter count (`7.22M`).
- **Best Cross-Dataset Predictive Performance and Selected Calibration Metrics:** **`Swin Transformer`** achieved the highest ODIR-5K AUC (`0.7743`), mAP (`0.4153`), and Macro-F1 (`0.3391`), as well as the lowest RFMiD pooled ECE (`0.0433`), RFMiD Brier (`0.0558`), ODIR macro ECE (`0.1438`), and ODIR Brier (`0.1401`) among the four `224 × 224` models (see [Calibration & Ablation Study](#calibration--ablation-study)). It also recorded the lowest mean MC Dropout standard deviation (`0.0211`) and higher mean variability on incorrect than correct RFMiD test predictions (`0.0744` vs. `0.0176`).
- **Residual Baseline:** **`ResNet-50`** reached `0.9348` RFMiD AUC and `0.7556` ODIR-5K AUC.
- **Attention + Correlation Head:** **`EfficientNet-B4 + CBAM + LabelCorrelationHead`** achieved `0.9066` RFMiD AUC and `0.9933` AUC on Myopia (`MYA`), though trailing `DenseNet-121` and `Swin Transformer` under the identical 12-epoch `224 × 224` schedule.

---

## Per-Class AUC Breakdown

### RFMiD Internal Test Set (`n = 640`)

| Model | `DR` | `ARMD` | `MH` | `DN` | `MYA` | `ODC` | **Mean AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | **`0.9760`** | `0.9412` | `0.9670` | `0.8386` | `0.9913` | `0.8950` | `0.9348` |
| **DenseNet-121** | `0.9721` | **`0.9577`** | `0.9649` | `0.8710` | `0.9887` | **`0.9309`** | **`0.9476`** |
| **Swin Transformer** | `0.9752` | `0.9506` | `0.9683` | **`0.8764`** | `0.9802` | `0.8904` | `0.9402` |
| **EfficientNet-B4 + CBAM + LCH** | `0.9404` | `0.9354` | **`0.9687`** | `0.7690` | **`0.9933`** | `0.8330` | `0.9066` |

### External Zero-Shot Evaluation (ODIR-5K, `n = 6,392`)

| Model | `DR→D` | `ARMD→A` | `MYA→M` | `ODC→G` *(proxy)* | **Mean AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | `0.5614` | `0.7439` | `0.9399` | `0.7770` | `0.7556` |
| **DenseNet-121** | `0.5504` | `0.7484` | `0.9324` | **`0.7856`** | `0.7542` |
| **Swin Transformer** | **`0.6147`** | **`0.7694`** | **`0.9501`** | `0.7629` | **`0.7743`** |
| **EfficientNet-B4 + CBAM + LCH** | `0.5651` | `0.6624` | `0.9155` | `0.6687` | `0.7029` |

---

## Calibration & Ablation Study

Follow-up experiments are reproducible via [`scripts/run_ablation_and_calibration.py`](scripts/run_ablation_and_calibration.py) and [`scripts/compute_cis_and_matrix.py`](scripts/compute_cis_and_matrix.py), with outputs stored in [`results/ablation_and_calibration.json`](results/ablation_and_calibration.json) and [`results/bootstrap_cis_and_matrix.json`](results/bootstrap_cis_and_matrix.json) (plots under `results/figures/calibration/` and `results/figures/ablation/`). They use the same official splits, seed (`42`), loss, optimizer, cosine schedule, and `fp32` evaluation protocol as [`notebook.ipynb`](notebook.ipynb).

### Probability Calibration (`15` Equal-Width Bins, `224 × 224` Checkpoints)

*Metric definitions:* **Brier score** is the mean squared error $(p - y)^2$ averaged across all `(image, class)` binary predictions (equivalent to macro-averaged class Brier scores since every class has the same number of samples). **Pooled ECE** computes Expected Calibration Error across all flattened `(image, class)` predictions using `15` equal-width bins in `[0, 1]` (weighted by bin count; empty bins are skipped). **Macro ECE** computes 15-bin ECE independently per class and averages equally across evaluated classes.

| Model | RFMiD Pooled ECE | RFMiD Macro ECE | RFMiD Brier | ODIR Pooled ECE | ODIR Macro ECE | ODIR Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | `0.0439` | **`0.0505`** | `0.0572` | **`0.1327`** | `0.1440` | `0.1405` |
| **DenseNet-121** | `0.0551` | `0.0597` | `0.0559` | `0.1527` | `0.1704` | `0.1531` |
| **Swin Transformer** | **`0.0433`** | `0.0513` | **`0.0558`** | `0.1357` | **`0.1438`** | **`0.1401`** |
| **EfficientNet-B4 + CBAM + LCH** | `0.1221` | `0.1229` | `0.0799` | `0.1607` | `0.2071` | `0.1669` |

*Key finding:* `Swin Transformer` achieved the lowest RFMiD pooled ECE (`0.0433`), RFMiD Brier (`0.0558`), ODIR macro ECE (`0.1438`), and ODIR Brier (`0.1401`). `ResNet-50` achieved the lowest RFMiD macro ECE (`0.0505`) and ODIR pooled ECE (`0.1327`). No single model performed best across every calibration metric, and all models showed higher pooled ECE under zero-shot shift to ODIR-5K.

![Reliability Diagrams RFMiD Test](results/figures/calibration/reliability_rfmid_test.png)
![Reliability Diagrams ODIR-5K External](results/figures/calibration/reliability_odir_external.png)

### `EfficientNet-B4` Ablation Study & Native `380 × 380` Follow-up (Maximum `12` Epochs)

*Note:* `Best Ep` is the checkpoint selected by RFMiD validation Mean ROC-AUC. Ablation results represent **single runs with a fixed random seed (`42`)**; multiple-seed experiments and confidence intervals were not computed, so small metric differences should be interpreted as observed results rather than statistically established improvements.

| Variant | Res | Best Ep | `t*` | RFMiD AUC | RFMiD mAP | RFMiD F1 | RFMiD Pooled ECE | ODIR AUC | ODIR mAP | ODIR F1 | ODIR Pooled ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EffNet-B4 (Plain)`** | `224` | 12 | `0.600` | `0.9078` | `0.6487` | `0.5768` | `0.1218` | `0.7094` | `0.2672` | `0.2434` | `0.1597` |
| **`EffNet-B4 + CBAM`** | `224` | 12 | `0.775` | `0.9111` | `0.6588` | `0.5515` | `0.1134` | `0.7223` | `0.2831` | `0.2375` | `0.1592` |
| **`EffNet-B4 + CorrHead`** | `224` | 12 | `0.700` | `0.9144` | `0.6668` | `0.5976` | `0.1162` | `0.7154` | `0.2660` | `0.2341` | `0.1559` |
| **`EfficientNet-B4 + CBAM + LCH`** | `224` | 10 | `0.550` | `0.9066` | `0.6533` | `0.5945` | `0.1221` | `0.7029` | `0.2791` | `0.2302` | `0.1607` |
| **`EfficientNet-B4 + CBAM + LCH`** | **`380`** | 10 | `0.725` | **`0.9319`** | **`0.7135`** | **`0.6445`** | **`0.1070`** | **`0.7542`** | **`0.3233`** | **`0.2810`** | **`0.1492`** |

*Key findings:*
- **Metric-specific ablation findings:** Relative to the plain `EfficientNet-B4` baseline at `224 × 224`, `CBAM` improved ODIR-5K AUC (`0.7094 → 0.7223`) and RFMiD calibration (`0.1218 → 0.1134` ECE). The `LabelCorrelationHead` improved RFMiD AUC (`0.9078 → 0.9144`) and Macro-F1 (`0.5768 → 0.5976`). Neither module improved every reported metric, and combining both did not produce a consistent gain under the `224 × 224` training budget.
- **Higher-resolution follow-up experiment (`380 × 380`):** Training **`EfficientNet-B4 + CBAM + LabelCorrelationHead`** at `380 × 380` (effective batch size `16` via physical `bs=8 × grad_accum=2`) yielded `+0.0253` RFMiD AUC (`0.9319`), `+0.0500` RFMiD F1 (`0.6445`), `+0.0513` ODIR AUC (`0.7542`, matching `DenseNet-121` while remaining below `Swin Transformer`'s `0.7743`), and `+0.0508` ODIR F1 (`0.2810`). Because physical batch size and gradient accumulation also changed, this is reported separately from the main `224 × 224` comparison rather than as a strictly isolated resolution-only effect. On `380 × 380`, per-class AUCs reached `DR 0.9671, ARMD 0.9432, MH 0.9650, DN 0.8166, MYA 0.9951, ODC 0.9045` (RFMiD) and `DR 0.5701, ARMD 0.7453, MYA 0.9255, ODC 0.7758` (ODIR-5K).

![EfficientNet-B4 Ablation and 380x380](results/figures/ablation/efficientnet_b4_ablation.png)

### Bootstrap 95% Confidence Intervals & Learned Matrix Inspection (`224 × 224` Checkpoints)

| Model | RFMiD Mean AUC (95% Bootstrap CI) | ODIR-5K Mean AUC (95% Patient-Clustered CI) |
| :--- | :---: | :---: |
| **ResNet-50** | `0.9351 [0.9204, 0.9496]` | `0.7556 [0.7435, 0.7670]` |
| **DenseNet-121** | `0.9480 [0.9366, 0.9593]` | `0.7542 [0.7421, 0.7654]` |
| **Swin Transformer** | `0.9403 [0.9262, 0.9529]` | **`0.7743 [0.7629, 0.7855]`** |
| **EfficientNet-B4 + CBAM + LCH** | `0.9070 [0.8908, 0.9214]` | `0.7029 [0.6893, 0.7160]` |

*Key findings (`1,000` bootstrap resamples; ODIR resamples the `3,358` unique patient IDs):*
- On **RFMiD test**, the 95% CIs of `DenseNet-121`, `Swin Transformer`, and `ResNet-50` overlap substantially, reinforcing that small single-seed gaps should not be over-interpreted.
- **Learned matrix inspection (`A = σ(M)`):** In the trained `224 × 224` `EfficientNet-B4 + CBAM + LCH` checkpoint, $A = \sigma(M)$ barely moved from initialization (`diag mean = 0.6230` vs. `0.6225` init; `off-diag mean = 0.4999` vs. `0.5000` init; range `[0.4972, 0.6241]`; $\alpha = 0.2082$ vs. `0.2000` init). This empirically confirms it acts as a nearly static positive-weighted label-context mixing layer rather than learning strong clinical co-occurrence weights.

![Learned Label-Context Matrix](results/figures/ablation/learned_label_context_matrix.png)

---

## Figures Gallery

### Dataset Distribution (Official RFMiD Splits)
![RFMiD Disease Distribution](results/figures/disease_distribution_rfmid.png)

### Internal (RFMiD) vs. External (ODIR-5K) Model Comparison
![Model Comparison RFMiD vs ODIR](results/figures/comparison/model_comparison_rfmid_vs_odir.png)

### Per-Class AUC & ROC Curves Across All 4 Models
![Per-Class AUC All Models](results/figures/comparison/per_class_auc_all_models.png)
![ROC Curves per Disease All Models](results/figures/comparison/roc_per_disease_all_models.png)

### Grad-CAM Visualizations (`EfficientNet-B4 + CBAM + LabelCorrelationHead`)
*Visualizations illustrate image regions contributing to model predictions. Quantitative lesion-level localization against expert segmentation masks was not evaluated.*

![Grad-CAM Gallery](results/figures/explainability/gradcam_gallery_efficientnet_b4_cbam.png)

### MC Dropout Uncertainty Distribution (`Swin Transformer`, `T = 20`)
![MC Dropout Uncertainty Distribution](results/figures/explainability/mc_dropout_uncertainty_swin_tiny.png)

> Per-model figures (`training_curves.png`, `roc_curves.png`, `pr_curves.png`, `per_class_auc.png`, `confusion_matrices.png`) are stored under `results/figures/<model_slug>/` and embedded inline inside [`notebook.ipynb`](notebook.ipynb).

---

## Repository Structure

```text
.
├── notebook.ipynb                         # Standalone notebook (code, outputs, 28 inline plots, inference demo)
├── scripts/
│   ├── run_ablation_and_calibration.py    # Reproduces calibration (ECE/Brier), ablation & 380×380 follow-up
│   └── compute_cis_and_matrix.py          # Computes bootstrap 95% CIs & extracts learned matrix A = σ(M)
├── requirements.txt                       # Pinned package versions from the tested Python 3.11.0 environment
├── models/                                # Saved .pt checkpoints (excluded from Git via .gitignore)
├── results/
│   ├── metrics.json                       # Recorded fp32 metrics across all 4 models (RFMiD + ODIR-5K)
│   └── figures/                           # 29 total PNG assets (28 experimental plots + 1 architecture diagram)
│       ├── architecture_diagram_horizontal.png
│       ├── comparison/                    # 5 cross-model & RFMiD-vs-ODIR charts
│       ├── explainability/                # Grad-CAM gallery & MC Dropout uncertainty plot
│       ├── resnet50/                      # 5 plots
│       ├── densenet121/                   # 5 plots
│       ├── swin_tiny/                     # 5 plots
│       ├── efficientnet_b4_cbam/          # 5 plots
│       └── disease_distribution_rfmid.png
└── datasets/                              # Local RFMiD, ODIR-5K & 224×224 cache (excluded from Git)
```

> **Note:** Datasets (`datasets/`) and model weights (`models/*.pt`) are not tracked in Git due to size and third-party dataset licensing. Download both datasets from the Kaggle links in the table above.

---

## Quick Start

1. **Install dependencies** (requires a compatible NVIDIA driver for the CUDA 12.4 PyTorch build; see pinned versions in [`requirements.txt`](requirements.txt)):
   ```bash
   pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
2. **Download and place datasets:**
   - **RFMiD** → `datasets/rfmid/` (`Training_set/`, `Validation_set/`, `Test_set/`)
   - **ODIR-5K** → `datasets/odir_5k/` (`preprocessed_images/`, `full_df.csv`)
3. **Run [`notebook.ipynb`](notebook.ipynb):**
   - View pre-executed logs, tables, and 28 inline experimental plots immediately, or run top-to-bottom on a CUDA GPU. On our RTX 3050 (6 GB) with the pre-built `224 × 224` RFMiD cache already present, total observed runtime was **31 min 22 s** (covering 12-epoch training of all 4 models, RFMiD val/test with MC Dropout, External Zero-Shot Evaluation on ODIR-5K, generation of all 28 experimental plots, and the single-image demo). Runtime on other hardware will vary.

---

## Single-Image Inference

Section 12 of [`notebook.ipynb`](notebook.ipynb) provides `screen_single_image()` for running a trained checkpoint with Grad-CAM and MC Dropout on a single fundus image:

```python
screen_single_image(
    "datasets/cache_224/rfmid/test/1.jpg",
    model_name="EfficientNet-B4+CBAM",
    n_mc_passes=20,
)
```

---

## Limitations & Clinical Disclaimer

- **Domain shift on `DR`:** Zero-shot `DR` AUC drops sharply on ODIR-5K (`0.5504–0.6147`) relative to RFMiD (`0.9404–0.9760`), likely reflecting camera, demographic, and annotation differences.
- **Label noise & proxy mapping:** ODIR-5K's `full_df.csv` transfers patient-level annotations to individual eye rows, and `ODC → G` is a proxy rather than an exact diagnostic equivalence.
- **Calibration under domain shift:** Formal calibration metrics (15-bin ECE, Brier score, and reliability diagrams) are reported in [Calibration & Ablation Study](#calibration--ablation-study). `Swin Transformer` and `ResNet-50` achieved the lowest in-domain pooled ECE values (`0.0433` and `0.0439`, respectively). All four models showed higher **pooled ECE** under zero-shot evaluation on ODIR-5K (`0.1327–0.1607`), compared with RFMiD test pooled ECE (`0.0433–0.1221`). These results are descriptive and depend on the selected 15-bin calibration protocol; post-hoc calibration (e.g., temperature scaling) was not applied.
- **Patient-level dependence:** ODIR-5K evaluation is performed on eye-image rows (`6,392` images across `3,358` unique patient IDs), and two eyes from the same patient may contribute correlated observations. The reported metrics do not account for within-patient dependence. Patient-level aggregation and cluster-aware confidence intervals remain future work.
- **Experimental variability:** The reported model comparisons and ablation experiments use a fixed random seed (`42`) and single training runs. Multiple-seed averages, confidence intervals, and statistical significance tests were not computed. Small differences between models should therefore be interpreted as observed results rather than conclusive performance differences.
- **No lesion-mask evaluation:** Grad-CAM maps are qualitative visual explanations, not validated against expert lesion segmentations.
- **Higher-resolution follow-up:** A separate `EfficientNet-B4 + CBAM + LabelCorrelationHead` experiment at `380 × 380` achieved higher RFMiD and ODIR-5K metrics than the `224 × 224` configuration (`0.9066 → 0.9319` RFMiD AUC; `0.7029 → 0.7542` ODIR-5K AUC). However, physical batch size and gradient accumulation also changed, so the observed improvement cannot be attributed to resolution alone.
- **Rare-label exclusion:** Sparse RFMiD labels (`< 100` training positives) were excluded.
- **Clinical disclaimer:** *This project is strictly a **computer-aided research and screening tool**, not a definitive clinical diagnostic system. All outputs must be reviewed by a qualified ophthalmologist.*

---

## References

1. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep Residual Learning for Image Recognition,"* CVPR, 2016.
2. G. Huang, Z. Liu, L. Van der Maaten, and K. Q. Weinberger, *"Densely Connected Convolutional Networks,"* CVPR, 2017.
3. M. Tan and Q. V. Le, *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,"* ICML, 2019.
4. S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, *"CBAM: Convolutional Block Attention Module,"* ECCV, 2018.
5. Z. Liu et al., *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows,"* ICCV, 2021.
6. R. R. Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,"* ICCV, 2017.
7. Y. Gal and Z. Ghahramani, *"Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning,"* ICML, 2016.
8. S. Pachade et al., *"Retinal Fundus Multi-Disease Image Dataset (RFMiD): A Dataset for Multi-Disease Detection Research,"* Data, 6(2), 14, 2021.
9. Peking University, *"ODIR-2019: Ocular Disease Intelligent Recognition,"* IEEE Dataport, 2019.

---

## License

This project is licensed under the [MIT License](LICENSE) — Copyright (c) 2026 Vishalini P G. *(Note: third-party datasets RFMiD and ODIR-5K remain subject to their respective licenses.)*
