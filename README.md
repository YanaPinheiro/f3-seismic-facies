# 🌍 F3 Seismic Facies Segmentation (`f3-seismic-facies`)

> Multi-seed experimental benchmark for 6-class seismic facies segmentation on the F3 Netherlands dataset (Alaudah et al., 2019), developed for task **B3 (Few labels: self-supervised pretraining and fine-tuning)**, comparing **ExactUNet from scratch (`Scratch`)** and **SimCLR** contrastive self-supervised pretraining followed by fine-tuning across label fractions (`1%`, `5%`, `10%`, and `100%`), noise stress tests, and 4-channel physical attributes.

> 🎓 **Academic Purpose and Context:** This repository was developed as an individual computational project for the course **Special Topics in Processing** (*Tópicos Especiais em Processamento*), in the **Graduate Program in Geophysics** at the Federal University of Pará (**UFPA**), taught by **Prof. Dr. José Jadsom Sampaio de Figueiredo**, to fulfill course requirements and support a comparative paper.

---

## 📌 1. Project Overview

This repository organizes the code and experimental artifacts developed for 6-class seismic facies segmentation on the F3 Netherlands benchmark (Alaudah et al., 2019) in study **B3**. Grounded in the self-supervised representation learning and seismic segmentation literature (Chen et al., 2020; He et al., 2021; Monteiro et al., 2022), task **B3** investigates how many labeled inlines are needed to approach the fully supervised model, covering:

- 🎯 **Training Paradigms:** Supervised training from scratch (`Scratch`) versus contrastive self-supervised pretraining (`SimCLR`) with subsequent fine-tuning using `ExactUNet`.
- 📊 **Label Efficiency:** Performance evaluation across low-label and full-label subsets (`1%`, `5%`, `10%`, and `100%` of training inlines) over multiple random seeds, with the `mIoU` versus label fraction curve as a central outcome.
- 🛰️ **Input Representations and Robustness:** Evaluation of 4-channel physical attributes and stress tests under noise perturbations and spatial uncertainty.
- 🔍 **Diagnostic Evaluation:** Analysis of model behavior via mIoU, MCC, confusion matrices, UMAP projections, ROC curves, and spatial entropy maps.

---

## 🎯 2. Objectives

- Determine how many labeled inlines are required to approach the performance of the fully supervised model on 6-facies segmentation of the F3 Netherlands dataset (`Test 1` and `Test 2`).
- Perform label-free self-supervised pretraining across the full F3 volume so that positive pairs (augmented versions of the same patch) move closer together in latent space while different patches move apart.
- Compare fine-tuning with `1%`, `5%`, `10%`, and `100%` of training inlines against the same network trained from scratch (`Scratch`) on identical splits and across multiple random seeds.
- Build the `mIoU` versus label fraction curve alongside 4-channel physical attributes, noise tests, spatial uncertainty, and diagnostics (`mIoU`, `MCC`, confusion matrix, UMAP, and ROC).

---

## 🧠 3. Theoretical Background and Mathematical Formulations

### A. F3 Netherlands Geological Benchmark and Spatially Separated Test Regions
The F3 block in the Netherlands sector of the North Sea provides a public 3D seismic and geological benchmark with six lithostratigraphic facies classes and spatially separated test regions (`Test 1` and `Test 2` surrounding the training region) so spatial autocorrelation does not inflate results (Alaudah et al., 2019). Section-level context helps capture stratigraphic continuity and depth relationships across seismic slices (Alaudah et al., 2019; Monteiro et al., 2022).

### B. Self-Supervised Contrastive Learning (`SimCLR`)
Manual seismic annotation is costly and time-consuming, motivating self-supervised pretraining without manual labels across the full F3 volume (Monteiro et al., 2022). In contrastive learning, augmented versions of the same patch (positive pairs) are pulled closer in latent space while different patches are pushed apart, without using labels at this stage, optimizing a temperature-scaled normalized cross-entropy loss (`NT-Xent`) with base encoder $f(\cdot)$ and nonlinear projection head $g(\cdot)$ prior to downstream transfer (Chen et al., 2020).

For a positive pair $(i, j)$ in a batch of $2N$ augmented samples, the `NT-Xent` loss with temperature $\tau > 0$ and cosine similarity $\text{sim}(u, v) = \frac{u^\top v}{\|u\| \|v\|}$ is given by:

$$\ell_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

where $z_i = g(h_i)$ and $h_i = f(\tilde{x}_i)$ (Chen et al., 2020).

### C. Masked Autoencoding and Self-Supervised Representation Concepts
Masked autoencoders (MAE) reconstruct masked portions of an input from partial observations through an asymmetric encoder–decoder architecture, showing how self-supervised objectives reduce redundancy and build transferable representations for computer vision and segmentation (He et al., 2021).

Given visible patches $x_{\text{vis}}$ and position-encoded masked tokens, an encoder $f_{\text{enc}}$ and a lightweight decoder $f_{\text{dec}}$ reconstruct the values $\hat{x}_{\text{mask}}$ over masked indices $\mathcal{M}$, typically optimized via mean squared error:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{\vert{}\mathcal{M}\vert{}} \sum_{p \in \mathcal{M}} \left\Vert{} \hat{x}_p - x_p \right\Vert{}_2^2$$

(He et al., 2021).

### D. Few-Label Seismic Image Segmentation and Evaluation Metrics
In seismic interpretation, pretraining on the target domain followed by fine-tuning with few labeled examples improves segmentation quality and stability compared to training from scratch when labeled data are scarce (Monteiro et al., 2022).

For multiclass segmentation evaluation and diagnostics across classes $c \in \{1, \dots, C\}$, mean intersection over union ($\text{mIoU}$) and Matthews correlation coefficient ($\text{MCC}$) complement pixel accuracy, mean class accuracy, and frequency-weighted IoU on `Test 1` and `Test 2`:

$$\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \text{mIoU} = \frac{1}{C} \sum_{c=1}^{C} \text{IoU}_c$$

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

---

## 🔄 4. Pipeline Workflow

```text
[F3 Netherlands Dataset (Alaudah et al., 2019)]
                       │
                       ▼
  [Data Preparation and 4-Channel Physical Attributes]
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
[ExactUNet From Scratch]    [SimCLR Pretraining]
          │                         │
          │                         ▼
          │             [Fine-Tuning: ExactUNet]
          │                         │
          └────────────┬────────────┘
                       ▼
  [Multi-Seed Evaluation (1%, 5%, 10%, 100%)]
                       │
                       ▼
  [Noise Tests, Uncertainty, and Diagnostics]
    (mIoU, MCC, Confusion Matrix, UMAP, ROC)
```

1. **Data Preparation and 4-Channel Physical Attributes:** Organizes F3 Netherlands seismic slices and 4-channel physical attributes (Alaudah et al., 2019), keeping spatially separated test regions (`Test 1` and `Test 2`) and label fractions (`1%`, `5%`, `10%`, and `100%` of training inlines).
2. **Parallel Training Paradigms:**
   - **From Scratch (`Scratch`):** Trains `ExactUNet` directly from random initialization on each label fraction.
   - **SimCLR + Fine-Tuning:** Runs self-supervised contrastive pretraining (`SimCLR`) across the full unlabeled F3 volume (Chen et al., 2020; Monteiro et al., 2022) and fine-tunes `ExactUNet` on `1%`, `5%`, `10%`, and `100%` of training inlines.
3. **Multi-Seed Benchmark:** Repeats experiments across multiple random seeds to measure mean, variance, and stability across label regimes, producing the central `mIoU` versus label fraction curve for the study.
4. **Noise Tests, Uncertainty, and Diagnostics:** Evaluates robustness under noise perturbations and analyzes model behavior through `mIoU`, `MCC`, confusion matrices, UMAP projections, ROC curves, and spatial entropy maps.

---

## 📁 5. Repository Structure

```text
f3-seismic-facies/
├── README.md
├── .gitignore
├── f3-tarefa-final.ipynb
└── results/
    ├── bloco_b3/
    ├── bloco_b3_ablation/
    ├── bloco_b3_training_plots/
    ├── final_audit/
    ├── multiseed_scratch/
    └── simclr_comparison/
```

- `README.md`: Purpose and context in the Graduate Program in Geophysics at UFPA, objectives, theoretical background, equations, pipeline workflow, visual results, repository structure, and references.
- `.gitignore`: Temporary files, heavy packages, weights, and ignored arrays.
- `f3-tarefa-final.ipynb`: Main notebook covering data preparation, 4-channel attributes, training/fine-tuning (`Scratch` and `SimCLR`), multi-seed evaluation, noise tests, and diagnostic exports.
- `results/`: Evaluation summaries (`.json`), tables (`.csv`), and diagnostic plots (`.png`) generated during the experiments.

---

## 📊 Main Visual Results

### F3 Dataset Overview & Split / Facies Distribution
![F3 Dataset Overview](results/bloco_b3/fig_b3_f3_overview.png)

### Noise Stress Tests — Test 1 (noise005 & noise010)
![Fine-Tuning Depth Noise 005 Test 1](results/bloco_b3/fig_b3_finetune_depth_noise005_test1.png)
![Fine-Tuning Depth Noise 010 Test 1](results/bloco_b3/fig_b3_finetune_depth_noise010_test1.png)

### Seismic Sections — Test 2
![Fine-Tuning Sections Test 2](results/bloco_b3/fig_b3_finetune_sections_test2.png)

### Training Curves & 4-Channel Noise Comparison
![Training Curves](results/bloco_b3/fig_b3_training_curves.png)
![Training Comparison 4-Channel Noise](results/bloco_b3_training_plots/fig_b3_training_comparison_4ch_noise.png)

### 4-Channel Ablation — Clean Baseline (noise000, Test 1)
![4-Channel Ablation Clean Baseline Test 1](results/bloco_b3_ablation/fig_b3_ablation_4ch_noise000_test1.png)

### Spatial Uncertainty & Explainable Diagnostics (XAI)
![Spatial Uncertainty and XAI](results/final_audit/fig_xai_uncertainty.png)

### Multi-Seed Label Efficiency — ExactUNet Scratch (5 seeds)
![ExactUNet 5 Seeds Efficiency](results/multiseed_scratch/fig_unet_5seeds_efficiency.png)

---

## ⚙️ 6. Reproducibility and Workflow

1. 📥 **Dataset and Environment Setup:** Configure the environment and the F3 Netherlands dataset (Alaudah et al., 2019) in `f3-tarefa-final.ipynb`.
2. 🧪 **Multi-Seed Execution:** Run the training and evaluation cells across random seeds and label fractions (`1%`, `5%`, `10%`, and `100%` of training inlines), including noise tests and diagnostic analyses.
3. 🔄 **Repository Synchronization:** Update the `main` branch of `YanaPinheiro/f3-seismic-facies` with the notebook and lightweight artifacts for the course and comparative paper.

---

## 📚 7. References

- Alaudah, Y., Michałowicz, P., Alfarraj, M., and AlRegib, G. (2019). A machine learning benchmark for facies classification. *arXiv preprint arXiv:1901.07659* (also published in *Interpretation*, 7(3), SE175–SE187).
- Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607.
- He, K., Chen, X., Xie, S., Li, Y., Dollár, P., and Girshick, R. (2021). Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*.
- Monteiro, B. A. A., Oliveira, H., and dos Santos, J. A. (2022). Self-supervised learning for seismic image segmentation from few-labeled samples. *IEEE Geoscience and Remote Sensing Letters*, 19, 8028805.

---

## License

The notebook does not specify a software license. Define the repository license prior to redistribution and consult the specific terms of the F3 Netherlands dataset.
---

## 👩‍🔬 Author and Academic Context

- **Author:** Yana Carolina Pinheiro Machado — Geophysics, Graduate Program in Geophysics (UFPA)
- **Program and Course:** Graduate Program in Geophysics — **Special Topics in Processing** (*Tópicos Especiais em Processamento*), UFPA
- **Advisor / Instructor:** Prof. Dr. José Jadsom Sampaio de Figueiredo
- **Purpose:** Individual computational project for the course **Special Topics in Processing** in the Graduate Program in Geophysics (UFPA), used in a comparative paper and course assessment.
