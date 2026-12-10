# 🌍 F3 Seismic Facies Segmentation (`f3-seismic-facies`)

> Multi-seed experimental benchmark for 6-class seismic facies segmentation on the F3 Netherlands dataset (Alaudah et al., 2019), developed for **B3 (Few-Labeled Seismic Facies: Self-Supervised Pretraining and Fine-Tuning)** in **Block B (Seismic Facies — F3 Netherlands)**, comparing **Scratch ExactUNet** and **SimCLR** contrastive self-supervised pretraining followed by fine-tuning across label fractions (`1%`, `5%`, `10%`, and `100%`), noise stress tests, and 4-channel physical attributes.

> 🎓 **Academic Purpose & Program Context:** This repository was developed as an individual computational assignment for **PPGGF0123 — Tópicos Especiais em Processamento**, in the **Graduate Program in Geophysics** at the Federal University of Pará (**UFPA**), taught by **Prof. Dr. José Jadsom Sampaio de Figueiredo**, with the purpose of contributing to a comparative block paper alongside **B1** and **B2** and fulfilling the graduate course requirements.

---

## 📌 1. Project Overview

This repository organizes the code and experimental artifacts developed for 6-class seismic facies segmentation on the F3 Netherlands benchmark (Alaudah et al., 2019) as part of **Block B** (alongside **B1** by Lucas Kaua Franca Queiroz and **B2** by Victor Jefferson Cardoso Moreira). Grounded in self-supervised representation learning and seismic interpretation research (Chen et al., 2020; He et al., 2021; Monteiro et al., 2022), **B3** investigates how many labeled training inlines are needed to approach the fully supervised model while examining:

* 🎯 **Training Paradigms:** Supervised training from scratch (`Scratch`) versus contrastive self-supervised pretraining (`SimCLR`) with downstream fine-tuning using `ExactUNet`.
* 📊 **Label Efficiency:** Benchmarking segmentation performance across limited and full labeled subsets (`1%`, `5%`, `10%`, and `100%` of training inlines) across multiple random seeds, centered on the `mIoU` versus label-fraction curve.
* 🛰️ **Input Representations & Robustness:** Evaluating 4-channel physical attributes and testing model resilience under noise perturbations and spatial uncertainty.
* 🔍 **Diagnostic Evaluation:** Analyzing model behavior via mIoU, MCC, confusion matrices, UMAP embeddings, ROC curves, and spatial entropy maps.

---

## 🧠 2. Theoretical Background & Mathematical Formulations

### A. F3 Netherlands Geological Benchmark & Spatially Separated Test Regions
The Netherlands F3 block in the North Sea provides a public 3D seismic and geological benchmark with six lithostratigraphic facies classes and spatially separated evaluation regions (`Test 1` and `Test 2` around the training region) so spatial autocorrelation does not inflate evaluation scores (Alaudah et al., 2019). Section-level context captures stratigraphic continuity and depth relationships across seismic slices (Alaudah et al., 2019; Monteiro et al., 2022).

### B. Contrastive Self-Supervised Learning (`SimCLR`)
Manual seismic annotation is costly and time-consuming, motivating self-supervised pretraining without manual labels across the F3 volume (Monteiro et al., 2022). In contrastive learning, augmented views of the same patch (positive pairs) move closer together in latent space while different patches move apart without using labels during pretraining, optimizing a normalized temperature-scaled cross-entropy loss (`NT-Xent`) with base encoder $f(\cdot)$ and nonlinear projection head $g(\cdot)$ before transferring representations to downstream tasks (Chen et al., 2020).

For a positive pair $(i, j)$ within a batch of $2N$ augmented samples, the `NT-Xent` loss with temperature $\tau > 0$ and cosine similarity $\text{sim}(u, v) = \frac{u^\top v}{\Vert{}u\Vert{}\Vert{}v\Vert{}}$ is formulated as:

$$\ell_{i,j} = -\log \frac{\exp\big(\text{sim}(z_i, z_j) / \tau\big)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \neq i]} \exp\big(\text{sim}(z_i, z_k) / \tau\big)}$$

where $z_i = g(h_i)$ and $h_i = f(\tilde{x}_i)$ (Chen et al., 2020).

### C. Masked Autoencoding & Self-Supervised Representation Concepts
Masked autoencoding (MAE) reconstructs missing masked patches of an input signal from partial observations using an asymmetric encoder-decoder design, demonstrating how self-supervised objectives reduce data redundancy and build transferable representations for dense vision and segmentation tasks (He et al., 2021).

Given visible patches $x_{\text{vis}}$ and masked tokens with positional embeddings, an encoder $f_{\text{enc}}$ and lightweight decoder $f_{\text{dec}}$ reconstruct pixel values $\hat{x}_{\text{mask}}$ on masked indices $\mathcal{M}$, typically optimized via mean squared error in pixel space:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{\vert{}\mathcal{M}\vert{}} \sum_{p \in \mathcal{M}} \left\Vert{} \hat{x}_p - x_p \right\Vert{}_2^2$$

(He et al., 2021).

### D. Few-Labeled Seismic Image Segmentation & Evaluation Metrics
In seismic interpretation, pretraining on the target domain followed by fine-tuning with few labeled samples improves segmentation accuracy and stability compared to training from scratch when labeled sections are scarce (Monteiro et al., 2022).

For multi-class segmentation and diagnostic evaluation across classes $c \in \{1, \dots, C\}$, mean Intersection over Union ($\text{mIoU}$) and Matthews Correlation Coefficient ($\text{MCC}$) complement pixel accuracy, per-class accuracy, and frequency-weighted IoU across `Test 1` and `Test 2`:

$$\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \text{mIoU} = \frac{1}{C} \sum_{c=1}^{C} \text{IoU}_c$$

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

---

## 🔄 3. Pipeline Workflow

```text
[F3 Netherlands Dataset (Alaudah et al., 2019)]
                       │
                       ▼
      [Data Setup & 4-Channel Physical Attributes]
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
[Scratch ExactUNet]      [SimCLR Pretraining]
          │                         │
          │                         ▼
          │             [Fine-Tuning: ExactUNet]
          │                         │
          └────────────┬────────────┘
                       ▼
     [Multi-Seed Evaluation (1%, 5%, 10%, 100%)]
                       │
                       ▼
   [Noise Stress Tests, Uncertainty & Diagnostics]
          (mIoU, MCC, Confusion Matrix, UMAP, ROC)
```

1. **Data Setup & 4-Channel Physical Attributes:** Loads and prepares the F3 Netherlands seismic slices and 4-channel physical attributes (Alaudah et al., 2019), keeping spatially separated test regions (`Test 1` and `Test 2`) and label-fraction subsets (`1%`, `5%`, `10%`, and `100%` of training inlines).
2. **Parallel Training Paradigms:**
   * **Scratch (`ExactUNet`):** Trains `ExactUNet` directly from random initialization on each target label fraction.
   * **SimCLR + Fine-Tuning:** Performs self-supervised contrastive pretraining (`SimCLR`) across the F3 volume without labels (Chen et al., 2020; Monteiro et al., 2022) and fine-tunes `ExactUNet` on `1%`, `5%`, `10%`, and `100%` of training inlines.
3. **Multi-Seed Benchmarking:** Repeats experiments across multiple random seeds to quantify mean performance, variance, and stability across label regimes, producing the $\text{mIoU}$ versus label-fraction curve central to Block B.
4. **Noise Stress Tests, Uncertainty & Diagnostics:** Evaluates robustness under noise perturbations and inspects model behavior via $\text{mIoU}$, $\text{MCC}$, confusion matrices, UMAP projections, ROC curves, and spatial entropy maps.

---

## 📁 4. Repository Structure

```text
f3-seismic-facies/
├── README.md
├── .gitignore
├── f3-tarefa-final.ipynb
└── results/
```

* `README.md`: Academic purpose and context in the UFPA Graduate Program in Geophysics, theoretical background, equations, pipeline workflow, repository structure, and references.
* `.gitignore`: Ignored temporary files, large archives, weights, and arrays.
* `f3-tarefa-final.ipynb`: Main notebook covering data preparation, 4-channel attribute setup, `Scratch` and `SimCLR` training/fine-tuning, multi-seed evaluation, noise stress tests, and diagnostic exports.
* `results/`: Evaluation summaries, tables (`.csv`), and diagnostic plots (`.png`) generated from the experiments.

---

## ⚙️ 5. Reproducibility & Workflow

1. 📥 **Dataset & Environment Setup:** Prepare the F3 Netherlands dataset (Alaudah et al., 2019) and configure the runtime environment in `f3-tarefa-final.ipynb`.
2. 🧪 **Multi-Seed Execution:** Run the training and evaluation cells across the configured random seeds and label fractions (`1%`, `5%`, `10%`, and `100%` of training inlines), including noise stress tests and diagnostic analyses.
3. 🔄 **Repository Sync:** Commit notebook updates and lightweight evaluation artifacts to the `main` branch of `YanaPinheiro/f3-seismic-facies` for the **PPGGF0123** course assignment and comparative block paper.

---

## 📚 6. References

* Alaudah, Y., Michałowicz, P., Alfarraj, M., and AlRegib, G. (2019). A machine learning benchmark for facies classification. *arXiv preprint arXiv:1901.07659* (also published in *Interpretation*, 7(3), SE175–SE187).
* Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607.
* He, K., Chen, X., Xie, S., Li, Y., Dollár, P., and Girshick, R. (2021). Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*.
* Monteiro, B. A. A., Oliveira, H., and dos Santos, J. A. (2022). Self-supervised learning for seismic image segmentation from few-labeled samples. *IEEE Geoscience and Remote Sensing Letters*, 19, 8028805.

---

## 👩‍🔬 Author & Academic Context

* **Author:** Yana Carolina Pinheiro Machado — Geophysics, Graduate Program in Geophysics (UFPA)
* **Program & Course:** Graduate Program in Geophysics — **PPGGF0123 — Tópicos Especiais em Processamento**, UFPA
* **Instructor / Advisor:** Prof. Dr. José Jadsom Sampaio de Figueiredo
* **Purpose:** Individual computational assignment for **PPGGF0123** in the Graduate Program in Geophysics (UFPA), contributing to the comparative block paper (**Block B — F3 Netherlands**) and graduate coursework.
