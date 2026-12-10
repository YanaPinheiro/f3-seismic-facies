# 🌍 F3 Seismic Facies Segmentation (`f3-seismic-facies`)

> Multi-seed experimental benchmark for 6-class seismic facies segmentation on the F3 Netherlands dataset (Alaudah et al., 2019), comparing **Scratch ExactUNet** and **SimCLR** self-supervised pretraining followed by fine-tuning across label fractions, noise stress tests, and 4-channel physical attributes.

---

## 📌 1. Project Overview

This repository organizes the code and lightweight experimental artifacts developed for 6-class seismic facies segmentation on the F3 Netherlands benchmark (Alaudah et al., 2019). Grounded in self-supervised representation learning and seismic interpretation research (Chen et al., 2020; He et al., 2021; Monteiro et al., 2022), the study investigates:

* 🎯 **Training Paradigms:** Supervised training from scratch (`Scratch`) versus contrastive self-supervised pretraining (`SimCLR`) with downstream fine-tuning using `ExactUNet`.
* 📊 **Label Efficiency:** Benchmarking segmentation performance across limited and full labeled subsets (`1%`, `5%`, `10%`, and `100%` label fractions) across multiple random seeds.
* 🛰️ **Input Representations & Robustness:** Evaluating 4-channel physical attributes and testing model resilience under noise perturbations and spatial uncertainty.
* 🔍 **Diagnostic Evaluation:** Analyzing model behavior via mIoU, MCC, confusion matrices, UMAP embeddings, ROC curves, and spatial entropy maps.

---

## 🧠 2. Theoretical Background

### A. F3 Netherlands Geological Benchmark & Class Imbalance
The Netherlands F3 block in the North Sea provides a public 3D seismic and geological benchmark with six lithostratigraphic facies classes (such as North Sea groups, Rijnland/Chalk, Scruff, and Zechstein salt structures), characterized by strong class imbalance and structural complexity (Alaudah et al., 2019). Section-level context helps capture stratigraphic continuity and depth relationships across seismic slices (Alaudah et al., 2019; Monteiro et al., 2022).

### B. Contrastive Self-Supervised Learning (`SimCLR`)
Manual seismic annotation is costly and time-consuming, motivating self-supervised pretraining without manual labels (Monteiro et al., 2022). SimCLR learns visual representations in latent space by maximizing agreement between differently augmented views of the same input via a normalized temperature-scaled cross-entropy loss (`NT-Xent`), using a base encoder and a nonlinear projection head during pretraining before transferring representations to downstream tasks (Chen et al., 2020).

### C. Masked Autoencoding & Self-Supervised Representation Concepts
Masked autoencoding (MAE) reconstructs missing masked portions of an input signal from partial observations using an asymmetric encoder-decoder design, demonstrating how self-supervised objectives reduce data redundancy and build transferable representations for dense vision and segmentation tasks (He et al., 2021).

### D. Few-Labeled Seismic Image Segmentation
In seismic interpretation, pretraining on the target domain followed by fine-tuning with few labeled samples can substantially improve segmentation accuracy and stability compared to training from scratch when labeled sections are scarce (Monteiro et al., 2022).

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

---

## 📁 4. Repository Structure

```text
f3-seismic-facies/
├── README.md
├── .gitignore
├── f3-tarefa-final.ipynb
└── results/
```

* `README.md`: Project overview, theory, workflow, file policy, and references.
* `.gitignore`: Ignored temporary files, large archives, weights, and arrays.
* `f3-tarefa-final.ipynb`: Main Kaggle notebook (data setup, training, evaluation, exports).
* `results/`: Lightweight evaluation summaries (CSVs and figures, when added).

> ⚠️ **Note on Large Files & Dataset Storage:** Raw F3 seismic volumes, large intermediate arrays (`.npy`, `.npz`), model checkpoints (`.pt`, `.pth`), and full output archives (such as `f3_outputs.zip` at ~401 MB) are excluded from standard Git commits due to GitHub's 100 MB per-file limit and are kept locally or loaded on demand during notebook execution.

---

## ⚙️ 5. Reproducibility & Workflow

1. 📥 **Dataset Preparation:** The F3 Netherlands dataset (Alaudah et al., 2019) is downloaded and extracted inside the notebook environment rather than committed directly to the repository.
2. 🧪 **Multi-Seed Experiments:** Run the training and evaluation cells in `f3-tarefa-final.ipynb` across the configured random seeds and label fractions.
3. 🔄 **Repository Sync:** After updating the notebook in Kaggle, push changes to the `main` branch of `YanaPinheiro/f3-seismic-facies` and upload lightweight tables (`.csv`) or plots (`.png`) separately as needed.

---

## 📚 6. References

* Alaudah, Y., Michałowicz, P., Alfarraj, M., and AlRegib, G. (2019). A machine learning benchmark for facies classification. *arXiv preprint arXiv:1901.07659* (also published in *Interpretation*, 7(3), SE175–SE187).
* Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607.
* He, K., Chen, X., Xie, S., Li, Y., Dollár, P., and Girshick, R. (2021). Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*.
* Monteiro, B. A. A., Oliveira, H., and dos Santos, J. A. (2022). Self-supervised learning for seismic image segmentation from few-labeled samples. *IEEE Geoscience and Remote Sensing Letters*, 19, 8028805.

---

## 👩‍🔬 Author

* **Yana Pinheiro** — Researcher in Computational Geophysics
