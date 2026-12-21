# 🌍 Segmentação de Fácies Sísmicas F3 (`f3-seismic-facies`)

> Benchmark experimental multissemente para segmentação de fácies sísmicas em 6 classes no dataset F3 Holanda (Alaudah et al., 2019), desenvolvido para o trabalho **B3 (Poucos rótulos: pré-treino autossupervisionado e ajuste fino)**, comparando **ExactUNet do zero (`Scratch`)** e pré-treinamento autossupervisionado contrastivo **SimCLR** seguido de ajuste fino em diferentes frações de rótulos (`1%`, `5%`, `10%` e `100%`), testes de estresse com ruído e atributos físicos de 4 canais.

> 🎓 **Finalidade e Contexto Acadêmico:** Este repositório foi desenvolvido como trabalho computacional individual da disciplina **Tópicos Especiais em Processamento**, do **Programa de Pós-Graduação em Geofísica** da Universidade Federal do Pará (**UFPA**), ministrada pelo **Prof. Dr. José Jadsom Sampaio de Figueiredo**, para atender às exigências da disciplina e ser utilizado em um artigo comparativo.

---

## 📌 1. Visão Geral do Projeto

Este repositório organiza o código e os artefatos experimentais desenvolvidos para a segmentação de fácies sísmicas em 6 classes no benchmark F3 Holanda (Alaudah et al., 2019) no estudo **B3**. Apoiado na literatura de aprendizado de representações autossupervisionado e segmentação sísmica (Chen et al., 2020; He et al., 2021; Monteiro et al., 2022), o trabalho **B3** investiga quantos inlines rotulados são necessários para se aproximar do modelo totalmente supervisionado, abordando:

* 🎯 **Paradigmas de Treinamento:** Treinamento supervisionado do zero (`Scratch`) versus pré-treinamento contrastivo autossupervisionado (`SimCLR`) com ajuste fino posterior usando `ExactUNet`.
* 📊 **Eficiência de Rótulos:** Avaliação de desempenho em subconjuntos com poucos e com todos os rótulos (frações de `1%`, `5%`, `10%` e `100%` dos inlines de treino) em múltiplas sementes aleatórias, tendo como resultado central a curva de `mIoU` contra a fração de rótulos.
* 🛰️ **Representações de Entrada e Robustez:** Avaliação de atributos físicos de 4 canais e testes de resistência sob perturbações de ruído e incerteza espacial.
* 🔍 **Avaliação Diagnóstica:** Análise do comportamento do modelo por meio de mIoU, MCC, matrizes de confusão, projeções UMAP, curvas ROC e mapas de entropia espacial.

---

## 🎯 2. Objetivos

* Determinar quantos inlines rotulados são necessários para chegar perto do desempenho do modelo totalmente supervisionado na segmentação das 6 fácies do dataset F3 Holanda (`Teste 1` e `Teste 2`).
* Realizar pré-treinamento autossupervisionado sem rótulos em todo o volume F3 de modo que pares positivos (versões aumentadas do mesmo patch) se aproximem no espaço latente enquanto patches diferentes se afastem.
* Comparar o ajuste fino com `1%`, `5%`, `10%` e `100%` dos inlines de treino contra a mesma rede treinada do zero (`Scratch`) nas mesmas partições e em múltiplas sementes aleatórias.
* Construir a curva de `mIoU` contra a fração de rótulos em conjunto com atributos físicos de 4 canais, testes de ruído, incerteza espacial e diagnósticos (`mIoU`, `MCC`, matriz de confusão, UMAP e ROC).

---

## 🧠 3. Fundamentação Teórica e Formulações Matemáticas

### A. Benchmark Geológico F3 Holanda e Regiões de Teste Separadas no Espaço
O bloco F3 da Holanda, no Mar do Norte, disponibiliza um benchmark sísmico e geológico 3D público com seis classes de fácies litoestratigráficas e regiões de teste separadas no espaço (`Teste 1` e `Teste 2` em torno da região de treino) para que a autocorrelação espacial não inflacione os resultados (Alaudah et al., 2019). O contexto em nível de seção ajuda a capturar a continuidade estratigráfica e as relações de profundidade nas fatias sísmicas (Alaudah et al., 2019; Monteiro et al., 2022).

### B. Aprendizado Contrastivo Autossupervisionado (`SimCLR`)
A anotação manual de dados sísmicos é cara e demorada, o que motiva o pré-treinamento autossupervisionado sem rótulos manuais em todo o volume F3 (Monteiro et al., 2022). No aprendizado contrastivo, versões aumentadas do mesmo patch (pares positivos) se aproximam no espaço latente enquanto patches diferentes se afastam, sem uso de rótulos nessa etapa, otimizando uma perda cruzada normalizada escalada por temperatura (`NT-Xent`) com codificador base $f(\cdot)$ e cabeça de projeção não linear $g(\cdot)$ antes da transferência para tarefas posteriores (Chen et al., 2020).

Para um par positivo $(i, j)$ em um lote de $2N$ amostras aumentadas, a perda `NT-Xent` com temperatura $\tau > 0$ e similaridade do cosseno $\text{sim}(u, v) = \frac{u^\top v}{\|u\| \|v\|}$ é dada por:

$$\ell_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

em que $z_i = g(h_i)$ e $h_i = f(\tilde{x}_i)$ (Chen et al., 2020).

### C. Autoencoding Mascarado e Conceitos de Representação Autossupervisionada
Os autoencoders mascarados (MAE) reconstroem trechos mascarados de uma entrada a partir de observações parciais por meio de uma arquitetura assimétrica de codificador e decodificador, evidenciando como objetivos autossupervisionados reduzem redundância e constroem representações transferíveis para visão computacional e segmentação (He et al., 2021).

Considerando trechos visíveis $x_{\text{vis}}$ e tokens mascarados com codificação posicional, um codificador $f_{\text{enc}}$ e um decodificador leve $f_{\text{dec}}$ reconstroem os valores $\hat{x}_{\text{mask}}$ nos índices mascarados $\mathcal{M}$, tipicamente otimizados por erro quadrático médio:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{\vert{}\mathcal{M}\vert{}} \sum_{p \in \mathcal{M}} \left\Vert{} \hat{x}_p - x_p \right\Vert{}_2^2$$

(He et al., 2021).

### D. Segmentação de Imagens Sísmicas com Poucos Rótulos e Métricas de Avaliação
Na interpretação sísmica, o pré-treinamento no domínio-alvo seguido de ajuste fino com poucos exemplos rotulados melhora a qualidade e a estabilidade da segmentação em comparação ao treinamento do zero quando há poucos rótulos disponíveis (Monteiro et al., 2022).

Na avaliação de segmentação multiclasse e diagnósticos sobre as classes $c \in \{1, \dots, C\}$, o índice médio de interseção sobre a união ($\text{mIoU}$) e o coeficiente de correlação de Matthews ($\text{MCC}$) complementam a acurácia por pixel, a acurácia média por classe e o IoU ponderado pela frequência em `Teste 1` e `Teste 2`:

$$\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \text{mIoU} = \frac{1}{C} \sum_{c=1}^{C} \text{IoU}_c$$

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

---

## 🔄 4. Fluxo do Pipeline

```text
[Dataset F3 Holanda (Alaudah et al., 2019)]
                       │
                       ▼
  [Preparação de Dados e Atributos Físicos de 4 Canais]
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
[ExactUNet do Zero]      [Pré-Treino SimCLR]
          │                         │
          │                         ▼
          │             [Ajuste Fino: ExactUNet]
          │                         │
          └────────────┬────────────┘
                       ▼
   [Avaliação Multissemente (1%, 5%, 10%, 100%)]
                       │
                       ▼
   [Testes de Ruído, Incerteza e Diagnósticos]
        (mIoU, MCC, Matriz de Confusão, UMAP, ROC)
```

1. **Preparação de Dados e Atributos Físicos de 4 Canais:** Organiza as fatias sísmicas do F3 Holanda e os atributos físicos de 4 canais (Alaudah et al., 2019), mantendo regiões de teste separadas no espaço (`Teste 1` e `Teste 2`) e frações de rótulos (`1%`, `5%`, `10%` e `100%` dos inlines de treino).
2. **Paradigmas de Treinamento em Paralelo:**
   * **Do Zero (`Scratch`):** Treina o `ExactUNet` diretamente a partir da inicialização aleatória em cada fração de rótulos.
   * **SimCLR + Ajuste Fino:** Executa o pré-treinamento contrastivo autossupervisionado (`SimCLR`) em todo o volume F3 sem rótulos (Chen et al., 2020; Monteiro et al., 2022) e realiza o ajuste fino do `ExactUNet` em `1%`, `5%`, `10%` e `100%` dos inlines de treino.
3. **Benchmark Multissemente:** Repete os experimentos em múltiplas sementes aleatórias para medir média, variância e estabilidade entre regimes de rótulos, gerando a curva de $\text{mIoU}$ versus fração de rótulos central para o estudo.
4. **Testes de Ruído, Incerteza e Diagnósticos:** Avalia a robustez sob perturbações de ruído e analisa o comportamento do modelo por meio de $\text{mIoU}$, $\text{MCC}$, matrizes de confusão, projeções UMAP, curvas ROC e mapas de entropia espacial.

---

## 📁 5. Estrutura do Repositório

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

* `README.md`: Finalidade e contexto no Programa de Pós-Graduação em Geofísica da UFPA, objetivos, fundamentação teórica, equações, fluxo do pipeline, resultados visuais, estrutura do repositório e referência
* `.gitignore`:Arquivos temporários, pacotes pesados, pesos e arrays ignorados.
* `f3-tarefa-final.ipynb`: Notebook principal com preparação dos dados, atributos de 4 canais, treino/ajuste fino (Scratch e SimCLR), avaliação multissemente, testes de ruído e exportação de diagnósticos.
* `results/`: Resumos de avaliação (.json), tabelas (.csv) e gráficos diagnósticos (.png) gerados nos experimentos.

---

## 📊 Principais Resultados Visuais

### Comparação SimCLR vs. Scratch (5 seeds)
![Comparação SimCLR vs Scratch](results/simclr_comparison/fig_simclr_vs_scratch.png)

### Eficiência de Rótulos — ExactUNet Scratch (5 seeds)
![Eficiência ExactUNet 5 seeds](results/multiseed_scratch/fig_unet_5seeds_efficiency.png)

### Auditoria Final, Matriz de Confusão e Incerteza (XAI)
![Matriz de Confusão Test1](results/final_audit/fig_cm_test1.png)
![Incerteza e XAI](results/final_audit/fig_xai_uncertainty.png)

### Baselines e Análise de Atributos (PCA)
![Atributos e PCA](results/fig_step3_attributes_pca.png)
![Comparação de Baselines](results/fig_step4_baselines.png)

## ⚙️ 6. Reprodutibilidade e Fluxo de Trabalho

1. 📥 **Preparação do Dataset e Ambiente:** Configure o ambiente e o dataset F3 Holanda (Alaudah et al., 2019) em `f3-tarefa-final.ipynb`.
2. 🧪 **Execução Multissemente:** Execute as células de treino e avaliação nas sementes aleatórias e frações de rótulos (`1%`, `5%`, `10%` e `100%` dos inlines de treino), incluindo testes de ruído e análises diagnósticas.
3. 🔄 **Sincronização do Repositório:** Atualize a branch `main` de `YanaPinheiro/f3-seismic-facies` com o notebook e os artefatos leves para a disciplina e o artigo comparativo.

---

## 📚 7. Referências

* Alaudah, Y., Michałowicz, P., Alfarraj, M., e AlRegib, G. (2019). A machine learning benchmark for facies classification. *arXiv preprint arXiv:1901.07659* (também publicado em *Interpretation*, 7(3), SE175–SE187).
* Chen, T., Kornblith, S., Norouzi, M., e Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607.
* He, K., Chen, X., Xie, S., Li, Y., Dollár, P., e Girshick, R. (2021). Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*.
* Monteiro, B. A. A., Oliveira, H., e dos Santos, J. A. (2022). Self-supervised learning for seismic image segmentation from few-labeled samples. *IEEE Geoscience and Remote Sensing Letters*, 19, 8028805.

---

## 👩‍🔬 Autora e Contexto Acadêmico

* **Autora:** Yana Carolina Pinheiro Machado — Geofísica, Programa de Pós-Graduação em Geofísica (UFPA)
* **Programa e Disciplina:** Programa de Pós-Graduação em Geofísica — **Tópicos Especiais em Processamento**, UFPA
* **Orientador / Docente:** Prof. Dr. José Jadsom Sampaio de Figueiredo
* **Finalidade:** Trabalho computacional individual da disciplina **Tópicos Especiais em Processamento** no Programa de Pós-Graduação em Geofísica (UFPA), utilizado em um artigo comparativo e na avaliação do curso.
