# Weekly ToC Digest (week of 2026-12-08)

Focusing on signal processing, wavelets, neural networks, and time-frequency analysis. Triaged papers primarily on wavelets, time-frequency analysis, and their application to deep learning and signal processing techniques. This week features items on structured pruning, vision-language models, multimodal modeling, and agent benchmarks. However, none directly target wavelets or deep learning signal analysis techniques. This week's feed largely focuses on deep learning models, stochastic processes, and causal inference. Unfortunately, no articles directly matched the interests in harmonic analysis, wavelet theory, or deep learning applied to signal processing. Priority should be given to articles that align more closely with the specific intersections of interest noted.

**Included:** 10 (score ≥ 0.35)  
**Scored:** 20 total items

---

## [Adversarial stability of null-space and residual networks](https://arxiv.org/abs/2612.06333)
*arXiv Machine Learning*  
Score: **0.90**  
Published: 2026-12-07T05:00:00+00:00
Tags: null-space, networks, theory

This paper addresses adversarial stability in networks by leveraging null-space corrections, relevant to structured deep learning and filtering theory.

<details>
<summary>RSS summary</summary>

arXiv:2612.06333v1 Announce Type: new Abstract: Null-space networks add a learned correction to a regularized reconstruction only in the null space of the forward operator, so their output is consistent with the data. We show that, under adversarial perturbations, the reconstruction error splits exactly into a range and a null-space component. The range component equals that of the pseudoinverse, and its worst case is computable for given noise; the null-space component is identical for a null-s…

</details>

---

## [ShuffleSnap: strided windowed exact reassignment for point-to-grid layout](https://arxiv.org/abs/2612.06808)
*arXiv Machine Learning*  
Score: **0.70**  
Published: 2026-12-07T05:00:00+00:00
Tags: methods, signal-processing, grid-layout

This paper discusses improvements on linear assignment problems, which are relevant to grid-based signal processing. The approach is inspired by sorting methods, potentially aligning with multiresolution or structured filter approaches in harmonic analysis.

<details>
<summary>RSS summary</summary>

arXiv:2612.06808v1 Announce Type: new Abstract: Giving each point of a 2D embedding its own grid cell with the least total squared displacement is a linear assignment problem too large for dense solvers at $10^5$ points. ShuffleSnap, inspired by Shellsort, solves small exact assignment problems in windows whose cells lie a stride apart, and shrinks the stride to one. Against certified optima it comes within hundredths of a percent on clustered layouts, including real UMAP embeddings, in seconds.…

</details>

---

## [Learning at and Beyond the Competence Boundary for On-Policy Post-Training](https://arxiv.org/abs/2612.06757)
*arXiv Machine Learning*  
Score: **0.60**  
Published: 2026-12-07T05:00:00+00:00
Tags: learning, adaptive, curriculum

This work discusses adaptive curriculum learning, which could relate to structured learning pipelines in neural networks.

<details>
<summary>RSS summary</summary>

arXiv:2612.06757v1 Announce Type: new Abstract: On-policy post-training adapts learning to a model's current behavior, while adaptive curriculum learning adjusts task selection to its evolving competence. Yet adapting responses and selecting from existing tasks still leaves a critical gap: persistent failures reveal capability deficits but do not by themselves create the new practice needed to overcome them. To address this gap, we propose CASE, a Competence-Aware Selection with Error-targeted g…

</details>

---

## [BitECG: Ultra-Compact 1.58-bit Ternary Neural Networks for Real-Time Edge ECG Biometrics](https://arxiv.org/abs/2612.06337)
*arXiv Machine Learning*  
Score: **0.50**  
Published: 2026-12-07T05:00:00+00:00
Tags: ECG, sparse, CNN

Focus on compact neural networks for ECG, involving signal processing in biometric applications, though not directly linked to wavelets.

<details>
<summary>RSS summary</summary>

arXiv:2612.06337v1 Announce Type: new Abstract: Deep learning models for Electrocardiogram (ECG) biometric identification are accurate, but their memory and energy demands are hard to meet on edge hardware. This paper presents BitECG, an ultra-compact 1.58-bit ternary 1D convolutional neural network trained from scratch with quantization-aware training and edge-preserving signal refinements. Hardware feasibility is assessed without accelerator bias on a single-thread CPU benchmark that profiles …

</details>

---

## [Differentiation-Fourier Duality:Frequency-Resident Training for Fourier Neural Operators](https://arxiv.org/abs/2612.06640)
*arXiv Machine Learning*  
Score: **0.50**  
Published: 2026-12-07T05:00:00+00:00
Tags: Fourier, neural, operators

In conjunction with Fourier methods, this potentially relates to spectral approaches in signal processing.

<details>
<summary>RSS summary</summary>

arXiv:2612.06640v1 Announce Type: new Abstract: Fourier neural operators (FNOs) are a standard tool for learning surrogates of partial differential equations, yet training them is limited by GPU memory and memory bandwidth rather than arithmetic. Every spectral layer moves several full-resolution tensors through high-bandwidth memory (HBM), and automatic differentiation keeps full-resolution activations of every layer until the backward pass. We observe that the gradient of a truncated spectral …

</details>

---

## [Laal: An Architecture for Causally-Grounded Generative Agent Simulation](https://arxiv.org/abs/2612.06607)
*arXiv Machine Learning*  
Score: **0.40**  
Published: 2026-12-07T05:00:00+00:00
Tags: causal, generative, simulation

Interesting in terms of generative frameworks but lacks direct methodological contributions favored by user interests.

<details>
<summary>RSS summary</summary>

arXiv:2612.06607v1 Announce Type: new Abstract: We introduce Laal, an architecture that couples validated system dynamics (SD) models with large language model (LLM) generative agents through a bidirectional interface. Laal is the implementation of an LLM-SD hybrid architecture in which SD model state constrains what agents perceive and which actions are feasible, while aggregated agent behavior drives SD flows, with information exchanged in both directions at every simulation time step. The arc…

</details>

---

## [Embedding Highly Localized Weather Conditions into Electricity Demand Forecasting through Deep Learning](https://arxiv.org/abs/2612.06335)
*arXiv Machine Learning*  
Score: **0.40**  
Published: 2026-12-07T05:00:00+00:00
Tags: deep learning, forecasting, weather

Deep learning approach to modeling dynamic conditions, aligning partially with interest areas.

<details>
<summary>RSS summary</summary>

arXiv:2612.06335v1 Announce Type: new Abstract: Electricity demand is driven, in part, by heterogeneous local weather conditions, which are shifting under climate change. Here, we present a data-centric framework based in a novel deep learning fusion model to predict electricity demand across US balancing authorities while preserving the critical local weather information. To demonstrate the applicability to demand forecasting, we conduct a retrospective and prospective demand analysis that show…

</details>

---

## [On Panorama Generation with Pose-Conditioned Diffusion Models](https://arxiv.org/abs/2612.06663)
*arXiv Computer Vision*  
Score: **0.40**  
Published: 2026-12-07T05:00:00+00:00
Tags: diffusion, time-frequency, methods

While primarily focused on image generation, the use of diffusion models involves time-frequency insights, which may contribute to conceptual links with wavelet techniques for managing visual content.

<details>
<summary>RSS summary</summary>

arXiv:2612.06663v1 Announce Type: new Abstract: Generating a 360$^\circ$ panorama from one or more input images requires synthesising the unseen part of the scene while keeping the visible content consistent. Existing methods adapt diffusion models fine-tuned on panoramic image datasets and are restricted to a single input image at a fixed field of view. A different family, pose-conditioned diffusion models, is trained on far larger video and scene-level data and produces views that remain consi…

</details>

---

## [From Dynamic Gating to Static Masks: Learned Channel Pruning for YOLO, Measured from Consumer GPUs to the Edge](https://arxiv.org/abs/2612.06692)
*arXiv Computer Vision*  
Score: **0.40**  
Published: 2026-12-07T05:00:00+00:00
Tags: sparse, cnn, optimization

Channel pruning reflects sparse coding and optimization principles relevant to filter bank and convolutional neural networks, potentially intersecting with interests in structured sparse representations.

<details>
<summary>RSS summary</summary>

arXiv:2612.06692v1 Announce Type: new Abstract: Detectors on fixed cameras run every channel of a network trained for all scenes. We learn which channels a deployment can drop and measure what removing them buys, from consumer GPUs to embedded Jetson Orin Nano and TX2 devices, on YOLOv6-N, S and M. One learned logit per channel, initialized from Taylor importance and trained under a gradual budget on the deployed network, gives a static mask that we fold into the re-parameterized weights and rem…

</details>

---

## [Group-regularized Adaptive Structured Pruning](https://arxiv.org/abs/2612.06744)
*arXiv Computer Vision*  
Score: **0.40**  
Published: 2026-12-07T05:00:00+00:00
Tags: pruning, sparse

Focuses on structured pruning in deep networks; introduces regularization-based methods for group sparsity, which may be relevant to adaptive representations.

<details>
<summary>RSS summary</summary>

arXiv:2612.06744v1 Announce Type: new Abstract: Structured pruning has proven to be an effective technique for reducing the computational cost and memory footprint of deep networks. However, state-of-the-art structured pruning methods often rely on greedy heuristics and require careful tuning of multiple hyperparameters. In contrast, regularization-based methods promote group sparsity in the network parameters by introducing sparsity-inducing regularization to the training objective. This princi…

</details>

---
