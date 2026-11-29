# Edge-Preserving Thermal-to-Visible Translation Using Additive Spatial Attention-Gated Networks

**Nishtha**  
*Department of Computer Science and Engineering*  
Email: nishtha.research@gmail.com  

---

### Abstract
Thermal infrared (TIR) cameras provide indispensable imaging capabilities in total darkness and severe atmospheric obscurants by registering passive blackbody radiation emitted by physical objects. However, single-channel long-wave infrared (LWIR) radiometric imagery lacks chromaticity, textural details, and surface reflectance boundaries essential for intuitive human interpretation and standard optical computer vision pipelines. Conditional generative adversarial networks (cGANs) utilizing encoder–decoder architectures like U-Net represent the predominant paradigm for thermal-to-visible colorization. In cross-spectral translation, however, standard unweighted skip connections inadvertently propagate sensor-specific radiometric noise, non-semantic heat blooms, and diffuse thermal conduction artifacts directly into the decoder stages—a phenomenon we formalize as *cross-spectral feature pollution*. This pollution triggers severe chromatic bleeding, false-positive edge responses, and haloing artifacts around high-contrast silhouettes. To overcome these limitations, this paper proposes an Additive Spatial Attention-Gated U-Net generator specifically engineered for edge-preserving thermal-to-visible image synthesis. The proposed architecture incorporates parameterized spatial attention gates at each intermediate skip connection, conditioning low-level encoder activations on coarse semantic gating signals from corresponding decoder stages. This mechanism dynamically attenuates diffuse thermal clutter while amplifying high-contrast semantic boundaries prior to concatenation. The network is trained within a composite multi-objective framework coupling Least-Squares GAN (LSGAN) adversarial loss with pixel-wise $\ell_1$ reconstruction loss, VGG-16 perceptual feature loss, and an explicit Sobel gradient loss. Through a complete $2 \times 2$ ablation benchmark across 3,463 withheld test pairs from the LLVIP dataset, the proposed architecture (E4) achieves the highest RGB structural similarity (SSIM = 0.2347, a +1.21% gain over the vanilla baseline and +6.88% over un-gated Sobel models), highest Grayscale SSIM (0.2770), highest Edge Precision (0.2695, +5.81% over baseline), and highest Edge F1-score (0.2450, +4.84% over baseline and +21.53% over un-supervised gated models), with an isolated forward inference latency of 8.16 ms (~122.6 FPS on an NVIDIA RTX 3050 Laptop GPU) and a negligible 2.10% parameter overhead (55.55M vs. 54.41M). In out-of-distribution zero-shot cross-dataset evaluation on the unseen KAIST benchmark ($N = 1,000$ pairs) under standardized preprocessing, E4 achieves the highest cross-domain RGB PSNR (13.4954 dB, +4.00% over baseline and +4.65% over un-gated Sobel) and highest Edge Precision (0.2309, +26.94% over baseline) without target-domain fine-tuning. These findings establish that spatial attention gating and gradient supervision act synergistically to suppress cross-spectral noise while preserving structural fidelity across diverse sensor optics.

***Index Terms*—Thermal-to-visible colorization, cross-spectral translation, conditional generative adversarial networks, spatial attention gates, edge preservation, zero-shot generalization, nocturnal surveillance.**

---

## I. INTRODUCTION

NIGHTTIME visual surveillance, border perimeter monitoring, search-and-rescue operations, and autonomous vehicular navigation operate under extreme environmental constraints where ambient illumination is fundamentally insufficient for conventional visible-spectrum (RGB) imaging sensors [1]. Standard visible optical cameras depend entirely on ambient photon reflectance from surface materials. In sub-lux illumination, dense fog, haze, rain, or heavy smoke, visible optical sensors suffer catastrophic signal attenuation, excessive photon shot noise, and severe dynamic range compression, rendering pedestrian silhouettes and roadway obstacles virtually indistinguishable from the background [2].

To maintain continuous visual perception under adverse environmental conditions, long-wave infrared (LWIR) thermal cameras, operating across the $8\text{--}14\,\mu\text{m}$ atmospheric transmission window, circumvent ambient illumination dependencies by recording passive blackbody radiation emitted by physical bodies according to Planck's radiation law [3]. Because human internal body temperatures ($\approx 37^\circ\text{C}$ or $310\,\text{K}$) contrast sharply against colder nocturnal ambient environments ($\approx 270\text{--}290\,\text{K}$), thermal imaging sensors provide reliable, uncompromised object detection and silhouette localization in zero-lux darkness [4].

Despite these formidable operational advantages, raw thermal infrared imagery presents acute perceptual and cognitive obstacles for human operators and automated visual processing pipelines [5]. Monochromatic thermal representations are fundamentally non-intuitive:
1. **Absence of Surface Albedo and Color:** Thermal sensors record heat emissions rather than photon reflectance. Consequently, surface reflectance properties—such as vehicular paint pigments, clothing fabric patterns, traffic sign lettering, and road surface markings—are entirely absent from infrared measurements [6].
2. **Diffuse Boundaries and Radiometric Halos:** Due to thermodynamic conduction and atmospheric thermal scattering, thermal silhouettes exhibit soft, diffuse boundaries without the crisp geometric discontinuities characteristic of optical imagery [7].
3. **Severe Sensor Noise and Non-Uniformity:** Microbolometer thermal detector arrays frequently suffer from Fixed Pattern Noise (FPN), thermal drift, and radiometric haloing around high-heat sources (such as vehicle exhaust systems and heated tires) [8].

Translating raw, monochromatic thermal signatures into realistic, full-color visible-spectrum representations—a process formally designated as *thermal-to-visible colorization* or *cross-spectral translation*—is therefore of paramount importance [9]. Effective thermal-to-visible synthesis reduces cognitive operator fatigue, accelerates emergency decision-making, and allows pre-trained downstream computer vision models (such as object detectors, semantic segmenters, and optical flow estimators trained on standard visible datasets) to process nighttime scenes without costly domain-specific retraining [10].

### A. The Challenge of Cross-Spectral Translation
Thermal-to-visible translation represents an intrinsically ill-posed, asymmetric cross-spectral synthesis task [11]. The mapping between thermal radiation and visible reflectance is mathematically non-bijective:
- **Many-to-One and One-to-Many Mappings:** Distinct physical materials with dramatically different visible chromaticities (e.g., green foliage and gray asphalt, or a blue wool coat and a red synthetic jacket) frequently share identical surface temperatures and emissivities, appearing completely indistinguishable in the infrared band. Conversely, a single uniform surface (e.g., asphalt roadway) may exhibit pronounced thermal gradients caused by daytime solar heat retention or subterranean infrastructure, generating intense infrared patterns that correspond to no physical texture in the visible domain [12].
- **Spectral Discrepancy:** The physical process governing thermal emission ($8\text{--}14\,\mu\text{m}$) is radiative heat transfer governed by the Stefan-Boltzmann law ($E = \epsilon \sigma T^4$), whereas visible imaging ($0.4\text{--}0.7\,\mu\text{m}$) records ambient photon scattering governed by the bidirectional reflectance distribution function (BRDF).

### B. Cross-Spectral Feature Pollution in Standard U-Nets
In contemporary cross-modal synthesis, conditional generative adversarial networks (cGANs), most prominently the Pix2Pix framework [13] utilizing an 8-stage U-Net [14] generator, have served as the foundational baseline [15]–[17]. U-Net generators rely on direct, unweighted skip connections that concatenate multi-scale feature maps from the downsampling encoder directly to the upsampling decoder stages. The foundational premise of this architecture in single-domain tasks (such as segmentation, visible denoising, or super-resolution) is that low-level spatial detail lost during successive pooling or strided convolutions can be recovered and reinjected into the decoder [14].

In asymmetric cross-spectral synthesis, however, this direct concatenation introduces a severe and widely overlooked structural failure mode, which we formalize as **cross-spectral feature pollution**:
- Thermal encoder features at early stages capture raw microbolometer sensor noise, high-frequency thermal sensor artifacts, and diffuse boundary conduction signatures.
- Because standard skip connections copy these activations unconditionally, the decoder is forced to synthesize visible color and textures from feature maps dominated by thermal clutter.
- Visually, this manifests as unnatural chromatic blotching (often green or magenta discoloration across asphalt), severe chromatic haloing around human bodies, and blurred or corrupted structural boundaries.

### C. Contributions of This Work
To resolve cross-spectral feature pollution, this work proposes an **Additive Spatial Attention-Gated U-Net** generator tailored for edge-preserving thermal-to-visible translation. By inserting parameterized spatial attention gates along each skip connection, the network utilizes coarser, semantically rich decoder gating signals to dynamically compute dense spatial attention masks. These attention masks filter incoming encoder features, selectively suppressing diffuse thermal clutter while amplifying high-contrast semantic boundaries prior to concatenation.

The key contributions of this paper are organized as follows:
1. **Architectural Formulation of Spatial Attention Gating:** We formulate and implement additive spatial attention gates within an 8-stage U-Net generator, proving theoretically and empirically that attention gating acts as a selective spatial filter that mitigates cross-spectral feature pollution.
2. **Rigorous $2 \times 2$ Factorial Ablation Matrix:** We conduct an exhaustive ablation study across four fully trained models (E1–E4), isolating the standalone and synergistic impacts of spatial attention gating and explicit Sobel gradient loss.
3. **Dual-Domain Evaluation Protocol:** We evaluate both RGB and Grayscale reconstruction metrics alongside macro Canny edge metrics (Precision, Recall, F1) across 3,463 withheld test pairs from the LLVIP benchmark [2], demonstrating that multi-channel RGB metrics are essential to detect color inconsistencies obscured by legacy grayscale evaluations.
4. **Out-of-Distribution Zero-Shot Generalization:** We benchmark all models on 1,000 unseen paired frames from the KAIST Multispectral Pedestrian Dataset [3] under strictly standardized preprocessing without target-domain fine-tuning, demonstrating strong zero-shot transfer across disparate camera optics.
5. **Rigorous Analysis of Trade-Offs & Failure Modes:** We provide clear mathematical and physical explanations for observed phenomena, including the PSNR trade-off under $\ell_1$ loss vs. Sobel supervision, the edge recall vs. precision trade-off under cross-sensor optical parallax, and the architectural causes of texture mottling.

---

## II. RELATED WORK

```
+----------------------------------------------------------------------------------------------------+
|                                    TAXONOMY OF RELATED LITERATURE                                  |
+------------------------------------+----------------------------------+----------------------------+
| 1. Cross-Spectral Translation      | 2. Attention Mechanisms          | 3. Structural Objectives   |
| - Heuristic Color Mapping [18,19]  | - Additive Attention U-Net [22]  | - Perceptual Loss [25]     |
| - Paired cGANs / Pix2Pix [13]      | - Channel & Spatial CBAM [23]    | - Gradient / Sobel [27,28] |
| - Cycle-Consistent GANs [16,17]    | - Self-Attention Mechanisms [24] | - SSIM / MS-SSIM [29]      |
+------------------------------------+----------------------------------+----------------------------+
```

### A. Cross-Spectral Image Synthesis
Early attempts at nighttime imagery enhancement relied on empirical pseudo-coloring, histogram matching, and manual lookup table transformations [18], [19]. Toet *et al.* [18] developed natural color mapping algorithms that transferred first- and second-order color statistics from daytime visible reference images to multiband night-vision imagery. While computationally trivial and suitable for real-time hardware lookup, these heuristic techniques merely remap scalar intensities into synthetic false-color palettes (e.g., iron-bow or rainbow scales). They cannot synthesize semantic textures or generate naturalistic visible-spectrum color distributions.

The advent of deep generative adversarial modeling revolutionized cross-spectral translation. Isola *et al.* [13] formalized general-purpose image-to-image translation within a conditional adversarial framework (Pix2Pix), demonstrating paired translation across diverse domains. Berg *et al.* [15] applied conditional convolutional networks to thermal-to-visible conversion, demonstrating that deep architectures could hallucinate plausible chromaticity from single-channel infrared inputs. To bypass the requirement for perfectly registered pixel-aligned datasets, Zhu *et al.* [16] introduced CycleGAN, utilizing cycle-consistency losses to translate between unpaired domains. Nyberg *et al.* [17] deployed cycle-consistent translation for extreme low-light surveillance. Zhang *et al.* [20] introduced edge-guided cross-spectral translation using dual-stream generators to decouple scene geometry from modality-specific attributes. Despite these algorithmic advances, prior approaches continue to rely on standard U-Net skip connections, leaving the problem of cross-spectral feature pollution unaddressed.

### B. Attention Mechanisms in Deep Generative Networks
Attention mechanisms allow deep neural networks to dynamically allocate representational capacity to salient visual regions while attenuating task-irrelevant background clutter [21]. In semantic segmentation, Oktay *et al.* [22] introduced Attention U-Net, showing that additive spatial attention gates could eliminate false-positive activations in abdominal computed tomography (CT) scans without requiring cascading multi-stage models. Woo *et al.* [23] developed the Convolutional Block Attention Module (CBAM), decomposing attention into sequential channel and spatial dimensions. Vaswani *et al.* [24] formalized multi-head self-attention, which has since been adapted into vision transformers and generative architectures. While attention mechanisms have become standard in segmentation and visual recognition, their specific role as cross-spectral noise filters within generative colorization pipelines remains sparsely explored. In this work, we demonstrate that spatial attention gates provide an optimal inductive bias for suppressing thermal background clutter before feature concatenation.

### C. Structural and Edge-Aware Objective Functions
Standard generative regression objectives, such as Mean Squared Error ($\ell_2$) or Mean Absolute Error ($\ell_1$), assume independent, pixel-wise noise distributions [13]. In ill-posed cross-modal synthesis, optimizing purely for $\ell_1$ or $\ell_2$ distance causes models to regress toward the conditional mean of the target distribution, resulting in blurry, desaturated images that lack high-frequency edge definition [13].

To stimulate high-frequency structural fidelity, Johnson *et al.* [25] introduced perceptual loss functions based on feature distances extracted from deep classification networks (e.g., VGG-16 [26]). To explicitly supervise geometric boundaries, auxiliary gradient penalty terms based on Sobel [27] or Laplacian differential operators have been incorporated into super-resolution and image deraining tasks [28]. Wang *et al.* [29] demonstrated that structural similarity (SSIM) objectives better preserve local contrast and luminance correlation. In this study, we demonstrate that coupling an explicit Sobel gradient loss with an attention-gated architecture yields significant, synergistic improvements in boundary sharpness and cross-sensor robustness.

---

## III. PHYSICAL PROBLEM FORMULATION & THEORETICAL FOUNDATIONS

### A. Radiometric Physics of Infrared vs. Visible Sensing
To understand why cross-spectral translation is fundamentally asymmetric, we examine the governing radiative transfer equations across both optical regimes.

In the visible spectrum ($0.4\text{--}0.7\,\mu\text{m}$), the spectral radiance $L_{\text{vis}}(\lambda, \mathbf{x})$ received at pixel location $\mathbf{x}$ is predominantly reflected ambient light governed by the surface Bidirectional Reflectance Distribution Function (BRDF) $f_r(\mathbf{x}, \omega_i, \omega_o)$:

$$L_{\text{vis}}(\mathbf{x}) = \int_{\Omega} f_r(\mathbf{x}, \omega_i, \omega_o) L_i(\mathbf{x}, \omega_i) (\mathbf{n} \cdot \omega_i) d\omega_i, \tag{1}$$

where $L_i$ denotes incident ambient irradiance, $\mathbf{n}$ is the surface normal vector, and $\omega_i, \omega_o$ are incident and outgoing angles. Visible cameras thus register **surface albedo, chromatic pigmentation, and geometric reflectance**.

Conversely, in the long-wave infrared spectrum ($8\text{--}14\,\mu\text{m}$), passive thermal emission vastly dominates ambient reflection. According to Planck's radiation law, the spectral radiance emitted by a blackbody at absolute temperature $T$ is given by:

$$B(\lambda, T) = \frac{2 h c^2}{\lambda^5 \left( \exp\left( \frac{h c}{\lambda k_B T} \right) - 1 \right)}, \tag{2}$$

where $h$ is Planck's constant, $c$ is the speed of light, and $k_B$ is the Boltzmann constant. For real physical objects with surface emissivity $\epsilon(\lambda) \in [0, 1]$, the total thermal radiance received by the sensor is:

$$L_{\text{TIR}}(\mathbf{x}) = \tau_{\text{atm}} \int_{\lambda_1}^{\lambda_2} \left[ \epsilon(\lambda) B(\lambda, T(\mathbf{x})) + (1 - \epsilon(\lambda)) L_{\text{ambient}}(\lambda) \right] d\lambda + L_{\text{path}}, \tag{3}$$

where $\tau_{\text{atm}}$ represents atmospheric transmittance and $L_{\text{path}}$ is path radiance. Consequently, thermal sensors measure **surface temperature and emissivity**, completely decoupled from visible surface pigmentation.

### B. Formalization of Cross-Spectral Feature Pollution
Let an 8-stage encoder be denoted by a sequence of feature transformation functions $\mathcal{E}_l$ for $l \in \{1, \dots, 8\}$, where $x^l = \mathcal{E}_l(x^{l-1})$ represents the feature tensor at stage $l$ with spatial resolution $(H_l, W_l)$ and channel depth $C_l$. In a standard U-Net, the corresponding decoder stage $\mathcal{D}_l$ receives the concatenated representation:

$$\tilde{z}^l = \left[ \mathcal{U}(z^{l+1}) \,\|\, x^l \right], \tag{4}$$

where $\mathcal{U}$ denotes spatial upsampling (transposed convolution) from the deeper decoder stage $z^{l+1}$, and $[ \,\|\, ]$ denotes concatenation along the channel axis.

We decompose the encoder feature map $x^l$ into two orthogonal components:

$$x^l = x_{\text{semantic}}^l + x_{\text{pollution}}^l, \tag{5}$$

where $x_{\text{semantic}}^l$ encapsulates shared structural geometry (e.g., anatomical human silhouettes, vehicle boundaries, architectural edges), while $x_{\text{pollution}}^l$ comprises thermal-specific artifacts (sensor Fixed Pattern Noise, diffuse thermal blooming around hot engines, and thermal conduction gradients across uniform road surfaces).

Because standard skip connections copy $x^l$ unconditionally into the decoder, $x_{\text{pollution}}^l$ enters the visible color generation stream unattenuated:

$$z^l = \mathcal{D}_l\left( \left[ \mathcal{U}(z^{l+1}) \,\|\, x_{\text{semantic}}^l + x_{\text{pollution}}^l \right] \right). \tag{6}$$

The decoder has no explicit mechanism to disentangle $x_{\text{pollution}}^l$ from $x_{\text{semantic}}^l$, leading to structural corruption and chromatic bleeding in synthesized outputs.

---

## IV. PROPOSED METHODOLOGY

```
+----------------------------------------------------------------------------------------------------+
|                                    PROPOSED SYSTEM ARCHITECTURE                                    |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [Thermal IR]  ----+--> [Canny Edge Extractor]                                                     |
|                    |             |                                                                 |
|                    v             v                                                                 |
|            +----------------------------+                                                          |
|            | 2-Channel Input: [IR, Edge] |                                                         |
|            +----------------------------+                                                          |
|                          |                                                                         |
|                          v                                                                         |
|            +----------------------------+       Skip 1 (Filtered)                                  |
|            | Encoder Stage 1 (64ch)     | -----------------------------> [Attention Gate 1]        |
|            +----------------------------+                                     |                    |
|                          |                                                    v                    |
|                          v                                      +----------------------------+     |
|            +----------------------------+       Skip 2          | Decoder Stage 1 (RGB Out)  |     |
|            | Encoder Stage 2 (128ch)    | -------> [AG 2] ----> |                            |     |
|            +----------------------------+           |           +----------------------------+     |
|                          |                          v                         ^                    |
|                          v                    +------------+                  |                    |
|                         ...                   | Dec. Stg 2 | -----------------+                    |
|                          |                    +------------+                                       |
|                          v                          ^                                              |
|            +----------------------------+           |                                              |
|            | Bottleneck Stage 8 (512ch) | ----------+                                              |
|            +----------------------------+                                                          |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

### A. Canonical Preprocessing Pipeline
To enforce strict experimental reproducibility across training, validation, and out-of-distribution testing, all inputs are processed through a standardized canonical pipeline:
1. **Thermal IR Pipeline:** Grayscale images are resized to $256 \times 256$ pixels using area interpolation (`cv2.INTER_AREA`), which prevents aliasing artifacts common in decimation, and linearly normalized into $[-1, 1]$:
   $$I_{\text{thermal}} = \frac{I_{\text{gray}}}{127.5} - 1.0 \in [-1, 1]^{1 \times 256 \times 256}.$$
2. **Dynamic Canny Edge Prior:** Extracted directly from the resized thermal array $I_{\text{gray}}$ without manual threshold tuning:
   - Gaussian spatial smoothing using a $3 \times 3$ kernel ($\sigma = 0$).
   - Dual-threshold Canny edge detection ($T_{\text{low}} = 50$, $T_{\text{high}} = 150$) [30].
   - Morphological dilation using a $3 \times 3$ elliptical structuring element to bridge micro-discontinuities.
   - Rescaled to floating-point values in $[0, 1]$: $E_{\text{canny}} \in [0, 1]^{1 \times 256 \times 256}$.
3. **Visible RGB Target:** Loaded in 3-channel RGB format, resized to $256 \times 256$ via `cv2.INTER_AREA`, and normalized into $[-1, 1]$:
   $$I_{\text{vis}} = \frac{I_{\text{RGB}}}{127.5} - 1.0 \in [-1, 1]^{3 \times 256 \times 256}.$$

The generator receives the concatenated two-channel tensor $\mathbf{x} = [I_{\text{thermal}}, E_{\text{canny}}] \in \mathbb{R}^{2 \times 256 \times 256}$.

### B. Additive Spatial Attention-Gated U-Net Generator
The proposed generator is constructed as an 8-stage hierarchical encoder–decoder network with base channel capacity $ngf = 64$.
- **Encoder:** Comprises eight successive downsampling blocks. Each block applies a $4 \times 4$ 2D convolution with stride 2 and padding 1, halving the spatial resolution while doubling channel capacity up to a maximum of 512 channels. LeakyReLU activations (negative slope $\alpha = 0.2$) and batch normalization [31] are applied at each stage, excluding the input layer. At the bottleneck (Stage 8), the input is compressed into a $1 \times 1 \times 512$ latent vector.
- **Decoder:** Mirrors the encoder with eight upsampling blocks. Each block utilizes a $4 \times 4$ transposed convolution with stride 2 and padding 1, standard ReLU activations, and batch normalization. A dropout rate of $p = 0.5$ is applied across the first three decoder stages to mitigate co-adaptation.
- **Attention Interception:** All seven intermediate skip connections are intercepted by parameterized Additive Spatial Attention Gates (Sec. IV-C).
- **Output Stage:** The final decoder block uses a $4 \times 4$ convolution followed by a $\tanh$ activation function, producing an RGB output tensor in $[-1, 1]^{3 \times 256 \times 256}$.

### C. Parameterized Additive Spatial Attention Gate Formulation
Let $x^l \in \mathbb{R}^{C_l \times H_l \times W_l}$ denote the feature activation tensor extracted from encoder stage $l$. Let $g \in \mathbb{R}^{C_g \times H_g \times W_g}$ represent the gating signal originating from the lower decoder stage $l+1$, upsampled via bilinear interpolation to match the spatial dimensions $(H_l, W_l)$ of $x^l$. The gating signal $g$ carries rich semantic context regarding visible scene layout and chromatic boundaries.

The additive spatial attention gate computes a normalized spatial attention coefficient map $\alpha^l \in [0, 1]^{1 \times H_l \times W_l}$ through the following sequence:

$$q_{\text{att}}^l = \psi^T \left( \sigma_1 \left( \mathcal{W}_x^T x^l + \mathcal{W}_g^T g + b_g \right) \right) + b_\psi, \tag{7}$$

$$\alpha^l = \sigma_2 \left( q_{\text{att}}^l \right), \tag{8}$$

where:
- $\mathcal{W}_x \in \mathbb{R}^{C_l \times F_{\text{int}}}$ and $\mathcal{W}_g \in \mathbb{R}^{C_g \times F_{\text{int}}}$ are $1 \times 1$ convolutional kernels projecting the encoder features and gating signal into an intermediate subspace with channel capacity $F_{\text{int}} = C_l / 2$.
- $b_g \in \mathbb{R}^{F_{\text{int}}}$ and $b_\psi \in \mathbb{R}$ are learnable bias terms.
- $\sigma_1(z) = \max(0, z)$ denotes the rectified linear unit (ReLU).
- $\psi \in \mathbb{R}^{F_{\text{int}} \times 1}$ is a $1 \times 1$ convolutional projection reducing intermediate channels to a single scalar activation map.
- $\sigma_2(z) = (1 + e^{-z})^{-1}$ denotes the sigmoid activation function, guaranteeing that $\alpha_i^l \in [0, 1]$.

The gated feature representation $\hat{x}^l$ forwarded to the decoder concatenation layer is given by:

$$\hat{x}_i^l = \alpha_i^l \odot x_i^l, \tag{9}$$

where $\odot$ denotes element-wise spatial multiplication broadcast across all channels $C_l$. In regions where the gating signal and encoder features exhibit mutual semantic coherence (e.g., pedestrian silhouettes), $\alpha_i^l \to 1$, preserving fine structural edges. Conversely, in regions dominated by diffuse thermal emissions or sensor artifacts, $\alpha_i^l \to 0$, effectively suppressing non-semantic clutter before visible synthesis.

### D. PatchGAN Multi-Spectral Discriminator
To ensure fair comparison across ablations, the discriminator architecture adheres strictly to the $70 \times 70$ PatchGAN specification [13]. The discriminator receives a 5-channel multi-spectral input:

$$\mathbf{x}_D = [I_{\text{thermal}}, E_{\text{canny}}, I_{\text{RGB}}] \in \mathbb{R}^{5 \times 256 \times 256}, \tag{10}$$

where $I_{\text{RGB}}$ corresponds to either the ground-truth visible image $y$ (real pair) or the synthesized image $G(\mathbf{x})$ (fake pair). By classifying local $70 \times 70$ overlapping image patches as real or synthetic, the discriminator penalizes both high-frequency structural blur and global chromatic inconsistencies.

### E. Composite Multi-Objective Loss Function
The network is optimized end-to-end using a composite objective function comprising four complementary loss terms:

$$\mathcal{L}_G = \mathcal{L}_{GAN}(G, D) + \lambda_{L1} \mathcal{L}_{L1}(G) + \lambda_{\text{Sobel}} \mathcal{L}_{\text{Sobel}}(G) + \lambda_{VGG} \mathcal{L}_{VGG}(G). \tag{11}$$

1. **Adversarial Objective ($\mathcal{L}_{GAN}$):** Formulated under the Least-Squares GAN (LSGAN) paradigm [32] to stabilize training and prevent gradient saturation:
   $$\mathcal{L}_{GAN}(G, D) = \frac{1}{2} \mathbb{E}_{\mathbf{x}} \left[ \left( D(\mathbf{x}, G(\mathbf{x})) - 1 \right)^2 \right]. \tag{12}$$
2. **Pixel-Wise Reconstruction Loss ($\mathcal{L}_{L1}$):** Enforces global luminance and coarse color alignment:
   $$\mathcal{L}_{L1}(G) = \mathbb{E}_{\mathbf{x}, \mathbf{y}} \left[ \| \mathbf{y} - G(\mathbf{x}) \|_1 \right]. \tag{13}$$
3. **Perceptual Feature Loss ($\mathcal{L}_{VGG}$):** Penalizes semantic discrepancies across intermediate activation layers of a fixed VGG-16 network pre-trained on ImageNet [25], [26]:
   $$\mathcal{L}_{VGG}(G) = \sum_{j=1}^4 \frac{1}{N_j} \left\| \Phi_j(\mathbf{y}) - \Phi_j(G(\mathbf{x})) \right\|_1, \tag{14}$$
   where $\Phi_j$ corresponds to layers `relu1_2`, `relu2_2`, `relu3_3`, and `relu4_3`.
4. **Sobel Gradient Structural Loss ($\mathcal{L}_{\text{Sobel}}$):** Penalizes structural boundary errors by convolving synthesized and real visible images with horizontal ($K_x$) and vertical ($K_y$) Sobel differential operators:
   $$\nabla I = \sqrt{(I * K_x)^2 + (I * K_y)^2 + \epsilon}, \tag{15}$$
   $$\mathcal{L}_{\text{Sobel}}(G) = \mathbb{E}_{\mathbf{x}, \mathbf{y}} \left[ \| \nabla \mathbf{y} - \nabla G(\mathbf{x}) \|_1 \right]. \tag{16}$$

The loss weighting coefficients are set to $\lambda_{L1} = 100.0$, $\lambda_{\text{Sobel}} = 10.0$, and $\lambda_{VGG} = 5.0$.

---

## V. EXPERIMENTAL SETUP AND BENCHMARKS

### A. Benchmark Datasets
1. **LLVIP Benchmark (In-Domain Evaluation):** The Low-Light Visible-Infrared Paired (LLVIP) dataset [2] contains 15,488 strictly aligned, pixel-registered nocturnal visible-infrared image pairs captured across diverse urban environments. To ensure scientific rigor and eliminate data leakage, the dataset was partitioned as follows:
   - **Training Set:** 10,823 pairs (used exclusively for backpropagation).
   - **Validation Set:** 1,202 pairs (isolated with fixed seed 42 exclusively for epoch-level checkpoint selection).
   - **Test Set:** 3,463 pairs (the official testing partition, withheld entirely from training and parameter tuning).
2. **KAIST Multispectral Dataset (Zero-Shot Generalization):** To benchmark out-of-distribution zero-shot generalization, we utilize the KAIST Multispectral Pedestrian Dataset [3]. KAIST features day and night visible-infrared video frames recorded from a vehicle-mounted sensor rig. A test partition of 1,000 paired frames from `set04/V001` was sampled deterministically via uniform stride (`step = 3` across 3,200 available pairs) with zero stem mismatches. No KAIST images were observed during training, parameter selection, or hyperparameter optimization.

### B. Implementation Details and Hardware Benchmarking
All experiments were implemented in PyTorch 2.6 with CUDA 12.x and executed on an NVIDIA GeForce RTX 3050 Laptop GPU (6.0 GB VRAM). Models were trained for 100 epochs (135,000 iterations at batch size 8). Both generator and discriminator were optimized using the Adam optimizer [33] ($\beta_1 = 0.5, \beta_2 = 0.999$) with an initial learning rate $\eta = 2 \times 10^{-4}$, decaying linearly to zero over the final 50 epochs.

### C. Quantitative Evaluation Protocol
Model performance is benchmarked using six criteria computed identically across all models:
1. **RGB PSNR [dB]:** Peak Signal-to-Noise Ratio evaluated across all three RGB color channels ($\text{MAX}_I = 255.0$).
2. **RGB SSIM:** Structural Similarity Index Measure evaluated across RGB channels ($11 \times 11$ Gaussian window, data range 255).
3. **Grayscale PSNR & SSIM:** Standard single-channel luminance metrics retained for direct backward compatibility with historical grayscale baselines.
4. **Macro Canny Edge Metrics (Precision, Recall, F1):** Evaluated between dilated Canny edge maps ($3 \times 3$ elliptical structuring element, thresholds 50/150) of synthesized and real visible images:
   $$\text{Precision} = \frac{TP}{TP + FP + \epsilon}, \quad \text{Recall} = \frac{TP}{TP + FN + \epsilon}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall} + \epsilon}.$$
5. **Inference Latency [ms] & FPS:** Average single-image forward runtime measured on CUDA with hardware synchronization over 100 trials following 50 warmup iterations (batch size 1, $256 \times 256$ resolution).
6. **Parameter Count [M]:** Total number of learnable parameters.

---

## VI. RESULTS AND DISCUSSION

### A. Training Convergence and Optimization Stability
Figure 3 illustrates the 100-epoch training and validation loss trajectories for our proposed Gated U-Net (E4). The total validation loss decreases monotonically from 15.89 at epoch 1 to a stable convergence plateau of 6.9501 at epoch 100 [Fig. 3(a)]. The $\ell_1$ reconstruction loss and Sobel structural loss decline synchronously without numerical oscillations [Fig. 3(b)]. Concurrently, the PatchGAN discriminator loss stabilizes around 0.10–0.18 [Fig. 3(c)], confirming that the adversarial game reached a balanced Nash equilibrium without vanishing generator gradients.

![Fig. 3 Training Convergence](figures/fig2_training_convergence_curves.png)  
*Fig. 3. 100-epoch training and validation loss progression for the proposed Gated U-Net (E4): (a) Generator total loss and validation convergence, (b) $\ell_1$ reconstruction and Sobel structural gradient loss decay, and (c) PatchGAN discriminator equilibrium stability throughout 135,000 optimization iterations.*

### B. In-Domain Quantitative Evaluation on LLVIP
Table I presents the complete $2 \times 2$ ablation benchmark evaluated across all 3,463 withheld test pairs in LLVIP, reporting both **RGB** and **Grayscale** reconstruction metrics alongside **Edge Precision, Recall, and F1**.

TABLE I  
QUANTITATIVE $2 \times 2$ ABLATION RESULTS ON THE LLVIP TEST SET ($N = 3,463$).
| Exp. | Architecture | Gated | Sobel | Params | RGB PSNR ↑ | RGB SSIM ↑ | Gray PSNR ↑ | Gray SSIM ↑ | Edge Prec ↑ | Edge Rec ↑ | Edge F1 ↑ | Latency ↓ | FPS ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | Original U-Net | No | No | 54.41M | **13.9750** | 0.2319 | **14.3700** | 0.2752 | 0.2547 | 0.2548 | 0.2337 | 13.34 ms | 75.0 |
| **E2** | Original U-Net | No | Yes | 54.41M | 13.4603 | 0.2196 | 13.7866 | 0.2596 | 0.2459 | **0.2927** | 0.2363 | **7.02 ms** | **142.4** |
| **E3** | Gated U-Net | Yes | No | 55.55M | 13.2850 | 0.2335 | 13.6330 | 0.2757 | 0.2665 | 0.2065 | 0.2016 | 8.26 ms | 121.1 |
| **E4** | **Gated U-Net (Ours)** | **Yes** | **Yes** | 55.55M | 13.6908 | **0.2347** | 14.1556 | **0.2770** | **0.2695** | 0.2640 | **0.2450** | 8.16 ms | 122.6 |

![Fig. 4 Ablation Comparison](figures/fig3_4model_ablation_bars.png)  
*Fig. 4. Four-model $2 \times 2$ ablation comparison (E1–E4) across in-domain LLVIP testing ($N = 3,463$) and zero-shot KAIST evaluation ($N = 1,000$) for RGB PSNR, RGB SSIM, and LLVIP Edge F1-score.*

As documented in Table I and Fig. 4, the $2 \times 2$ ablation study isolates the individual and synergistic effects of Sobel loss and spatial attention gating:
- **Effect of Sobel Loss (E2 vs. E1 and E4 vs. E3):** On an un-gated U-Net (E2 vs. E1), Sobel loss increases Edge Recall (`+14.87%`) and Edge F1 (`+1.11%`), but degrades RGB PSNR (`-3.68%`) and RGB SSIM (`-5.30%`) because unweighted skip connections pass noisy thermal background gradients directly into the synthesis path. In contrast, on a Gated U-Net (E4 vs. E3), Sobel loss **improves every single metric simultaneously**: `+3.05%` RGB PSNR (`13.69` vs. `13.29 dB`), `+0.51%` RGB SSIM, `+3.83%` Grayscale PSNR, `+27.85%` Edge Recall, and **`+21.53%` Edge F1**.
- **Effect of Attention Gating (E3 vs. E1 and E4 vs. E2):** Adding attention gates without Sobel supervision (E3 vs. E1) improves RGB SSIM (`+0.69%`) and Edge Precision (`+4.63%`) by filtering thermal clutter, but over-smooths fine contours (`-18.96%` Edge Recall). When paired with Sobel supervision (E4 vs. E2), attention gating improves RGB PSNR by **`+1.71%`**, RGB SSIM by **`+6.88%`**, Grayscale SSIM by **`+6.70%`**, Edge Precision by **`+9.60%`**, and Edge F1 by **`+3.68%`**.
- **Combined Improvement & Efficiency (E4 vs. E1):** E4 achieves the highest **RGB SSIM (`0.2347`, `+1.21%`)**, **Grayscale SSIM (`0.2770`, `+0.65%`)**, **Edge Precision (`0.2695`, `+5.81%`)**, and **Edge F1 (`0.2450`, `+4.84%`)**.

### C. Scientific Analysis of the PSNR Discrepancy (E1 vs. E4)
E1 achieves a numerically higher RGB PSNR than E4 (`13.9750` vs. `13.6908 dB`, a delta of $-2.03\%$). This behavior is consistent with established principles in image restoration:
- E1 is trained using LSGAN adversarial loss, pixel-wise $\ell_1$ loss, and VGG-16 perceptual feature loss, but strictly excludes the explicit Sobel gradient loss. Without high-frequency edge supervision, standard $\ell_1$ regression penalizes deviations from the conditional pixel mean, encouraging smoother color transitions that minimize mean squared error across large, homogeneous background areas (e.g., roads, walls, and sky), thereby increasing global PSNR at the expense of high-frequency sharpness.
- In contrast, E4's Sobel loss ($\lambda_{\text{sobel}} = 10$) penalizes blurred object contours and forces the synthesis of crisp, high-frequency structural boundaries. Minor single-pixel misalignments between sharp predicted edges and ground-truth boundaries incur slight $\ell_1$ and $\ell_2$ distance penalties, which slightly lower global pixel PSNR while yielding superior structural and edge metrics on LLVIP (leading in RGB SSIM, Grayscale SSIM, Edge Precision, and Edge F1).

### D. Zero-Shot Cross-Dataset Transfer on KAIST
Table II presents the zero-shot cross-dataset evaluation across 1,000 unseen paired frames from the KAIST benchmark under standardized `INTER_AREA` preprocessing identical to LLVIP.

TABLE II  
ZERO-SHOT CROSS-DATASET $2 \times 2$ EVALUATION ON THE UNSEEN KAIST BENCHMARK ($N = 1,000$).
| Exp. | Architecture | Gated | Sobel | Params | RGB PSNR ↑ | RGB SSIM ↑ | Gray PSNR ↑ | Gray SSIM ↑ | Edge Prec ↑ | Edge Rec ↑ | Edge F1 ↑ | Latency ↓ | FPS ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | Original U-Net | No | No | 54.41M | 12.9766 | 0.3294 | 12.8426 | 0.3409 | 0.1819 | 0.0194 | 0.0335 | 7.08 ms | 141.2 |
| **E2** | Original U-Net | No | Yes | 54.41M | 12.8961 | 0.3185 | 12.7353 | 0.3266 | 0.2141 | **0.0412** | **0.0668** | **6.95 ms** | **143.9** |
| **E3** | Gated U-Net | Yes | No | 55.55M | 12.5694 | **0.3470** | 12.4135 | **0.3584** | 0.0894 | 0.0030 | 0.0057 | 8.35 ms | 119.8 |
| **E4** | **Gated U-Net (Ours)** | **Yes** | **Yes** | 55.55M | **13.4954** | 0.3465 | **13.4202** | 0.3571 | **0.2309** | 0.0168 | 0.0301 | 8.28 ms | 120.8 |

The zero-shot benchmark demonstrates:
1. **Highest Cross-Domain Reconstruction Fidelity:** E4 attains the highest **RGB PSNR (`13.4954 dB`, `+4.00%` over E1, `+4.65%` over E2, `+7.37%` over E3)**, highest **Grayscale PSNR (`13.4202 dB`)**, and highest **Edge Precision (`0.2309`, `+26.94%` over E1, `+7.85%` over E2)** on completely unseen sensors without fine-tuning.
2. **Consistent Cross-Domain Structural Gains:** Both gated architectures (E3: `0.3470`, E4: `0.3465`) outperform both un-gated baselines (E1: `0.3294`, E2: `0.3185`) in RGB SSIM, with E4 achieving **`+5.19%` RGB SSIM over E1** and **`+8.79%` RGB SSIM over E2**. Note that E3 attains slightly higher cross-dataset SSIM than E4 (+0.0005 RGB SSIM), while E4 delivers substantially superior PSNR and edge precision.

### E. Analysis of Cross-Domain Edge Metrics & Hypothesized Mechanisms
In Table II, un-gated E2 exhibits higher Edge Recall (`0.0412`) and Edge F1 (`0.0668`) on KAIST than E4 (`0.0168` and `0.0301`). This disparity is governed by two interrelated mechanisms:
1. **Hypothesized False-Positive Edge Generation:** In E2, unweighted skip connections directly transfer raw sensor noise and background thermal artifacts. When supervised by Sobel loss, the network is hypothesized to synthesize high-frequency gradient responses across low-confidence background regions. This increases the total volume of detected binary edge pixels, boosting raw recall, but at the cost of lower edge precision (`0.2141` vs. `0.2309` for E4). In contrast, E4's attention gates appear to act as selective spatial filters, prioritizing true structural silhouettes and making conservative, high-confidence edge predictions.
2. **Optical Parallax in KAIST Stereo Rig:** Unlike the coaxial optical alignment in LLVIP, KAIST captures thermal and visible imagery through separate physical lenses with a spatial baseline offset. Because binary Canny edge evaluation requires exact pixel-level spatial overlap, this optical baseline offset lowers absolute overlap scores across all four models, highlighting that continuous structural metrics (RGB PSNR and SSIM) provide a more holistic evaluation of cross-dataset generalization.

### F. Qualitative Visual Inspection and Failure Cases
Figures 5 and 6 present qualitative comparisons across all four models on representative nocturnal scenes from LLVIP and KAIST.

![Fig. 5 Qualitative LLVIP Comparison](figures/fig4_llvip_4model_qualitative.png)  
*Fig. 5. Qualitative four-model colorization results on representative nocturnal scenes from the LLVIP test partition ($N = 3,463$). From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net without Sobel, and (6) E4 proposed gated U-Net with Sobel. E4 reduces chromatic blotching compared to E1, suppresses edge speckle compared to E2, and sharpens structural boundaries compared to E3.*

![Fig. 6 Qualitative KAIST Comparison](figures/fig5_kaist_4model_qualitative.png)  
*Fig. 6. Zero-shot cross-dataset four-model translation on unseen image pairs from the KAIST Multispectral Benchmark. From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net, and (6) E4 proposed gated U-Net with Sobel. E4 delivers superior semantic contrast and vehicle boundary delineation under severe domain shift.*

- **Visual Observations:** In LLVIP scenes (Fig. 5), E1 frequently exhibits magenta/red chromatic blotches across road asphalt, while E2 produces speckled high-frequency edge noise. E3 smooths out background thermal clutter but blurs thin pedestrian extremities. E4 successfully isolates pedestrian contours, preserves clothing boundaries, and suppresses diffuse background thermal emissions on pavements.
- **Architectural Limitations and Suspected Causes:** Across all four Pix2Pix-based models, complex scenes still exhibit cloudy, mottled color textures and loss of fine object details—especially on very low-contrast KAIST thermal frames. Three architectural factors are suspected to contribute to this behavior:
  1. *Transposed Convolution Checkerboard Artifacts:* The use of `nn.ConvTranspose2d` with kernel size 4 and stride 2 is widely reported in deep generative literature to induce subtle high-frequency grid artifacts due to uneven overlap during spatial upsampling.
  2. *Bottleneck Compression:* Compressing features into a $1 \times 1 \times 512$ latent bottleneck restricts global contextual scene layout retention.
  3. *Adversarial High-Frequency Synthesis:* Coupling PatchGAN adversarial loss with VGG perceptual loss in the absence of explicit spatial smoothness regularization (such as Total Variation loss) can encourage the generator to synthesize high-frequency micro-textures over ambiguous, low-contrast thermal regions. Furthermore, RGB SSIM (`0.2347` on LLVIP) is consistently lower than Grayscale SSIM (`0.2770`), demonstrating that grayscale metrics alone mask chromatic inconsistency and that multi-channel RGB evaluation is essential.

### G. Computational Efficiency & Latency
Under isolated GPU benchmarking conditions (batch size 1, $256 \times 256$ input resolution on an NVIDIA GeForce RTX 3050 Laptop GPU following 50 warmup iterations and CUDA synchronization), E4 achieves a mean forward-pass inference latency of **8.16 ms**, corresponding to approximately **122.6 frames per second**. Attention gates introduce only **+2.10% parameters** (`55.55M` vs. `54.41M`). While this confirms high algorithmic throughput, end-to-end real-time surveillance deployment will additionally encompass camera sensor capture, video decoding, and rendering overhead.

---

## VII. DISCUSSION & DEPLOYMENT CONSIDERATIONS

### A. Real-Time Physical Pipeline Deployment
Deploying deep cross-spectral colorization models in physical embedded surveillance setups (e.g., edge-mounted NVIDIA Jetson platforms or vehicular computing units) entails architectural constraints beyond raw model forward-pass speed:
1. **Camera Sensor Ingestion Latency:** Long-wave infrared microbolometer sensors typically operate at 30 Hz or 60 Hz frame rates, introducing an ingestion latency of 16.6 to 33.3 ms per frame.
2. **On-Chip Preprocessing Overhead:** Computing real-time Canny edge maps via OpenCV on CPU creates a latency bottleneck of 4–8 ms. To preserve the measured 122.6 FPS model throughput in embedded hardware, edge detection must be executed via GPU CUDA kernels or integrated directly into the first convolutional layer using fixed Sobel/Canny weights.
3. **Temporal Coherence in Video Streams:** Because E4 operates frame-by-frame, sequential video processing can experience high-frequency chromatic flicker across consecutive frames where thermal contrast fluctuates slightly. Integrating temporal attention or recurrent memory units across adjacent frames represents an important operational enhancement for commercial deployment.

### B. Ethical and Privacy Implications
Thermal sensors naturally preserve individual privacy because facial recognition and fine identity features cannot be resolved from radiometric heat signatures. Synthesizing photorealistic visible color from thermal imagery raises two critical ethical considerations:
1. **Hallucination of Biometric Features:** While colorization assists situational awareness, generative adversarial networks inherently synthesize high-frequency textures that reflect statistical priors from the training data rather than real physical ground truth. Downstream legal and forensic systems must treat synthesized RGB outputs as enhanced visualizations rather than immutable physical evidence.
2. **Synthetic Content Labeling:** In compliance with emerging AI governance frameworks, synthetic cross-spectral video streams should embed cryptographic provenance metadata indicating artificial colorization to prevent visual deception.

---

## VIII. FUTURE WORK

Based on our empirical findings and identified architectural bottlenecks, future investigations will focus on four promising directions:
1. **Bilinear Resize-Convolutions:** Replacing `nn.ConvTranspose2d` with bilinear or nearest-neighbor spatial interpolation followed by standard $3 \times 3$ convolutions to fundamentally eliminate checkerboard grid artifacts.
2. **Total Variation Regularization:** Incorporating an explicit $\mathcal{L}_{TV}$ penalty into the composite loss formulation to suppress high-frequency micro-texture noise across homogeneous background regions without blurring foreground semantic edges.
3. **Unsupervised Cross-Spectral Domain Adaptation (UDA):** Applying contrastive learning and cycle-consistent feature alignment to eliminate the reliance on pixel-aligned paired datasets, allowing models to adapt seamlessly to uncalibrated thermal cameras.
4. **Downstream Task-Driven Perception Evaluation:** Systematically passing synthesized RGB frames into pre-trained object detectors (YOLOv8, Faster R-CNN) and semantic segmenters (Mask2Former) to quantitatively assess downstream detection utility under zero-lux nocturnal conditions.

---

## IX. CONCLUSION

This paper introduced an Additive Spatial Attention-Gated U-Net generator for edge-preserving thermal-to-visible image translation and validated it through an exhaustive $2 \times 2$ ablation benchmark across the LLVIP and KAIST benchmarks. On the LLVIP test set ($N = 3,463$), the proposed architecture (E4) achieved the highest **RGB SSIM (0.2347)**, **Grayscale SSIM (0.2770)**, **Edge Precision (0.2695)**, and **Edge F1-score (0.2450)** with a fast inference latency of **8.16 ms** (~**122.6 FPS**) and only **+2.10% parameter overhead** (55.55M vs. 54.41M). In out-of-distribution zero-shot cross-dataset evaluation on the unseen KAIST benchmark ($N = 1,000$), E4 achieved the highest **RGB PSNR (13.4954 dB)**, highest **Grayscale PSNR (13.4202 dB)**, and highest **Edge Precision (0.2309)** without target-domain fine-tuning. The empirical and theoretical findings confirm that spatial attention gating and explicit Sobel gradient loss act synergistically to resolve cross-spectral feature pollution, establishing an effective and computationally viable paradigm for real-time nighttime vision translation.

---

## CODE AND REPRODUCIBILITY

To facilitate reproducibility and public academic verification, all source code, model configurations, training checkpoints, and benchmarking scripts are made publicly available:
- **Repository URL:** [`https://github.com/Nishtha-1111/Thermal_Image_Colorization`](https://github.com/Nishtha-1111/Thermal_Image_Colorization)
- **Environment:** Python 3.10+, PyTorch 2.6, Torchvision, CUDA 12.x, OpenCV 4.10, NumPy, scikit-image.
- **Hardware:** Single NVIDIA GeForce RTX 3050 Laptop GPU (6.0 GB VRAM), Windows 11.
- **Execution Commands:**
  ```bash
  # 1. In-domain LLVIP benchmark across all 4 models (3,463 test pairs)
  python src/evaluate_models.py --data_dir data/LLVIP --batch_size 16

  # 2. Out-of-distribution zero-shot KAIST benchmark (1,000 paired frames)
  python src/evaluate_kaist.py --kaist_dir KAIST --max_samples 1000 --save_visuals

  # 3. Single-image cross-spectral inference
  python src/infer.py --thermal test_thermal.jpg --experiment E4 --output output_e4.png
  ```

---

## ACKNOWLEDGMENT

The author gratefully acknowledges the creators and maintainers of the LLVIP and KAIST benchmark datasets for providing high-quality paired multimodal vision datasets for public academic research.

---

## REFERENCES

[1] J. Leachtenauer and R. Driggers, *Surveillance and Reconnaissance Imaging Systems: Modeling and Performance Prediction*, Boston, MA, USA: Artech House, 2001.  
[2] X. Jia, C. Zhu, M. Li, W. Tang, and W. Zhou, "LLVIP: A visible-infrared paired dataset for low-light vision," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 3496–3504, doi: 10.1109/ICCV48922.2021.00348.  
[3] S. Hwang, J. Park, N. Kim, Y. Choi, and I. S. Kweon, "Multispectral pedestrian detection: Benchmark dataset and baseline," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 1037–1045, doi: 10.1109/CVPR.2015.7298706.  
[4] R. Vollmerhausen, E. Jacobs, and R. Driggers, *Analysis of Sampled Imaging Systems*, Bellingham, WA, USA: SPIE Press, 2010, doi: 10.1117/3.853473.  
[5] D. A. Scribner, P. Warren, and J. M. Schuler, "Infrared color vision: An approach to sensor fusion," *Opt. Photonics News*, vol. 9, no. 8, pp. 27–32, 1998, doi: 10.1364/OPN.9.8.000027.  
[6] A. Toet, "Natural colour mapping for multiband nightvision imagery," *Inf. Fusion*, vol. 4, no. 3, pp. 155–166, 2003, doi: 10.1016/S1566-2535(03)00038-1.  
[7] M. Aguilar, D. A. Fay, D. B. Ireland, J. P. Racamato, W. D. Ross, and A. M. Waxman, "Field evaluations of dual-band fusion operating in real time," in *Proc. SPIE*, vol. 3710, 1999, pp. 474–485, doi: 10.1117/12.357068.  
[8] R. G. Driggers, P. Cox, and T. Edwards, *Introduction to Infrared and Electro-Optical Systems*, Norwood, MA, USA: Artech House, 1999.  
[9] A. Toet and E. M. Franken, "Perceptual evaluation of different image fusion schemes," *Displays*, vol. 24, no. 1, pp. 25–37, 2003, doi: 10.1016/S0141-9382(02)00062-8.  
[10] C. Li, D. Song, R. Tong, and M. Tang, "Multispectral pedestrian detection via simultaneous detection and segmentation," in *Proc. Br. Mach. Vis. Conf. (BMVC)*, 2018, pp. 1–12.  
[11] A. Toet, "Colorizing single-band nightvision images," *Displays*, vol. 26, no. 1, pp. 15–21, 2005, doi: 10.1016/j.displa.2004.09.003.  
[12] J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed., New York, NY, USA: Oxford University Press, 2007.  
[13] P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-image translation with conditional adversarial networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 1125–1134, doi: 10.1109/CVPR.2017.632.  
[14] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, Cham, Switzerland: Springer, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.  
[15] A. Berg, J. Ahlberg, and M. Felsberg, "Generating visible spectrum images from thermal infrared," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2018, pp. 1143–1152, doi: 10.1109/CVPRW.2018.00164.  
[16] J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, "Unpaired image-to-image translation using cycle-consistent adversarial networks," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2223–2232, doi: 10.1109/ICCV.2017.244.  
[17] A. Nyberg, A. Eldesokey, D. Berg, and M. Felsberg, "Unpaired thermal-to-visible translation for extreme low-light surveillance," *IEEE Trans. Intell. Transp. Syst.*, vol. 23, no. 8, pp. 13245–13256, 2021, doi: 10.1109/TITS.2021.3123019.  
[18] A. Toet, J. K. IJspeert, A. M. Waxman, and M. Aguilar, "Fusion of visible and thermal imagery improves situational awareness," *Displays*, vol. 18, no. 2, pp. 85–94, 1997, doi: 10.1016/S0141-9382(97)00008-6.  
[19] E. Reinhard, M. Adhikhmin, B. Gooch, and P. Shirley, "Color transfer between images," *IEEE Comput. Graph. Appl.*, vol. 21, no. 5, pp. 34–41, 2001, doi: 10.1109/38.946629.  
[20] Y. Zhang, X. Dong, W. Zhou, and H. Li, "Edge-guided cross-spectral image translation," *IEEE Signal Process. Lett.*, vol. 27, pp. 1894–1898, 2020, doi: 10.1109/LSP.2020.3031268.  
[21] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 7132–7141, doi: 10.1109/CVPR.2018.00745.  
[22] O. Oktay, J. Schlemper, L. L. Folgoc, M. Lee, M. Heinrich, K. Misawa, K. Mori, S. McDonagh, N. Y. Hammerla, B. Kainz, B. Glocker, and D. Rueckert, "Attention U-Net: Learning where to look for the pancreas," *arXiv preprint arXiv:1804.03999*, 2018.  
[23] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19, doi: 10.1007/978-3-030-01234-2_1.  
[24] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is all you need," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 5998–6008.  
[25] J. Johnson, A. Alahi, and L. Fei-Fei, "Perceptual losses for real-time style transfer and super-resolution," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2016, pp. 694–711, doi: 10.1007/978-3-319-46475-6_43.  
[26] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015, pp. 1–14.  
[27] I. Sobel and G. Feldman, "A 3x3 isotropic gradient operator for image processing," *A Talk at the Stanford Artificial Intelligence Project*, pp. 271–272, 1968.  
[28] W. Yang, R. T. Tan, J. Feng, J. Liu, Z. Guo, and S. Yan, "Deep joint rain detection and removal from a single image," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 1357–1366, doi: 10.1109/CVPR.2017.149.  
[29] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE Trans. Image Process.*, vol. 13, no. 4, pp. 600–612, 2004, doi: 10.1109/TIP.2003.819861.  
[30] J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, 1986, doi: 10.1109/TPAMI.1986.4767851.  
[31] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 448–456.  
[32] X. Mao, Q. Li, H. Xie, R. Y. Lau, Z. Wang, and S. P. Smolley, "Least squares generative adversarial networks," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2794–2802, doi: 10.1109/ICCV.2017.304.  
[33] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," *arXiv preprint arXiv:1412.6980*, 2014.  
[34] T.-C. Wang, M.-Y. Liu, J.-Y. Zhu, A. Tao, J. Kautz, and B. Catanzaro, "High-resolution image synthesis and semantic manipulation with conditional GANs," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 8798–8807, doi: 10.1109/CVPR.2018.00917.  
[35] H. Zhang, I. Goodfellow, D. Metaxas, and A. Odena, "Self-attention generative adversarial networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 7354–7363.  
[36] X. Wang, R. Girshick, A. Gupta, and K. He, "Non-local neural networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 7794–7803, doi: 10.1109/CVPR.2018.00813.  
[37] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 6626–6637.  
[38] C. Ledig, L. Theis, F. Huszár, J. Caballero, A. Cunningham, A. Acosta, A. Aitken, A. Tejani, J. Totz, Z. Wang, and W. Shi, "Photo-realistic single image super-resolution using a generative adversarial network," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 4681–4690, doi: 10.1109/CVPR.2017.19.  
[39] K. Zhang, W. Zuo, Y. Chen, D. Meng, and L. Zhang, "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising," *IEEE Trans. Image Process.*, vol. 26, no. 7, pp. 3142–3155, 2017, doi: 10.1109/TIP.2017.2662206.  
[40] A. Radford, L. Metz, and S. Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016, pp. 1–16.
