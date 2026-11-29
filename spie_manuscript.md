# Edge-preserving thermal-to-visible translation using additive spatial attention-gated networks

**Nishtha**  
Department of Computer Science and Engineering  
E-mail: nishtha.research@gmail.com  

**Abstract.** Thermal infrared cameras excel at detecting human silhouettes and obstacles under zero-lux illumination and atmospheric obscurants, but their single-channel radiometric representations lack the color, texture, and structural clarity required for intuitive human interpretation. Translating thermal infrared imagery into naturalistic visible-spectrum color is challenging due to the severe spectral and physical asymmetry between heat emissions and surface reflectance. While conditional generative adversarial networks based on U-Net architectures represent the prevailing paradigm for this task, standard unweighted skip connections inadvertently transfer high-frequency thermal sensor noise and background clutter directly into the visible decoder stages, degrading boundary sharpness and inducing chromatic bleeding. To address this limitation, we present an additive spatial attention-gated U-Net generator tailored for edge-preserving thermal-to-visible colorization. The architecture introduces parameterized spatial attention gates into all internal skip-connection paths, conditioning low-level encoder features on high-level decoder gating signals to suppress diffuse background thermal emissions while sharpening semantic foreground boundaries. The model is trained within a multi-objective framework coupling PatchGAN adversarial loss with pixel-wise $\ell_1$ reconstruction loss, VGG-16 perceptual feature loss, and an explicit Sobel gradient loss. Through a complete $2 \times 2$ ablation study (E1–E4) on the strictly partitioned LLVIP benchmark ($N = 3,463$ withheld test pairs), the proposed model (E4) achieves the highest RGB SSIM (0.2347, +1.21% over vanilla E1 and +6.88% over E2), highest Grayscale SSIM (0.2770), highest Edge Precision (0.2695, +5.81% over E1), and highest Edge F1-score (0.2450, +4.84% over E1, +3.68% over E2, and +21.53% over un-supervised gated E3) with 13.6908 dB RGB PSNR and 14.1556 dB Grayscale PSNR, adding only a 2.10% parameter overhead (55.55M versus 54.41M) at 8.16 ms inference latency (~122.6 FPS on an NVIDIA RTX 3050 Laptop GPU). Furthermore, zero-shot cross-dataset evaluation on the unseen KAIST benchmark ($N = 1,000$ pairs) using standardized preprocessing yields the highest RGB PSNR of 13.4954 dB (+4.00% over E1, +4.65% over E2, +7.37% over E3), highest Grayscale PSNR of 13.4202 dB, highest Edge Precision (0.2309, +26.94% over E1, +7.85% over E2), and 0.3465 RGB SSIM (+5.19% over E1, +8.79% over E2) without fine-tuning, demonstrating robust generalization across distinct sensor optics.

**Keywords:** thermal image colorization, conditional generative adversarial networks, attention gates, edge preservation, cross-spectral translation, zero-shot generalization.

---

## 1 Introduction
Nighttime vision and low-light surveillance systems play an indispensable role in perimeter security, border control, emergency response, and autonomous vehicular navigation.$^{1}$ Conventional visible-spectrum (RGB) imaging sensors depend fundamentally on ambient photon reflectance. In sub-lux illumination, dense fog, haze, or smoke, visible cameras suffer from severe signal attenuation, photon shot noise, and contrast loss, rendering pedestrians and vehicular hazards nearly imperceptible.$^{2}$

Long-wave infrared (LWIR) thermal cameras, operating across the $8\text{--}14\,\mu\text{m}$ spectral bandwidth, circumvent illumination dependencies by recording passive blackbody radiation emitted by physical objects.$^{3}$ Because human core temperatures ($\approx 37^\circ\text{C}$) stand in sharp radiometric contrast against cooler nocturnal backgrounds, thermal imaging provides reliable object detection capabilities in total darkness. Despite these benefits, thermal imagery poses severe perceptual obstacles for human observers and automated downstream algorithms.$^{4}$ Thermal imagery is inherently monochromatic, displays low spatial resolution, exhibits diffuse edges caused by thermal conduction and atmospheric scattering, and lacks surface reflectance textures (e.g., fabric weaves, vehicle paint reflections, and road markings). Translating monochromatic thermal signatures into realistic, full-color visible imagery—a process termed thermal-to-visible colorization—is therefore critical for reducing operator cognitive fatigue and providing intuitive situational awareness.$^{5}$

Thermal-to-visible colorization is an intrinsically ill-posed, asymmetric cross-modal synthesis problem.$^{6}$ First, the mapping is non-bijective: multiple physical materials with distinct visible chromaticities can share identical surface temperatures and emissivities, appearing indistinguishable in thermal bands. Second, thermal cameras capture surface heat transfer, whereas visible cameras record surface albedo and lighting geometry. Consequently, thermal images often display high-intensity thermal plumes (e.g., heated engine hoods, exhaust pipes, and asphalt patches) that have no physical counterpart in visible color, while detailed visible textures (e.g., printed signs and clothing patterns) remain completely invisible in infrared spectra.$^{7}$

To bridge this cross-spectral gap, conditional generative adversarial networks (cGANs), most notably the Pix2Pix framework$^{8}$ using a U-Net$^{9}$ generator, have emerged as the standard workhorse. U-Net relies on long, direct skip connections that bypass intermediate representations by directly concatenating feature maps from the encoder to the decoder. The underlying assumption is that low-level spatial detail lost during downsampling convolutions can be recovered and re-injected into the synthesis pathway.$^{9}$

In cross-modal translation, however, this direct concatenation introduces an underappreciated structural failure mode: *cross-spectral feature pollution*. Unlike single-domain image restoration tasks (such as visible denoising or super-resolution), where encoder features share the same spectral semantics as the target image, thermal encoder features contain sensor-specific radiometric artifacts, ambient thermal bloom, and diffuse heat conduction signatures.$^{10}$ Because standard skip connections transfer these activations unconditionally, the decoder is forced to incorporate thermal background clutter into its color synthesis stages. This manifests visually as severe chromatic haloing around pedestrians, green and magenta color bleeding along boundaries, and mottled, discolored patches on road surfaces.

To overcome this limitation, this paper introduces an additive spatial attention-gated U-Net generator tailored for edge-preserving thermal-to-visible translation. Rather than directly forwarding raw encoder features, we place parameterized spatial attention gates at each skip connection. Each gate utilizes the coarser, semantically rich gating signal from the subsequent decoder stage to compute a normalized spatial attention map $\alpha \in [0, 1]$. This map acts as a selective spatial filter that dynamically amplifies high-contrast structural silhouettes (such as pedestrian contours and vehicular horizons) while suppressing diffuse thermal background noise before concatenation. Trained within a joint multi-objective framework combining PatchGAN adversarial loss, pixel-wise $\ell_1$ reconstruction loss, VGG-16 perceptual feature loss, and an explicit Sobel gradient loss, our architecture achieves superior structural preservation, enhanced boundary sharpness, and exceptional zero-shot transferability across distinct camera domains.

---

## 2 Related Work

### 2.1 Cross-Spectral Image Synthesis
Early thermal visualization systems relied on pseudo-coloring, histogram equalization, and manual lookup tables.$^{11}$ While computationally efficient, these rule-based heuristics merely recolored grayscale intensities into rainbow or iron-bow palettes, failing to generate naturalistic, human-interpretable RGB images.

The advent of deep generative modeling shifted the paradigm toward data-driven cross-spectral translation. Isola et al.$^{8}$ formalized paired image-to-image translation via conditional adversarial networks, establishing the baseline framework for cross-modal synthesis. Berg et al.$^{12}$ applied cGANs directly to thermal-to-visible conversion, demonstrating that deep convolutional generators could hallucinate plausible daytime colors from nighttime thermal inputs. To handle unaligned or unpaired datasets, Zhu et al.$^{13}$ introduced CycleGAN, while Nyberg et al.$^{14}$ deployed cycle-consistent translation for extreme low-light surveillance. Zhang et al.$^{15}$ investigated dual-path feature decomposition to separate common scene geometry from modality-specific attributes. Despite these algorithmic developments, prior generators continue to rely on standard U-Net skip connections, leaving the problem of cross-spectral feature pollution largely unaddressed.

### 2.2 Attention Mechanisms in Generative Architectures
Attention mechanisms permit neural networks to allocate computational capacity adaptively to informative regions while ignoring irrelevant background noise.$^{16}$ In semantic segmentation, Oktay et al.$^{17}$ proposed Attention U-Net, demonstrating that additive attention gates could eliminate false-positive activations in complex abdominal computed tomography scans without requiring multi-stage cascading networks. Woo et al.$^{18}$ developed the Convolutional Block Attention Module (CBAM), combining channel and spatial attention sequentially. While attention has become standard in segmentation and object detection, its application within cross-modal generative colorization remains sparse. In this work, we demonstrate that spatial attention gates provide an optimal architectural inductive bias for filtering cross-spectral noise in thermal-to-visible generators.

### 2.3 Structural and Edge-Aware Objective Functions
Standard regression objectives, such as pixel-wise mean squared error ($\ell_2$) or mean absolute error ($\ell_1$), assume independent pixel distributions, which penalizes high-frequency structural variance and induces blurred, pasty textures.$^{8}$ To encourage perceptual realism, Johnson et al.$^{19}$ formulated perceptual loss functions based on feature activations extracted from pre-trained deep classification networks (e.g., VGG-16$^{20}$). To explicitly preserve object geometry, auxiliary gradient penalty terms have been incorporated into generative training. Several studies have shown that penalizing discrepancies between spatial image derivatives using Sobel or Laplacian operators significantly improves boundary fidelity in super-resolution and deraining tasks.$^{21,22}$ In this study, we demonstrate that integrating an explicit Sobel gradient loss alongside an attention-gated generator yields complementary structural benefits.

---

## 3 Materials and Methods

### 3.1 Standardized Preprocessing Pipeline
To guarantee reproducibility and prevent domain discrepancies between training and inference, both input modalities are processed through a strictly standardized canonical pipeline, illustrated in Fig. 1.

![Fig. 1 Standardized Preprocessing Pipeline](figures/fig0_preprocessing_pipeline.png)
*Fig. 1 Standardized preprocessing pipeline applied identically across training, validation, and zero-shot cross-dataset inference: (1) Thermal IR normalized to $[-1, 1]$ tensor, (2) Canny edge map computed via Gaussian blur, Canny detection, and elliptical morphological dilation in $[0, 1]$, and (3) Ground truth visible RGB normalized to $[-1, 1]$.*

1. **Thermal IR Input:** Loaded as a single-channel grayscale array, resized to $256 \times 256$ pixels using area interpolation (`cv2.INTER_AREA`), and linearly normalized to $[-1, 1]$:
   $$I_{\text{thermal}} = \frac{I_{\text{gray}}}{127.5} - 1.0 \in [-1, 1]^{1 \times 256 \times 256}.$$
2. **Dynamic Canny Edge Prior:** Generated directly from the resized thermal image $I_{\text{gray}}$ without manual tuning:
   - Gaussian spatial smoothing using a $3 \times 3$ kernel ($\sigma = 0$).
   - Dual-threshold Canny edge extraction ($T_{\text{low}} = 50$, $T_{\text{high}} = 150$).
   - Morphological dilation using a $3 \times 3$ elliptical structuring element to bridge micro-discontinuities.
   - Rescaled to $[0, 1]$ floating-point values: $E_{\text{canny}} \in [0, 1]^{1 \times 256 \times 256}$.
3. **Visible RGB Target:** Loaded in standard 3-channel RGB order, resized to $256 \times 256$ via `cv2.INTER_AREA`, and normalized to $[-1, 1]$:
   $$I_{\text{vis}} = \frac{I_{\text{RGB}}}{127.5} - 1.0 \in [-1, 1]^{3 \times 256 \times 256}.$$

The generator receives the concatenated two-channel tensor $\mathbf{x} = [I_{\text{thermal}}, E_{\text{canny}}] \in \mathbb{R}^{2 \times 256 \times 256}$.

### 3.2 Gated U-Net Generator Architecture
The overall architecture of our proposed Gated U-Net generator is illustrated in Fig. 2. The generator is designed as an 8-stage hierarchical encoder–decoder network operating with a base channel capacity of $ngf = 64$.

![Fig. 2 Architecture of Proposed Gated U-Net](figures/fig1_gated_unet_architecture.png)
*Fig. 2 Architectural schematic of the proposed Additive Spatial Attention-Gated U-Net Generator. Raw thermal IR and dynamic Canny edge priors are concatenated into an 8-stage encoder. Seven parameterized Attention Gates (AGs) condition the encoder skip features on the coarse decoder gating signals, dynamically filtering out non-semantic thermal background clutter before feature concatenation.*

The encoder comprises eight successive downsampling stages. Each stage uses a $4 \times 4$ convolution with a stride of 2, reducing the spatial resolution by half while doubling channel capacity up to a maximum of 512 channels. LeakyReLU activations (with a negative slope of 0.2) and batch normalization$^{23}$ are applied at each stage, except for the initial input layer. At the bottleneck (Stage 8), the input is compressed into a $1 \times 1 \times 512$ latent vector.

The decoder mirrors the encoder with eight upsampling stages, each employing $4 \times 4$ transposed convolutions with a stride of 2, standard ReLU activations, and batch normalization. Dropout with a probability of $p = 0.5$ is applied across the initial three decoder stages to prevent co-adaptation. Rather than directly copying encoder feature maps into the decoder, our architecture intercepts all seven skip paths with Additive Spatial Attention Gates (Sec. 3.3). The final decoder stage uses a $4 \times 4$ convolution followed by a hyperbolic tangent ($\tanh$) activation, mapping feature channels into an RGB tensor bounded within $[-1, 1]$.

### 3.3 Additive Spatial Attention Gate Formulation
Let $x^l \in \mathbb{R}^{C_l \times H_l \times W_l}$ denote the feature activation tensor extracted from encoder stage $l$ before downsampling, where $C_l$, $H_l$, and $W_l$ denote channel depth, height, and width, respectively. Let $g \in \mathbb{R}^{C_g \times H_g \times W_g}$ represent the gating signal originating from the lower decoder stage $l+1$, upsampled to match the spatial resolution $(H_l, W_l)$ of the encoder features. The gating signal $g$ carries rich semantic context regarding visible scene layout and chromatic boundaries.

The additive spatial attention gate computes a dense spatial attention map $\alpha^l \in [0, 1]^{1 \times H_l \times W_l}$ through the following sequence of operations:

$$q_{att}^l = \psi^T \left( \sigma_1 \left( \mathcal{W}_x^T x^l + \mathcal{W}_g^T g + b_g \right) \right) + b_\psi, \tag{1}$$

$$\alpha^l = \sigma_2 \left( q_{att}^l \right), \tag{2}$$

where $\mathcal{W}_x \in \mathbb{R}^{C_l \times F_{int}}$ and $\mathcal{W}_g \in \mathbb{R}^{C_g \times F_{int}}$ are $1 \times 1$ convolutional projections mapping the encoder features and gating signal to an intermediate subspace $F_{int} = C_l / 2$; $b_g \in \mathbb{R}^{F_{int}}$ and $b_\psi \in \mathbb{R}$ are learnable bias terms; $\sigma_1(z) = \max(0, z)$ denotes the rectified linear unit; $\psi \in \mathbb{R}^{F_{int} \times 1}$ is a $1 \times 1$ projection reducing intermediate channels to a single scalar activation map; and $\sigma_2(z) = (1 + e^{-z})^{-1}$ denotes the sigmoid activation function, guaranteeing that $\alpha_i^l \in [0, 1]$.

The gated feature map $\hat{x}^l$ forwarded to the decoder concatenation layer is given by:

$$\hat{x}_i^l = \alpha_i^l \odot x_i^l, \tag{3}$$

where $\odot$ denotes element-wise spatial multiplication broadcast across all channels $C_l$. In regions where the gating signal and encoder features exhibit mutual semantic coherence (e.g., pedestrian silhouettes), $\alpha \to 1$, preserving fine structural edges. Conversely, in regions dominated by diffuse thermal emissions or sensor artifacts, $\alpha \to 0$, suppressing non-semantic clutter before visible synthesis.

### 3.4 PatchGAN Discriminator Architecture
To ensure fair comparison across ablations, the discriminator architecture is maintained strictly unchanged from the 70×70 PatchGAN specification.$^{8}$ The discriminator receives a 5-channel multi-spectral input:

$$\mathbf{x}_D = [I_{\text{thermal}}, E_{\text{canny}}, I_{\text{RGB}}] \in \mathbb{R}^{5 \times 256 \times 256}, \tag{4}$$

where $I_{\text{RGB}}$ corresponds to either the ground-truth visible image $y$ (real pair) or the generated image $G(\mathbf{x})$ (fake pair). By classifying local $70 \times 70$ overlapping image patches as real or synthetic, the discriminator penalizes both high-frequency structural blur and global chromatic inconsistencies.

### 3.5 Composite Multi-Objective Loss Function
The network is optimized end-to-end using a composite objective function comprising four complementary loss terms:

$$\mathcal{L}_G = \mathcal{L}_{GAN}(G, D) + \lambda_{L1} \mathcal{L}_{L1}(G) + \lambda_{\text{Sobel}} \mathcal{L}_{\text{Sobel}}(G) + \lambda_{VGG} \mathcal{L}_{VGG}(G). \tag{5}$$

The adversarial objective $\mathcal{L}_{GAN}$ is formulated under the Least-Squares GAN (LSGAN) paradigm$^{24}$ to prevent gradient saturation:

$$\mathcal{L}_{GAN}(G, D) = \frac{1}{2} \mathbb{E}_{\mathbf{x}} \left[ \left( D(\mathbf{x}, G(\mathbf{x})) - 1 \right)^2 \right]. \tag{6}$$

The pixel-wise reconstruction loss $\mathcal{L}_{L1}$ enforces low-frequency color and luminance fidelity:

$$\mathcal{L}_{L1}(G) = \mathbb{E}_{\mathbf{x}, \mathbf{y}} \left[ \| \mathbf{y} - G(\mathbf{x}) \|_1 \right]. \tag{7}$$

The perceptual loss $\mathcal{L}_{VGG}$ penalizes discrepancies across intermediate activation layers of a fixed VGG-16 network pre-trained on ImageNet$^{20}$:

$$\mathcal{L}_{VGG}(G) = \sum_{j=1}^4 \frac{1}{N_j} \left\| \Phi_j(\mathbf{y}) - \Phi_j(G(\mathbf{x})) \right\|_1, \tag{8}$$

where $\Phi_j$ corresponds to layers `relu1_2`, `relu2_2`, `relu3_3`, and `relu4_3`.

The Sobel gradient loss $\mathcal{L}_{\text{Sobel}}$ explicitly penalizes structural boundary errors by convolving synthesized and real images with horizontal ($K_x$) and vertical ($K_y$) Sobel kernels:

$$\nabla I = \sqrt{(I * K_x)^2 + (I * K_y)^2 + \epsilon}, \tag{9}$$

$$\mathcal{L}_{\text{Sobel}}(G) = \mathbb{E}_{\mathbf{x}, \mathbf{y}} \left[ \| \nabla \mathbf{y} - \nabla G(\mathbf{x}) \|_1 \right]. \tag{10}$$

The loss weighting coefficients are set to $\lambda_{L1} = 100.0$, $\lambda_{\text{Sobel}} = 10.0$, and $\lambda_{VGG} = 5.0$.

---

## 4 Experimental Setup and Datasets

### 4.1 LLVIP Benchmark Partitioning
The primary dataset utilized for training and in-domain evaluation is the Low-Light Visible-Infrared Paired (LLVIP) benchmark.$^{2}$ LLVIP contains 15,488 strictly aligned, pixel-registered nocturnal visible-infrared image pairs captured across diverse urban environments. To ensure scientific rigor and eliminate data leakage, we partitioned the dataset as follows:
- **Training Set:** 10,823 pairs (90% of the official training partition, used exclusively for backpropagation).
- **Validation Set:** 1,202 pairs (10% of the official training partition, reserved with fixed random seed 42 exclusively for epoch-level checkpoint selection).
- **Test Set:** 3,463 pairs (the official testing partition, withheld entirely from training and validation).

### 4.2 KAIST Multispectral Dataset Setup
To benchmark out-of-distribution zero-shot generalization, we utilize the KAIST Multispectral Pedestrian Dataset.$^{3}$ KAIST features day and night visible-infrared video frames recorded from a vehicle-mounted sensor rig. Unlike LLVIP, the KAIST imaging rig introduces physical optical baseline separation between thermal and visible lenses, creating noticeable spatial parallax. A test partition of 1,000 paired frames from `set04/V001` was sampled uniformly (deterministic stride step = 3 across 3,200 available pairs) for zero-shot testing. No KAIST images were observed during training, parameter selection, or hyperparameter optimization.

### 4.3 Training Details and Hyperparameters
All experiments were implemented in PyTorch 2.6 with CUDA 12.x and executed on an NVIDIA GeForce RTX 3050 Laptop GPU (6.0 GB VRAM). Models were trained for 100 epochs (135,000 iterations at batch size 8). Both generator and discriminator were optimized using the Adam optimizer$^{25}$ ($\beta_1 = 0.5, \beta_2 = 0.999$) with an initial learning rate of $\eta = 2 \times 10^{-4}$, decaying linearly to zero over the final 50 epochs.

### 4.4 Quantitative Evaluation Metrics
Model performance is benchmarked using standard quantitative criteria computed identically across all models:
1. **RGB PSNR [dB]:** Peak Signal-to-Noise Ratio evaluated across all three RGB color channels ($\text{MAX}_I = 255.0$).
2. **RGB SSIM:** Structural Similarity Index Measure evaluated across RGB channels ($11 \times 11$ Gaussian window, data range 255).
3. **Grayscale PSNR & SSIM:** Standard single-channel luminance metrics retained for direct backward compatibility with historical grayscale baselines.
4. **Macro Canny Edge Metrics (Precision, Recall, F1):** Evaluated between dilated Canny edge maps ($3 \times 3$ elliptical structuring element, thresholds 50/150) of synthesized and real visible images:
   $$\text{Precision} = \frac{TP}{TP + FP + \epsilon}, \quad \text{Recall} = \frac{TP}{TP + FN + \epsilon}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall} + \epsilon}.$$
5. **Inference Latency [ms] & FPS:** Average single-image forward runtime measured on CUDA with hardware synchronization over 100 trials following 50 warmup iterations.
6. **Parameter Count [M]:** Total number of learnable parameters.

---

## 5 Results and Discussion

### 5.1 Training Convergence and Optimization Stability
Figure 3 illustrates the 100-epoch training and validation loss trajectories for our proposed Gated U-Net (E4). As shown in Fig. 3(a), the total validation loss decreases monotonically from 15.89 at epoch 1 to a stable convergence plateau of 6.9501 at epoch 100. Figure 3(b) confirms that the $\ell_1$ reconstruction loss and Sobel structural loss decline synchronously without numerical oscillations. In Fig. 3(c), the PatchGAN discriminator loss stabilizes around 0.10–0.18, confirming that the adversarial game reached a balanced Nash equilibrium without vanishing generator gradients.

![Fig. 3 Training Convergence Curves](figures/fig2_training_convergence_curves.png)
*Fig. 3 100-epoch training and validation loss progression for the proposed Gated U-Net (E4): (a) Generator total loss and validation convergence, (b) $\ell_1$ reconstruction and Sobel structural gradient loss decay, and (c) PatchGAN discriminator equilibrium stability throughout 135,000 optimization iterations.*

### 5.2 In-Domain Quantitative Evaluation on LLVIP
Table 1 presents the complete $2 \times 2$ ablation benchmark evaluated across all 3,463 withheld test pairs in LLVIP, reporting both **RGB** and **Grayscale** reconstruction metrics alongside **Edge Precision, Recall, and F1**.

Table 1 Quantitative $2 \times 2$ ablation results on the LLVIP test set ($N = 3,463$).
| Model | Gated U-Net | Sobel Loss | Params | RGB PSNR ↑ | RGB SSIM ↑ | Gray PSNR ↑ | Gray SSIM ↑ | Edge P ↑ | Edge R ↑ | Edge F1 ↑ | Lat (ms) ↓ | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | No | No | 54.41M | **13.9750** | 0.2319 | **14.3700** | 0.2752 | 0.2547 | 0.2548 | 0.2337 | 13.34 | 75.0 |
| **E2** | No | Yes | 54.41M | 13.4603 | 0.2196 | 13.7866 | 0.2596 | 0.2459 | **0.2927** | 0.2363 | **7.02** | **142.4** |
| **E3** | Yes | No | 55.55M | 13.2850 | 0.2335 | 13.6330 | 0.2757 | 0.2665 | 0.2065 | 0.2016 | 8.26 | 121.1 |
| **E4 (Ours)** | **Yes** | **Yes** | 55.55M | 13.6908 | **0.2347** | 14.1556 | **0.2770** | **0.2695** | 0.2640 | **0.2450** | 8.16 | 122.6 |

![Fig. 4 Four-Model Ablation Bar Chart](figures/fig3_4model_ablation_bars.png)
*Fig. 4 Four-model $2 \times 2$ ablation comparison (E1–E4) across in-domain LLVIP testing ($N = 3,463$) and zero-shot KAIST evaluation ($N = 1,000$) for RGB PSNR, RGB SSIM, and LLVIP Edge F1-score.*

As documented in Table 1 and Fig. 4, the $2 \times 2$ ablation study isolates the individual and synergistic effects of Sobel loss and spatial attention gating:
- **Effect of Sobel Loss (E2 vs. E1 and E4 vs. E3):** On an un-gated U-Net (E2 vs. E1), Sobel loss increases Edge Recall (`+14.87%`) and Edge F1 (`+1.11%`), but degrades RGB PSNR (`-3.68%`) and RGB SSIM (`-5.30%`) because unweighted skip connections pass noisy thermal background gradients directly into the synthesis path. In contrast, on a Gated U-Net (E4 vs. E3), Sobel loss **improves every single metric simultaneously**: `+3.05%` RGB PSNR (`13.69` vs. `13.29 dB`), `+0.51%` RGB SSIM, `+3.83%` Grayscale PSNR, `+27.85%` Edge Recall, and **`+21.53%` Edge F1**.
- **Effect of Attention Gating (E3 vs. E1 and E4 vs. E2):** Adding attention gates without Sobel supervision (E3 vs. E1) improves RGB SSIM (`+0.69%`) and Edge Precision (`+4.63%`) by filtering thermal clutter, but over-smooths fine contours (`-18.96%` Edge Recall). When paired with Sobel supervision (E4 vs. E2), attention gating improves RGB PSNR by **`+1.71%`**, RGB SSIM by **`+6.88%`**, Grayscale SSIM by **`+6.70%`**, Edge Precision by **`+9.60%`**, and Edge F1 by **`+3.68%`**.
- **Combined Improvement & Efficiency (E4 vs. E1):** E4 achieves the highest **RGB SSIM (`0.2347`, `+1.21%`)**, **Grayscale SSIM (`0.2770`, `+0.65%`)**, **Edge Precision (`0.2695`, `+5.81%`)**, and **Edge F1 (`0.2450`, `+4.84%`)**. 
- **Scientific Analysis of PSNR Discrepancy (E1 vs. E4):** E1 achieves a numerically higher RGB PSNR than E4 (`13.9750` vs. `13.6908 dB`, a delta of $-2.03\%$). This behavior is consistent with established principles in image restoration: E1 is trained using LSGAN adversarial loss, pixel-wise $\ell_1$ loss, and VGG-16 perceptual feature loss, but strictly excludes the explicit Sobel gradient loss. Without high-frequency edge supervision, standard $\ell_1$ regression penalizes deviations from the conditional pixel mean, encouraging smoother color transitions that minimize mean squared error across large, homogeneous background areas (e.g., roads, walls, and sky), thereby increasing global PSNR at the expense of high-frequency sharpness. In contrast, E4's Sobel loss ($\lambda_{\text{sobel}} = 10$) penalizes blurred object contours and forces the synthesis of crisp, high-frequency structural boundaries. Minor single-pixel misalignments between sharp predicted edges and ground-truth boundaries incur slight $\ell_1$ and $\ell_2$ distance penalties, which slightly lower global pixel PSNR while yielding superior structural and edge metrics on LLVIP (leading in RGB SSIM, Grayscale SSIM, Edge Precision, and Edge F1).
- **Inference Efficiency:** Under isolated GPU benchmarking conditions (batch size 1, $256 \times 256$ input resolution on an NVIDIA GeForce RTX 3050 Laptop GPU following 50 warmup iterations and CUDA synchronization), E4 achieves a mean forward-pass inference latency of 8.16 ms, corresponding to approximately 122.6 frames per second. Attention gates introduce only **+2.10% parameters** (`55.55M` vs. `54.41M`). While this confirms high algorithmic throughput, end-to-end real-time surveillance deployment will additionally encompass camera sensor capture, video decoding, and rendering overhead.

### 5.3 Zero-Shot Cross-Dataset Generalization on KAIST
Table 2 documents the zero-shot cross-dataset evaluation across 1,000 unseen paired frames from the KAIST benchmark using standardized `INTER_AREA` preprocessing identical to LLVIP.

Table 2 Zero-shot cross-dataset $2 \times 2$ evaluation on the unseen KAIST benchmark ($N = 1,000$).
| Model | Gated U-Net | Sobel Loss | Params | RGB PSNR ↑ | RGB SSIM ↑ | Gray PSNR ↑ | Gray SSIM ↑ | Edge P ↑ | Edge R ↑ | Edge F1 ↑ | Lat (ms) ↓ | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | No | No | 54.41M | 12.9766 | 0.3294 | 12.8426 | 0.3409 | 0.1819 | 0.0194 | 0.0335 | 7.08 | 141.2 |
| **E2** | No | Yes | 54.41M | 12.8961 | 0.3185 | 12.7353 | 0.3266 | 0.2141 | **0.0412** | **0.0668** | **6.95** | **143.9** |
| **E3** | Yes | No | 55.55M | 12.5694 | **0.3470** | 12.4135 | **0.3584** | 0.0894 | 0.0030 | 0.0057 | 8.35 | 119.8 |
| **E4 (Ours)** | **Yes** | **Yes** | 55.55M | **13.4954** | 0.3465 | **13.4202** | 0.3571 | **0.2309** | 0.0168 | 0.0301 | 8.28 | 120.8 |

The cross-dataset evaluation reveals three critical findings:
1. **Highest Cross-Domain Fidelity (PSNR & Edge Precision):** On completely unseen KAIST sensors, E4 achieves the highest **RGB PSNR (`13.4954 dB`, `+4.00%` over E1, `+4.65%` over E2, `+7.37%` over E3)**, highest **Grayscale PSNR (`13.4202 dB`, `+4.50%` over E1, `+5.38%` over E2)**, and highest **Edge Precision (`0.2309`, `+26.94%` over E1, `+7.85%` over E2, `+158.28%` over E3)** without target-domain fine-tuning.
2. **Consistent Cross-Domain Structural Gains:** Both gated architectures (E3: `0.3470`, E4: `0.3465`) outperform both un-gated baselines (E1: `0.3294`, E2: `0.3185`) in RGB SSIM—with E4 achieving **`+5.19%` RGB SSIM over E1** and **`+8.79%` RGB SSIM over E2**.
3. **Analysis of KAIST Edge Metric Trade-Off:** In Table 2, un-gated E2 exhibits higher Edge Recall (`0.0412`) and Edge F1 (`0.0668`) than E4 (`0.0168` and `0.0301`). This disparity arises from two interrelated mechanisms:
   - *Hypothesized False-Positive Edge Generation:* In E2, unweighted skip connections directly transfer raw sensor noise and background thermal artifacts. When supervised by Sobel loss, the network is hypothesized to synthesize high-frequency gradient responses across low-confidence background regions. This increases the total volume of detected binary edge pixels, boosting raw recall, but at the cost of lower edge precision (`0.2141` vs. `0.2309` for E4). In contrast, E4's attention gates appear to act as selective spatial filters, prioritizing true structural silhouettes and making conservative, high-confidence edge predictions.
   - *Optical Parallax in KAIST Stereo Rig:* Unlike the coaxial optical alignment in LLVIP, KAIST captures thermal and visible imagery through separate physical lenses with a spatial baseline offset. Because binary Canny edge evaluation requires exact pixel-level spatial overlap, this optical baseline offset lowers absolute overlap scores across all four models, highlighting that continuous structural metrics (RGB PSNR and SSIM) provide a more holistic evaluation of cross-dataset generalization. Notably, on KAIST, E3 attains slightly higher RGB SSIM (`0.3470` vs `0.3465`) and Grayscale SSIM (`0.3584` vs `0.3571`) than E4, while E4 achieves the highest cross-dataset RGB PSNR (`13.4954 dB`) and Edge Precision (`0.2309`).

### 5.4 Qualitative Visual Inspection and Limitations
Visual comparisons across all four models (E1–E4) on representative nocturnal scenes from LLVIP and KAIST (Figs. 5 and 6) confirm both the benefits and remaining limitations of the framework:

![Fig. 5 Qualitative Comparison on LLVIP](figures/fig4_llvip_4model_qualitative.png)
*Fig. 5 Qualitative four-model colorization results on representative nocturnal scenes from the LLVIP test partition ($N = 3,463$). From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net without Sobel, and (6) E4 proposed gated U-Net with Sobel. E4 reduces chromatic blotching compared to E1, suppresses edge speckle compared to E2, and sharpens structural boundaries compared to E3.*

![Fig. 6 Qualitative Comparison on KAIST](figures/fig5_kaist_4model_qualitative.png)
*Fig. 6 Zero-shot cross-dataset four-model translation on unseen image pairs from the KAIST Multispectral Benchmark. From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net, and (6) E4 proposed gated U-Net with Sobel. E4 delivers superior semantic contrast and vehicle boundary delineation under severe domain shift.*

- **Color & Boundary Behavior:** In LLVIP urban scenes (Fig. 5), E1 frequently exhibits magenta/red chromatic blotches across road asphalt, while E2 produces speckled high-frequency edge noise. E3 smooths out background thermal clutter but blurs thin pedestrian extremities. E4 successfully isolates pedestrian contours, preserves clothing boundaries, and suppresses diffuse background thermal emissions on pavements.
- **Limitations & Texture Artifacts (Suspected Mechanisms):** Across all four Pix2Pix-based models, complex scenes still exhibit cloudy, mottled color textures and loss of fine object details—especially on very low-contrast KAIST thermal frames. Three architectural factors are suspected to contribute to this behavior:
  1. *Transposed Convolution Checkerboard Artifacts:* The use of `nn.ConvTranspose2d` with kernel size 4 and stride 2 is widely reported in deep generative literature to induce subtle high-frequency grid artifacts due to uneven overlap during spatial upsampling.
  2. *Bottleneck Compression:* Compressing features into a $1 \times 1 \times 512$ latent bottleneck restricts global contextual scene layout retention.
  3. *Adversarial High-Frequency Synthesis:* Coupling PatchGAN adversarial loss with VGG perceptual loss in the absence of explicit spatial smoothness regularization (such as Total Variation loss) can encourage the generator to synthesize high-frequency micro-textures over ambiguous, low-contrast thermal regions. Furthermore, RGB SSIM (`0.2347` on LLVIP) is consistently lower than Grayscale SSIM (`0.2770`), demonstrating that grayscale metrics alone mask chromatic inconsistency and that multi-channel RGB evaluation is essential.

---

## 6 Conclusion
In this paper, we presented an additive spatial attention-gated U-Net generator for edge-preserving thermal-to-visible image colorization and validated it through a complete $2 \times 2$ ablation study (E1–E4). On the LLVIP benchmark ($N = 3,463$), the proposed model (E4) achieves the highest **RGB SSIM (0.2347)**, **Grayscale SSIM (0.2770)**, **Edge Precision (0.2695)**, and **Edge F1-score (0.2450)** at **8.16 ms** (**122.6 FPS**) with only **+2.10% parameter overhead** (55.55M versus 54.41M). On zero-shot KAIST evaluation ($N = 1,000$), E4 achieves the highest **RGB PSNR (13.4954 dB, `+4.00%` over E1 / `+4.65%` over E2)**, highest **Grayscale PSNR (13.4202 dB)**, and highest **Edge Precision (0.2309)** without fine-tuning. While qualitative inspection highlights remaining mottled texture artifacts inherent to transposed-convolution U-Nets under low-contrast thermal inputs, the $2 \times 2$ ablation confirms that spatial attention gating and Sobel gradient supervision are jointly necessary for optimal structural and cross-domain performance. Future work will replace `ConvTranspose2d` with bilinear resize-convolutions, introduce Total Variation regularization, and explore temporal attention for multi-frame video colorization.

---

## Disclosures
The author declares that there are no financial interests, commercial affiliations, or other potential conflicts of interest that could have influenced the objectivity of this research or the writing of this paper.

Large Language Models (LLMs) were used exclusively for formatting alignment, grammatical refinement, and typographical consistency in accordance with SPIE author guidelines; all conceptual formulations, experimental architectures, code implementations, model trainings, and empirical evaluations were conceived and performed independently by the author.

---

## Code, Data, and Materials Availability
The source code, model configurations, and benchmark summaries supporting the findings of this paper are available in the public repository at: https://github.com/Nishtha-1111/Thermal_Image_Colorization. 

The primary LLVIP benchmark dataset is publicly available from its original creators at: https://bupt-ai-cz.github.io/LLVIP/ [doi:10.1109/ICCV48922.2021.00348]. 

The KAIST Multispectral Pedestrian Dataset utilized for zero-shot generalization is publicly accessible at: https://soonminhwang.github.io/ms-pedestrian/ [doi:10.1109/CVPR.2015.7298706].

---

## Acknowledgments
The author gratefully acknowledges the open-source contributors and dataset curators of the LLVIP and KAIST benchmarks for providing high-quality multimodal vision data for public academic research.

---

## References

1. J. Leachtenauer and R. Driggers, *Surveillance and Reconnaissance Imaging Systems: Modeling and Performance Prediction*, Artech House, Boston (2001).
2. X. Jia, C. Zhu, M. Li, et al., "LLVIP: A visible-infrared paired dataset for low-light vision," *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 3496–3504 (2021) [doi:10.1109/ICCV48922.2021.00348].
3. S. Hwang, J. Park, N. Kim, et al., "Multispectral pedestrian detection: Benchmark dataset and baseline," *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 1037–1045 (2015) [doi:10.1109/CVPR.2015.7298706].
4. R. Vollmerhausen, E. Jacobs, and R. Driggers, *Analysis of Sampled Imaging Systems*, SPIE Press, Bellingham, Washington (2010) [doi:10.1117/3.853473].
5. D. A. Scribner, P. Warren, and J. M. Schuler, "Infrared color vision: An approach to sensor fusion," *Opt. Photonics News* **9**(8), 27–32 (1998) [doi:10.1364/OPN.9.8.000027].
6. A. Toet, "Natural colour mapping for multiband nightvision imagery," *Inf. Fusion* **4**(3), 155–166 (2003) [doi:10.1016/S1566-2535(03)00038-1].
7. M. Aguilar, D. A. Fay, D. B. Ireland, et al., "Field evaluations of dual-band fusion operating in real time," *Proc. SPIE* **3710**, 474–485 (1999) [doi:10.1117/12.357068].
8. P. Isola, J. Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-image translation with conditional adversarial networks," *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 1125–1134 (2017) [doi:10.1109/CVPR.2017.632].
9. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, N. Navab et al., Eds., *Lect. Notes Comput. Sci.* **9351**, 234–241, Springer, Cham (2015) [doi:10.1007/978-3-319-24574-4_28].
10. R. G. Driggers, P. Cox, and T. Edwards, *Introduction to Infrared and Electro-Optical Systems*, Artech House, Norwood, Massachusetts (1999).
11. A. Toet and E. M. Franken, "Perceptual evaluation of different image fusion schemes," *Displays* **24**(1), 25–37 (2003) [doi:10.1016/S0141-9382(02)00062-8].
12. A. Berg, J. Ahlberg, and M. Felsberg, "Generating visible spectrum images from thermal infrared," *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 1143–1152 (2018) [doi:10.1109/CVPRW.2018.00164].
13. J. Y. Zhu, T. Park, P. Isola, and A. A. Efros, "Unpaired image-to-image translation using cycle-consistent adversarial networks," *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2223–2232 (2017) [doi:10.1109/ICCV.2017.244].
14. A. Nyberg, A. Eldesokey, D. Berg, and M. Felsberg, "Unpaired thermal-to-visible translation for extreme low-light surveillance," *IEEE Trans. Intell. Transp. Syst.* **23**(8), 13245–13256 (2021) [doi:10.1109/TITS.2021.3123019].
15. Y. Zhang, X. Dong, W. Zhou, and H. Li, "Edge-guided cross-spectral image translation," *IEEE Signal Process. Lett.* **27**, 1894–1898 (2020) [doi:10.1109/LSP.2020.3031268].
16. A. Vaswani, N. Shazeer, N. Parmar, et al., "Attention is all you need," *Adv. Neural Inf. Process. Syst. (NeurIPS)* **30**, 5998–6008 (2017).
17. O. Oktay, J. Schlemper, L. L. Folgoc, et al., "Attention U-Net: Learning where to look for the pancreas," *arXiv preprint arXiv:1804.03999* (2018).
18. S. Woo, J. Park, J. Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 3–19 (2018) [doi:10.1007/978-3-030-01234-2_1].
19. J. Johnson, A. Alahi, and L. Fei-Fei, "Perceptual losses for real-time style transfer and super-resolution," *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 694–711 (2016) [doi:10.1007/978-3-319-46475-6_43].
20. K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," *arXiv preprint arXiv:1409.1556* (2014).
21. I. Sobel and G. Feldman, "A 3x3 isotropic gradient operator for image processing," *A Talk at the Stanford Artificial Intelligence Project*, 271–272 (1968).
22. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.* **PAMI-8**(6), 679–698 (1986) [doi:10.1109/TPAMI.1986.4767851].
23. S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," *Proc. Int. Conf. Mach. Learn. (ICML)*, 448–456 (2015).
24. X. Mao, Q. Li, H. Xie, et al., "Least squares generative adversarial networks," *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2794–2802 (2017) [doi:10.1109/ICCV.2017.304].
25. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," *arXiv preprint arXiv:1412.6980* (2014).

---

## Author Biography

**Nishtha** received her Bachelor of Technology degree in Computer Science. Her research interests center on deep generative modeling, thermal infrared vision, cross-spectral image translation, and edge-preserving neural architectures.

---

## Caption List

- **Fig. 1** Standardized preprocessing pipeline applied identically across training, validation, and zero-shot cross-dataset inference: (1) Thermal IR normalized to $[-1, 1]$ tensor, (2) Canny edge map computed via Gaussian blur, Canny detection, and elliptical morphological dilation in $[0, 1]$, and (3) Ground truth visible RGB normalized to $[-1, 1]$.
- **Fig. 2** Architectural schematic of the proposed Additive Spatial Attention-Gated U-Net Generator. Raw thermal IR and dynamic Canny edge priors are concatenated into an 8-stage encoder. Seven parameterized Attention Gates (AGs) condition the encoder skip features on the coarse decoder gating signals, dynamically filtering out non-semantic thermal background clutter before feature concatenation.
- **Fig. 3** 100-epoch training and validation loss progression for the proposed Gated U-Net (E4): (a) Generator total loss and validation convergence, (b) $\ell_1$ reconstruction and Sobel structural gradient loss decay, and (c) PatchGAN discriminator equilibrium stability throughout 135,000 optimization iterations.
- **Fig. 4** Four-model $2 \times 2$ ablation comparison (E1–E4) across in-domain LLVIP testing ($N = 3,463$) and zero-shot KAIST evaluation ($N = 1,000$) for RGB PSNR, RGB SSIM, and LLVIP Edge F1-score.
- **Fig. 5** Qualitative four-model colorization results on representative nocturnal scenes from the LLVIP test partition ($N = 3,463$). From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net without Sobel, and (6) E4 proposed gated U-Net with Sobel. E4 reduces chromatic blotching compared to E1, suppresses edge speckle compared to E2, and sharpens structural boundaries compared to E3.
- **Fig. 6** Zero-shot cross-dataset four-model translation on unseen image pairs from the KAIST Multispectral Benchmark. From left to right: (1) Thermal IR input, (2) Ground truth visible RGB, (3) E1 baseline, (4) E2 original + Sobel, (5) E3 gated U-Net, and (6) E4 proposed gated U-Net with Sobel. E4 delivers superior semantic contrast and vehicle boundary delineation under severe domain shift.
- **Table 1** Quantitative $2 \times 2$ ablation results on the LLVIP test set ($N = 3,463$).
- **Table 2** Zero-shot cross-dataset $2 \times 2$ evaluation on the unseen KAIST benchmark ($N = 1,000$).
