# StrikeMamba-XL & StrikingFrameExtractor: Architecture & Pen-and-Paper Math

`StrikingFrameExtractor` (`extract --image-detect`, `--prompt`, `--negative-prompt`, `--mosaic`) turns hours of raw video into a curated set of crisp, non-redundant highlight frames and high-DPI contact sheets — **100% in-process** with zero Python, PyTorch, or ONNX Runtime dependencies. Every matrix multiply, FlashAttention head, and selective state-space scan runs directly on NVIDIA Tensor Cores via 18 embedded CUDA PTX kernels (`d_model = 512`, `12`-layer AnyRes ViT, `6`-layer `16,384`-vocab WordPiece text tower, `8`-head cross-attention, and `4`-layer Bidirectional Mamba SSM).

---

## 1. System Architecture & Coarse-to-Fine Flow (`NVDEC` + Lazy DLL + PTX)

Packing ~153 MB of FP16 neural weights directly into `extract.exe` would bloat every CLI invocation, so the `FFMS v2` weight bundle lives in a standalone companion library (`<install>/strikemamba_model.dll` `.rdata`) mapped lazily via `LoadLibraryExW` **only** when `--image-detect` or `--prompt` runs — keeping `extract.exe` at **~38 MB** with zero load-time cost for standard frame or subtitle commands. To scan multi-hour videos in seconds, `NvdecScanner` runs a **two-stage coarse-to-fine sweep** directly in GPU VRAM before diversity selection:

$$\Delta t_{\text{coarse}} = \max\!\left(0.25\text{ s},\; \frac{T_{\text{video}}}{2500}\right), \qquad |t_{\text{key}} - t_i| \le 0.48\,\Delta t_{\text{coarse}} \quad (\text{when } \Delta t_{\text{coarse}} \ge 1.0\text{ s})$$

- **Stage 1 — Keyframe-Snapped Coarse Sweep (`<= 2,500` samples):** Snaps coarse timestamps to nearby hardware I-frames so `NVDEC` skips decoding entire inter-frame GOPs.
- **Stage 2 — Native-FPS Apex Micro-Bursts (`<= 24` peaks):** Selects up to `24` non-overlapping coarse peaks (`junk_prob < 0.80`, at least `0.45 s` apart) and decodes native-FPS `±0.20 s` windows (`<= 16` frames/burst) in VRAM so fast action lands on the exact sharp apex frame.

![StrikeMamba-XL Coarse-to-Fine GPU Pipeline](diagrams/01_architecture_flow.svg)

---

## 2. AnyRes + Saliency-Foveated Patching (Luma Gradient Energy)

Downsampling a 1080p frame to a tiny `256×144` thumbnail blurs small subjects like a distant moon or character eyes, whereas running full Vision Transformer self-attention across a `512×288` canvas (`32×18 = 576` patches of `16×16` px) burns $576^2 = 331{,}776$ attention pairs per head mostly on flat sky or walls. `StrikeMamba-XL` gets both global layout and crisp local detail by combining **`144` coarse global patches** (`256×144`, `16×9` grid) with only the **Top-`48` sharpest `16×16` foveated patches** from `512×288` — feeding `192` patch tokens (`+ 2` `[CLS]` tokens = `194` total), **3× fewer patches** and **9× fewer $O(N^2)$ attention pairs** (`36,864` vs. `331,776`).

On luma $L = 0.299R + 0.587G + 0.114B$ (with zero-clamped right/bottom boundary differences), spatial edge sharpness is measured by discrete **luma gradient energy** $G(L)$ (paired with chroma saturation $S = \tfrac{1}{2}(\max_c I_c - \min_c I_c)$ when ranking the `576` RGB cells, which vanishes on neutral grayscale patches):

$$G(L) = \frac{1}{HW} \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \Big(|L_{y, x+1} - L_{y, x}| + |L_{y+1, x} - L_{y, x}|\Big)$$

![AnyRes and Saliency-Foveated Patching](diagrams/02_foveated_patching.svg)

### Pen-and-Paper #1 — Pick the Top-2 Foveated `2×2` Patches

Score four `2×2` grayscale patches ($HW = 4$; right-column $\Delta_x = 0$ and bottom-row $\Delta_y = 0$) using $G(L)$ and pick the **Top-2** for foveated zoom:
- **A (flat black sky):** $\begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}$ &emsp; **B (flat bright wall):** $\begin{bmatrix} 5 & 5 \\ 5 & 5 \end{bmatrix}$ &emsp; **C (crisp moon rim):** $\begin{bmatrix} 0 & 10 \\ 0 & 10 \end{bmatrix}$ &emsp; **D (soft cloud):** $\begin{bmatrix} 4 & 6 \\ 4 & 6 \end{bmatrix}$

<details>
<summary>Work out the numbers (click to check)</summary>

- **Patch A:** Horizontal $|0-0| + |0-0| = 0$, vertical $|0-0| + |0-0| = 0 \implies G(A) = \frac{0}{4} = \mathbf{0.0}$.
- **Patch B:** Horizontal $|5-5| + |5-5| = 0$, vertical $|5-5| + |5-5| = 0 \implies G(B) = \frac{0}{4} = \mathbf{0.0}$ *(uniform brightness has zero gradient!)*.
- **Patch C:** Horizontal $|10-0| + |10-0| = 20$, vertical $|0-0| + |10-10| = 0 \implies G(C) = \frac{20}{4} = \mathbf{5.0}$.
- **Patch D:** Horizontal $|6-4| + |6-4| = 4$, vertical $|4-4| + |6-6| = 0 \implies G(D) = \frac{4}{4} = \mathbf{1.0}$.
- **Winner:** **Patch C (`5.0`)** and **Patch D (`1.0`)** get high-res foveated tokens; flat regions **A** and **B** cost zero extra tokens.

</details>

---

## 3. Dual-Path Prompt Matching (`512-D` Cosine + Cross-Attention Grounding)

A single whole-frame `512-D` embedding captures overall scene mood, but in CLIP-distilled embedding spaces off-prompt video frames cluster around raw cosine `0.00..0.12` while genuine matches sit at `0.18..0.38`, and if `--prompt "crescent moon"` targets an object covering only `4` of `192` patches in a wide landscape, global pooling dilutes its dot product further. `StrikeMamba-XL` maps **Path 1 (Global Semantic Cosine $s_{\text{cos}}$)** between $\ell_2$-normalized `[CLS_sem]` $\hat{v}$ and text `[EOS]` $\hat{t}_{\text{pos}}$ through a **calibrated steep sigmoid** (with an adaptive video-prefix midpoint $\mu_{\text{pos}}$ across Stage 1 and Stage 2 that de-biases shared video-wide domain terms) and fuses it with **Path 2 (8-Head Cross-Attention Patch Grounding $s_{\text{patch}}$)** over all `192` visual patches ($d_h = 64$):

$$s_{\text{cos}} = \sigma\!\Big(18 \cdot \big(\hat{v}\cdot\hat{t}_{\text{pos}} - \mu_{\text{pos}}\big)\Big), \qquad \alpha = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}\right), \qquad s_{\text{patch}} = \sigma\!\big(W_s(\alpha V) + b_s\big)$$

$$\mu_{\text{pos}} = \begin{cases} \operatorname{clamp}\!\big(\operatorname{median}(\hat{v}\cdot\hat{t}_{\text{pos}}) + 0.03,\; 0.14,\; 0.24\big) & (N_{\text{coarse}} \ge 16) \\ 0.14 & (\text{single frame / } N_{\text{coarse}} < 16) \end{cases}, \qquad \text{pos\_match} = 0.75\,s_{\text{cos}} + 0.25\,s_{\text{patch}}$$

### Pen-and-Paper #2 — Calibrated 2D Cosine Sigmoid & 2-Patch Softmax Lock-On

Let prompt `"moon"` be unit vector $\hat{t}_{\text{pos}} = (1, 0)$ at single-frame midpoint $\mu_{\text{pos}} = 0.14$.
1. Compute calibrated $s_{\text{cos}}$ for realistic CLIP-regime night-sky match $\hat{v}_1 = (0.28, 0.96)$ ($0.28^2 + 0.96^2 = 1$) vs. orthogonal indoor cafe $\hat{v}_2 = (0, 1)$, using $e^{2.52} \approx 12.4286$.
2. Suppose query $q = (2, 0)$ ($\sqrt{d_h} = 1$) scans two patches in Frame 1: dark trees $k_1 = (0, 1)$ and a tiny moon patch $k_2 = (1, 0)$. Using $e^0 = 1$ and $e^2 \approx 7.4$, what fraction of attention $\alpha_2$ locks onto the moon patch?

<details>
<summary>Work out the numbers (click to check)</summary>

1. **Calibrated Global Cosine Sigmoid:**
   - Frame 1: $\hat{v}_1 \cdot \hat{t}_{\text{pos}} = 0.28(1) + 0.96(0) = 0.28 \implies z_1 = 18(0.28 - 0.14) = +2.52 \implies s_{\text{cos}}^{(1)} = \frac{e^{2.52}}{1 + e^{2.52}} \approx \frac{12.4286}{13.4286} \approx \mathbf{0.926}$.
   - Frame 2: $\hat{v}_2 \cdot \hat{t}_{\text{pos}} = 0(1) + 1(0) = 0.00 \implies z_2 = 18(0.00 - 0.14) = -2.52 \implies s_{\text{cos}}^{(2)} = \frac{1}{1 + e^{2.52}} \approx \frac{1}{13.4286} \approx \mathbf{0.074}$ (**$12.4\times$ separation** vs. barely $0.64$ vs. $0.50$ under uncalibrated $(\cos+1)/2$!).
2. **Patch Softmax Grounding:**
   - Logits: $q \cdot k_1 = 2(0) + 0(1) = 0$, while $q \cdot k_2 = 2(1) + 0(0) = 2$.
   - Softmax weight on moon patch: $\alpha_2 = \frac{e^2}{e^0 + e^2} \approx \frac{7.4}{1 + 7.4} = \frac{7.4}{8.4} \approx \mathbf{0.88}$ (**88%** of attention focuses directly on the tiny moon patch!).

</details>

---

## 4. Bidirectional Mamba SSM (Finding the Exact Sharp Climax Frame)

Scoring frames in isolation often picks a motion-blurred mid-swing frame (`t - 0.10 s`) because it has dramatic colors, missing the razor-sharp apex `100 ms` later (`t`). Self-attention over thousands of video frames scales quadratically as $O(T^2)$, so `StrikeMamba-XL` instead feeds `[CLS_strike]` (enriched with 4D luma motion $[|\Delta_- L|, |\Delta_+ L|, G_t - \tfrac{1}{2}(G_{t-1}+G_{t+1}), G_t]$ and log-time step $\ln(1 + \Delta\tau_t)$) through a **4-layer Bidirectional Mamba Selective State-Space Model** in **$O(T)$ linear time**:

$$\bar{A}_t = \exp(\Delta_t A) \in (0, 1), \qquad h_t = \bar{A}_t \odot h_{t-1} + (\Delta_t B_t) \odot x_t, \qquad u_t^{(\ell)} = u_t^{(\ell-1)} + W_{\text{out}}\!\left(\tfrac{1}{2}(y_t^{\to} + y_t^{\leftarrow})\right)$$

where input-dependent step $\Delta_t = \operatorname{softplus}(W_\Delta x_t + b_\Delta) > 0$ controls how fast diagonal memory $A = -\exp(A_{\log}) < 0$ forgets blurry transitions, and `attr_head` maps the final normed state through $\sigma(\cdot)$ to **`[aesthetic, climax, junk_prob]`** $\in [0, 1]^3$.

![Bidirectional Mamba Climax Scan](diagrams/03_bimamba_climax.svg)

### Pen-and-Paper #3 — Trace a 3-Frame Micro-Burst Forward & Backward

Trace 1D state recurrence $h_t = 0.5\,h_{t-1} + x_t$ (starting from $h_0 = 0$) **forward** ($t = 1 \to 3$) and **backward** ($t = 3 \to 1$) over micro-burst $x = [2, 10, 2]$ (pan blur $\to$ sharp apex $\to$ follow-through), then compute the bidirectional average $\bar{h}_t = \tfrac{1}{2}(h_t^{\to} + h_t^{\leftarrow})$.

<details>
<summary>Work out the numbers (click to check)</summary>

- **Forward ($1 \to 3$):** $h_1^{\to} = 0.5(0) + 2 = \mathbf{2.0}$, $\;h_2^{\to} = 0.5(2.0) + 10 = \mathbf{11.0}$, $\;h_3^{\to} = 0.5(11.0) + 2 = \mathbf{7.5}$ *(causal lag inflates $t=3$)*.
- **Backward ($3 \to 1$):** $h_3^{\leftarrow} = 0.5(0) + 2 = \mathbf{2.0}$, $\;h_2^{\leftarrow} = 0.5(2.0) + 10 = \mathbf{11.0}$, $\;h_1^{\leftarrow} = 0.5(11.0) + 2 = \mathbf{7.5}$.
- **Bidirectional Average:** $\bar{h} = \big[\tfrac{2.0+7.5}{2},\; \tfrac{11.0+11.0}{2},\; \tfrac{7.5+2.0}{2}\big] = \mathbf{[4.75,\; 11.0,\; 4.75]}$ — symmetric and sharply peaked at the true apex $t = 2$!

</details>

---

## 5. Composite `[0, 100]` Score & Greedy Cholesky `MAP-DPP` Diversity

### 5A. Multiplicative `[0, 100]` Scoring (`compute_final_score`)

Additive sums let a bright pause menu sneak into the top ranks if its background looks pretty, or let an off-prompt high-contrast explosion outrank a soft/pastel frame that actually matches `--prompt`. `compute_final_score` (`src/extract/gpu/strikemamba_cuda.cpp`) uses **multiplicative clean, relevance-appeal, and negative-prompt gates** so junk frames (`junk_prob` near `1`), off-prompt frames (`pos_match` near `0`), or excluded concepts (`--negative-prompt`) collapse toward zero while visual appeal acts strictly as a tie-breaker among matches:

$$\begin{aligned}
\text{clean\_gate} &= 1 - 0.90 \cdot \text{junk\_prob}, & \text{appeal} &= 0.65 \cdot \text{aesthetic} + 0.35 \cdot \text{climax} \\
\text{pos\_match} &= 0.75 \cdot s_{\text{cos}} + 0.25 \cdot s_{\text{patch}}, & \text{rel} &= \begin{cases} \text{pos\_match} \cdot \big(0.82 + 0.18 \cdot \text{appeal}\big) & (\texttt{--prompt}\text{ active}) \\ \text{appeal} & (\text{no prompt}) \end{cases} \\
\text{neg\_gate} &= 1 - 0.85 \cdot s_{\text{neg}} \;\;(\text{or } 1.0\text{ if inactive}), & \text{score} &= \operatorname{clamp}\!\big(100 \cdot \text{clean\_gate} \cdot \text{rel} \cdot \text{neg\_gate},\; 0,\; 100\big)
\end{aligned}$$

*(When `--negative-prompt` is active, $s_{\text{neg,cos}} = \sigma\!\big(18 \cdot (\hat{v}\cdot\hat{t}_{\text{neg}} - 0.16)\big)$ and $s_{\text{neg}} = s_{\text{neg,cos}} \cdot \big(0.75 + 0.25\,s_{\text{patch,neg}}\big)$, so anti-aligned negative prompts with $s_{\text{neg,cos}} \approx 0$ incur zero false penalty even if $s_{\text{patch,neg}} > 0$.)*

#### Pen-and-Paper #4 — Clean Moon vs. Pause Menu vs. Off-Prompt Frame

With `--prompt "moon"` (no negative prompt, so $\text{neg\_gate} = 1.0$) and `aesthetic = 0.80`, `climax = 0.80` on all three frames, compute `score` for:
1. **Clean Moon:** `junk = 0.0`, $s_{\text{cos}} = 0.90$, $s_{\text{patch}} = 0.90$.
2. **Pause Menu Over Moon:** `junk = 1.0`, $s_{\text{cos}} = 0.90$, $s_{\text{patch}} = 0.90$.
3. **Clean Non-Moon Cafe:** `junk = 0.0`, $s_{\text{cos}} = 0.08$, $s_{\text{patch}} = 0.00$.

<details>
<summary>Work out the numbers (click to check)</summary>

First, $\text{appeal} = 0.65(0.80) + 0.35(0.80) = \mathbf{0.80}$ and the relevance-gated appeal factor is $0.82 + 0.18(0.80) = 0.82 + 0.144 = \mathbf{0.964}$ on all three frames.
1. **Clean Moon:** $\text{clean\_gate} = 1.0$, $\text{pos\_match} = 0.75(0.90)+0.25(0.90) = 0.90$, $\text{rel} = 0.90 \times 0.964 = 0.8676 \implies \text{score} = \mathbf{86.76}$.
2. **Pause Menu:** Same $\text{rel} = 0.8676$, but $\text{clean\_gate} = 1 - 0.90(1.0) = 0.10 \implies \text{score} = 100(0.10)(0.8676) = \mathbf{8.676}$ *(crushed $10\times$!)*.
3. **Non-Moon Cafe:** $\text{clean\_gate} = 1.0$, $\text{pos\_match} = 0.75(0.08) + 0 = 0.06$, $\text{rel} = 0.06 \times 0.964 = 0.05784 \implies \text{score} = \mathbf{5.784}$ *(crushed $15\times$ below the Clean Moon despite identical `0.80` visual appeal!)*.

</details>

### 5B. Greedy Cholesky `MAP-DPP` Diversity (Parallelepiped Volume)

Sorting purely by `score` would fill a 16-tile `--mosaic` with 16 nearly identical frames from the same 2-second moon shot or static-background visual-novel dialogue hold. `select_striking_frames` (`src/extract/striking_selection.cpp`) builds a two-pass scene-diverse pool ($M \le 600$) and runs a **Determinantal Point Process** with quality $q_i = \exp(T \cdot \text{score}_i / 100)$, PSD similarity $S_{ij} = (1 - 10^{-4})\tfrac{1 + \hat{v}_i\cdot\hat{v}_j}{2} + 10^{-4}\delta_{ij}$, a mode-calibrated Pass-1 semantic cosine ceiling ($T = 3.0,\; \hat{v}_i \cdot \hat{v}_j < 0.88$ up to `100` chronological frames for unprompted `--image-detect`; $T = 8.5,\; \hat{v}_i \cdot \hat{v}_j < 0.91$ up to `32` score-ranked frames for `--prompt`), an upper-$2/3$ `6×16` luma Zero-Mean Normalized Cross-Correlation (`ZNCC < 0.94`) guard that suppresses static-background dialogue-box toggles and affine fades, and a reachable Pass-2 temporal backfill ($|\Delta t| \ge 2.0\text{ s}$, ranked strictly after all Pass-1 distinct scenes) when a stationary-camera clip has fewer distinct scenes than requested mosaic tiles:

$$L_{ij} = q_i\, q_j\, S_{ij}, \qquad S^* = \arg\max_{|S| \le K} \log\det(L_S), \qquad e_i = \frac{L_{i, j^*} - \langle c_i, c_{j^*}\rangle}{\sqrt{d_{j^*}^2}}, \qquad d_i^2 \leftarrow \max\!\big(0,\; d_i^2 - e_i^2\big)$$

Geometrically, $\det(L_S)$ equals the **squared volume of the parallelepiped** spanned by the selected quality-weighted feature vectors. Incremental Cholesky updates each candidate's perpendicular residual $d_i^2 = L_{ii} - \|c_i\|_2^2$ in **$O(K^2 M)$** time without ever recomputing $O(K^3)$ matrix determinants.

![Greedy Cholesky MAP-DPP Parallelepiped Volume](diagrams/04_dpp_parallelepiped.svg)

#### Pen-and-Paper #5 — $2 \times 2$ Determinant & Cholesky Residual

Writing each kernel entry as an inner product $L_{ij} = \langle \tilde{u}_i, \tilde{u}_j \rangle$ of quality-scaled feature vectors, suppose unit-norm $\tilde{u}_1$ ($L_{11} = 1$) is already selected and we test a second unit vector $\tilde{u}_2$ ($L_{22} = 1$) with correlation $c = \langle \tilde{u}_1, \tilde{u}_2 \rangle = \cos\theta \in [0, 1]$:

$$\det\begin{pmatrix} 1 & c \\ c & 1 \end{pmatrix} = 1 - c^2 = \sin^2\theta = d_2^2$$

Compare the squared parallelogram area for a **near-duplicate frame ($c = 0.9$)** vs. a **distinct moon scene ($c = 0.1$)**.

<details>
<summary>Work out the numbers (click to check)</summary>

- **Duplicate shot ($c = 0.9$):** $\det = 1 - 0.9^2 = 1 - 0.81 = \mathbf{0.19}$ *(parallelogram collapses into a thin sliver — rejected!)*.
- **Distinct moon scene ($c = 0.1$):** $\det = 1 - 0.1^2 = 1 - 0.01 = \mathbf{0.99}$ (**$5.2\times$ larger squared volume** — selected for `--mosaic`!).

</details>

---

## 6. Quick Reference: Tensor Shapes, Constants & CLI

| Pipeline Stage | Key Shapes & Constants | Asymptotic / Runtime Win | Implementation |
| :--- | :--- | :--- | :--- |
| **Lazy Model Bundle** | `FFMS v2` FP16 (`~153 MB` `.rdata` in `<install>/strikemamba_model.dll`) | `extract.exe` stays `~38 MB`; zero load cost unless needed | `src/extract/embedded_striking_model.cpp` |
| **Stage 1 Coarse Sweep** | `<= 2,500` steps, `Δt >= 0.25 s`, `±0.48 Δt` I-frame snap | Skips inter-frame GOP decode in `NVDEC` VRAM | `src/extract/striking_frame_extractor.cpp` |
| **Stage 2 Micro-Bursts** | Top-`24` peaks (`junk < 0.80`, `>= 0.45 s` gap, `cos < 0.91`, `ZNCC < 0.94`), `±0.20 s` (`<= 16` frames) | Native-FPS apex precision without static-hold starvation | `src/extract/striking_frame_extractor.cpp` |
| **AnyRes + Foveated ViT** | `144` global (`256×144`) + Top-`48` fovea (`512×288`) + `2` `[CLS]` = `194×512` | **3× fewer patches**, **9× fewer** $O(N^2)$ attention pairs | `tools/train_striking_model/student_arch.py` |
| **Prompt Grounding** | `6`-layer `16,384` WordPiece + calibrated CLIP $\sigma(18(\cos - \mu_{\text{pos}}))$ + `8`-head Cross-Attention | Adaptive $\mu_{\text{pos}} \in [0.14, 0.24]$ + `4`-patch small-target lock-on | `src/extract/gpu/strikemamba_cuda.cpp` |
| **Bi-Mamba Temporal SSM** | `4` layers (`d_in = 1024`, `d_state = 16`), forward + backward scan | **$O(T)$ linear time** sharp climax vs. pan-blur separation | `src/extract/gpu/strikemamba_cuda.cpp` |
| **Cholesky `MAP-DPP`** | Pool `M <= 600`, $q_i = e^{T\cdot\text{score}_i/100}$ ($T = 3.0 / 8.5$), `< 0.88` / `< 0.91` + upper `ZNCC < 0.94`, Pass-2 `>= 2.0 s` | **$O(K^2 M)$** diversity + dialogue-box dedup + stationary-clip backfill | `src/extract/striking_selection.cpp` |

```bash
# Unsupervised striking-frame detection + contact-sheet mosaic
extract <video.mp4> --image-detect --mosaic

# Open-vocabulary prompt search with negative-prompt gating + mosaic
extract <video.mp4> --prompt "glowing full moon in night sky" --negative-prompt "pause menu, subtitles" --mosaic
```
