# Engineering Specification: Multimodal Clinical Proof-of-Concept

## 1. Project Overview & Objective

This specification guides the construction of a small-scale experimental testbed comparing a novel Decoupled Perceiver with Active Reliability Masking & Temporal Biasing against a Standard Early-Fusion Multimodal Transformer Baseline.

The core objective is to prove two hypotheses on paired waveform (ECG, PPG, ABP) and Electronic Health Record (EHR) data:

1. Active reliability masking preserves downstream task accuracy under heavy sensor noise/artifacts where standard attention mechanisms collapse.
2. Modality-specific latent bottlenecks and Logarithmic Temporal ALiBi prevent high-frequency continuous data from drowning sparse, irregular clinical events across uneven temporal spans.

---

## 2. Shared Data Pipeline & Preprocessing Protocol

### 2.1 Waveform Pipeline (High-Frequency Stream)

* **Target Channels:** 3 synchronous continuous signals (e.g., Lead II ECG, Plethysmogram (PPG), and Arterial Blood Pressure (ABP)).
* **Sampling Rate & Windowing:**
* Raw input is resampled to a unified constant rate **[Configurable: e.g., 100 Hz]**.
* Observation window **[Configurable: e.g., T_wave = 300 seconds]**.
* Windows are split into non-overlapping patches **[Configurable: e.g., 2.5 seconds / 250 time steps]**.


* **Token Projection:**
* Single 1D convolution per channel **[Configurable: e.g., kernel_size=250, stride=250]**, projecting each patch to a shared hidden dimension **d**.
* Channel identifier embeddings added elementwise.
* Timestamp tagging: Each patch i has an associated physical timestamp t_i in seconds from window onset.



### 2.2 Clinical EHR Pipeline (Sparse Irregular Stream)

* **Target Event Types:**
1. *Laboratory Results & Vitals:* Numerical observations with timestamp t and feature ID.
2. *Medication Administrations / Interventions:* Categorical events with timestamp t.
3. *Clinical Free Text Snippets / Diagnoses:* Encoded via a frozen lightweight embedding model (e.g., all-MiniLM-L6-v2 or Bio_ClinicalBERT extracted offline).


* **Token Representation:**
* Categorical/Lab features: Embedding(num_vocab, d) + MLP(value).
* Each token j carries an absolute elapsed time t_j (measured relative to the waveform window).
* EHR sequence length M is dynamically padded/masked up to a maximum **[Configurable: e.g., max_M = 64]**.



### 2.3 Synthetic Noise Injection Protocol (Testbed Validation)

To benchmark artifact resilience, the data loader must support a deterministic, parameter-controlled noise injection pipeline on waveform patches.

* **Proposed Noise Types [Configurable / Subject to refinement]:**
* *High-frequency motion artifact:* Bandpass Gaussian noise.
* *Sensor detachment / Flatline:* Signal forced to 0 with minimal baseline hiss.
* *Baseline wander / Drift:* Low-frequency sinusoidal drift.


* **Noise Regimes:** Evaluated at varying corrupted token fractions rho (e.g., 0.0, 0.1, 0.25, 0.50, 0.75) across randomly selected channels.

### 2.4 Downstream Evaluation Tasks

**[Configurable: Select tasks based on dataset availability]**

* **Task 1 (Primary Classification):** e.g., In-hospital 24-hour decompensation/mortality.
* **Task 2 (Phenotyping / Multi-label):** e.g., Acute hypotensive or arrhythmic event within the next observation window.

---

## 3. Architecture Specification: Novel Model

### Architectural Flowchart

```
Raw Waveforms                     EHR Events 
      │                                │
      ▼                                ▼
[Naive Cross-Attn]               [Clinical Bottleneck]
Q_naive (K_w, V_w)             Q_clin (K_ehr, V_ehr) + Log T-ALiBi
      │                                │
      ▼                                ▼
   Z_naive                          Z_clin 
      │                                │
      ▼                                │
[Reliability Predictor]                │
Outputs r_i in [eps, 1]                │
      │                                │
      ▼                                │
[Robust Cross-Attn]                    │
Q_wearable (K_w, V_w)                  │
+ CT-RoPE + ln(r_i) bias               │
      │                                │
      ▼                                │
  Z_wearable                           │
      │                                │
      └───────────────┬────────────────┘
                      │
                      ▼
        Concat Z_global = [Z_wearable || Z_clin]
        Time Grid T_global = [T_w || T_ehr]
                      │
                      ▼
         [Global Fusion Transformer]
         Self-Attention with Log T-ALiBi
                      │
                      ▼
               Prediction Head

```

### 3.1 Dimensions & Hyperparameters

**[Configurable Assumptions for a ~2M parameter tiny model]**

* Hidden dimension: d = 128
* Attention heads: H = 4
* Wearable Latent Queries: K_wearable = 64
* Clinical Latent Queries: K_clinical = 32
* FFN expansion ratio: 4x

### 3.2 Wearable Branch: Dual-Pass Extraction

#### 3.2.1 Pass 1: Naive Cross-Attention

* Inputs: Raw waveform tokens, naive queries Q_naive (learned parameters).
* Raw tokens include channel embeddings and a linear temporal embedding for initial ordering.
* Output: Z_naive

#### 3.2.2 Reliability Predictor

* Lightweight network **[Configurable: e.g., 1D-CNN or 2-layer MLP]**.
* Input for token x_i at time t_i: Concatenation of x_i with its temporally nearest latent token from Z_naive, plus local channel statistics (cross-channel variance over concurrent ECG/PPG/ABP tokens).
* Activation: Sigmoid mapped to [eps, 1.0] with strictly clamped eps = 1e-4 (to prevent -infinity in logit bias).

#### 3.2.3 Pass 2: Robust Cross-Attention

* Queries: Q_wearable assigned rigid, equidistant anchor timestamps t_q.
* Positional encoding: Continuous-Time RoPE (CT-RoPE) applied to queries and keys based on exact continuous timestamps.
* Attention Logit Bias:
AttnLogits(q, i) = Standard_Attn(Q, K) + ln(r_i)
* Output: Z_wearable

### 3.3 Clinical Branch: Sparse Bottleneck with Logarithmic T-ALiBi

* Inputs: Raw EHR tokens X_ehr, learned clinical queries Q_clinical.
* Cross-attention scores with Logarithmic T-ALiBi:
Score(q, k) = Standard_Attn(Q, K) - min(m_h * ln(1 + |t_q - t_k| / tau), beta)
* m_h: Head-specific decay slopes.
* tau: Scale normalization constant **[Configurable]**.
* beta: Hard attention penalty cap **[Configurable]**.


* Output: Z_clinical

### 3.4 Multimodal Global Fusion

* Concatenation: Z_global = [Z_wearable || Z_clinical].
* Aligned Timestamp Array: T_global = [t_w || t_ehr].
* Backbone: Standard Transformer Self-Attention using Global Logarithmic T-ALiBi over the combined absolute time grid T_global.
* Classification Head: Pooling over Z_global -> Linear projection to task classes.

### 3.5 Pre-training Loss Formulation

L_total = L_masked + lambda * L_consistency

* **L_masked:** Masked Autoencoding (MAE) reconstruction on uncorrupted tokens.
* **L_consistency:** Latent invariance loss (e.g., MSE) between clean waveform input X and synthetically corrupted input X_noisy: || Z_wearable(X) - Z_wearable(X_noisy) ||^2
* **[Configurable: lambda weighting]**

---

## 4. Architecture Specification: Baseline Model

To ensure an apples-to-apples comparison, the baseline uses the exact same parameter scale and identical tokenizers, but implements the standard early-fusion paradigm without reliability masking or decoupled bottlenecks.

### Baseline Flowchart

```
Raw Waveforms                     EHR Events 
   │ (1D Conv)                       │ (Embedding/MLP)
   ▼                                 ▼
Wearable Tokens                   EHR Tokens 
   │                                 │
   └─────────────────┬───────────────┘
                     │
                     ▼
          Concatenate All Tokens
                     │
                     ▼
        [Standard Linear Positional /
           Learned Time Embedding]
                     │
                     ▼
       [Standard Transformer Encoder]
       (Standard Softmax, No Logit Bias,
           No Decoupled Bottlenecks)
                     │
                     ▼
              Prediction Head

```

### 4.1 Structural Mechanics

* **Tokenizers:** Reuses the exact same 1D patcher for waveforms and identical feature embeddings for EHR.
* **Early Concatenation:** All tokens concatenated directly into a single sequence.
* **Positional / Temporal Encoding:** Standard learned absolute temporal embeddings added directly to tokens (No CT-RoPE, no Logarithmic T-ALiBi penalties).
* **Transformer Core:** N layers **[Configurable to match novel model's parameter count]** of standard Transformer Encoder with standard Softmax attention.
* **Downstream Head:** Standard mean pooling across all sequence tokens -> Linear projection.

---

## 5. Comparative Evaluation & Experiment Harness

The harness must train and evaluate both models under identical conditions to validate architectural improvements. Both models must fall within a strict parameter parity tolerance (e.g., +/- 5%).

### 5.1 Required Evaluation Suite

| Experiment | Purpose | Metric | Expected Outcome |
| --- | --- | --- | --- |
| **Clean Baseline** (rho = 0.0) | Assess clean-data performance parity | AUROC, AUPRC | Both models perform competitively |
| **Noise Degradation Sweep** | Test reliability predictor & logit bias | AUROC vs. rho curve | Novel model degrades gracefully; baseline degrades sharply |
| **Channel Ablation** | Test cross-channel robustness | AUROC | Novel model redistributes attention to remaining clean channels |
| **Long-Gap Temporal Stress** | Test Log T-ALiBi on skewed intervals | AUROC | Novel model retains anchor signals; baseline exhibits temporal aliasing |
| **Token Attention Analysis** | Check for "token drowning" | Sum of attention to EHR | Novel model allocates balanced attention mass; baseline EHR attention -> 0 |

### 5.2 Implementation Verification Checklist for Code Generation

1. **Mathematical Safety:** Ensure ln(r_i) never receives 0 (enforce strictly clamped lower bound).
2. **Batching:** Dynamic padding for variable EHR lengths with explicit boolean attention masks (key_padding_mask).
3. **Data Leakage:** Patient splits strictly isolated by subject_id before window slicing.
4. **Modality Invariance:** When a modality is missing, verify the Perceiver cross-attention completes execution without requiring placeholder zero-tensor padding.
