# Nuclear Norm Regularization: Implementation Options for Sparse-Reg Pretraining

---

## 1. What "Nuclear Norm Regularization" Actually Means

The nuclear norm of a matrix A, denoted ||A||_*, is the sum of its singular values: ||A||_* = Σ_i σ_i(A). Penalizing nuclear norm encourages the target matrix to be low-rank, because the minimum-nuclear-norm solution to an underdetermined system is the one with fewest nonzero singular values (analogous to how L1 encourages element-wise sparsity).

In the context of deep learning, the question is: **what do we apply the nuclear norm penalty to?** This single design choice is the most consequential decision in the entire approach, and the literature offers several distinct answers with very different computational profiles and regularization effects.

---

## 2. The Design Space: What to Regularize

### 2.1 Weight Matrices Directly

**Penalty:** λ · Σ_layer ||W_layer||_*

Penalizing the nuclear norm of each weight matrix encourages individual layers to be low-rank. This is the simplest approach and the most natural analogue to L1/L2 weight regularization.

**Relationship to existing methods:** Standard L2 weight decay (used in AdamW) already implicitly penalizes the Frobenius norm ||W||_F = sqrt(Σ_i σ_i²). Nuclear norm is "softer" — it penalizes Σ_i σ_i rather than sqrt(Σ_i σ_i²), applying more uniform pressure across all singular values rather than disproportionately penalizing the largest ones.

**Key reference:** Yoshida & Miyato (2017, arXiv:1705.10941) — spectral norm regularization, which penalizes only the *largest* singular value σ_max(W) as a Lipschitz constraint.

### 2.2 The Input–Output Jacobian

**Penalty:** λ · ||J_f(x)||_* where J_f(x) = ∂f(x)/∂x

Penalizing the nuclear norm of the network's Jacobian encourages the function to behave locally like a low-rank linear map — it varies meaningfully along only a handful of input directions near any point. This is a *functional* rather than *parametric* regularization: it constrains what the network *does*, not what its weights *look like*.

**Key reference:** Scarvelis & Solomon (NeurIPS 2024, arXiv:2405.14544) — the paper most directly relevant to our proposals. They show how to make Jacobian nuclear norm tractable for deep networks via compositional decomposition.

### 2.3 Per-Layer Jacobians

**Penalty:** λ · Σ_layer ||J_layer(h_in)||_*

A middle ground: penalize the nuclear norm of each layer's Jacobian (∂layer_output/∂layer_input) rather than the full network Jacobian. Computationally much cheaper than the full Jacobian and can be applied selectively (e.g., only to FFN blocks).

**Key reference:** Hoffman, Roberts & Yaida (ICLR 2020, arXiv:1908.02729) — efficient stochastic approximation of layer Jacobian norms.

### 2.4 Attention Maps

**Penalty:** λ · Σ_head ||A_head||_* where A = softmax(QK^T/√d)

Low-rank attention is a known empirical phenomenon (Dong et al., 2021). Penalizing attention matrix nuclear norm directly encourages this. However, this targets a different "kind" of sparsity than FFN sparsity and is arguably orthogonal to the MoE comparison.

**Relevance to our study:** Lower priority. Our research question is about FFN-level sparsity (MoE replaces FFNs with routed experts). Regularizing attention is interesting but confounds the comparison.

---

## 3. Implementation Approaches: A Complete Catalog

### Approach A: Full SVD

**Algorithm:** For each target matrix A (weight or Jacobian): compute A = UΣV^T via SVD, then penalty = λ · Σ_i σ_i.

**Complexity:** O(min(m,n) · m · n) per matrix. For our FFN layer with d_model=512, d_ff=1365: ~3.6 × 10^8 FLOPs per layer, per step.

**Memory:** O(m·n) for the matrix plus O(min(m,n)²) for SVD factors.

**Backprop through SVD:** Technically possible but numerically delicate — degenerate (repeated) singular values cause gradient blow-up. JAX's `jnp.linalg.svd` supports autodiff but needs eigenvalue stabilization for reliability.

**Verdict:** Too expensive for per-step use during pretraining. Useful only for offline analysis or as a ground-truth reference.

### Approach B: Power Iteration (Spectral Norm Only)

**Algorithm:** Estimate σ_max(W) via iterating: v ← W^T u / ||W^T u||, u ← Wv / ||Wv||. After k iterations, σ_max ≈ u^T W v.

**Complexity:** O(k · m · n) per matrix, with k = 1–3 typical. For d_model=512, d_ff=1365, k=1: ~1.4 × 10^6 FLOPs per layer — extremely cheap.

**What it gives:** Only the *largest* singular value. This constrains the Lipschitz constant but is NOT the nuclear norm (which sums ALL singular values). Penalizing σ_max prevents any single direction from dominating but does not directly encourage low-rank structure.

**Key reference:** Miyato et al. (ICLR 2018, arXiv:1802.05957). Widely adopted — PyTorch has `spectral_norm` built in; dm-haiku and Flax have JAX equivalents.

**Verdict:** Very cheap and well-proven, but it regularizes a different thing than nuclear norm. Best used as a **complementary** constraint (Lipschitz stability) rather than the primary sparsity mechanism.

### Approach C: Composition Frobenius Decomposition (Scarvelis & Solomon 2024)

**Core insight:** For any function f = g ∘ h, the Jacobian nuclear norm admits a variational upper bound:

> ||J_f(x)||_* ≤ (1/2)(||J_g(h(x))||_F² + ||J_h(x)||_F²)

This replaces one expensive SVD with two cheap Frobenius norms of sub-Jacobians. For a deep network f = f_L ∘ ... ∘ f_1, the bound decomposes into a sum of per-layer Frobenius norms.

**For a transformer FFN block** f(x) = W_down · σ(W_gate · x ⊙ W_up · x):

The FFN can be decomposed into sub-functions (linear projection → activation → linear projection). The penalty becomes a sum of Frobenius norms of the Jacobians of these sub-functions, each of which is cheaply computable:

- J of a linear layer W applied to input x is just W itself, so ||J||_F² = ||W||_F² (trivially cheap — just sum of squared weights)
- J of the nonlinearity σ evaluated at z is diag(σ'(z)), so ||J||_F² = Σ_i σ'(z_i)² (also trivially cheap)

**Total cost of the Frobenius decomposition for one FFN layer:**

||W_gate||_F² + ||W_up||_F² + Σ_i σ'(z_i)² + ||W_down||_F² = sum of squared weights + sum of squared activation derivatives. This is O(total_params_in_layer) — **essentially free** compared to the forward pass.

**Implementation in JAX:**
```python
def composition_frobenius_penalty(layer_params, activations):
    """No Jacobian materialization needed."""
    penalty = 0.0
    # Weight Frobenius norms
    for W in [layer_params.gate, layer_params.up, layer_params.down]:
        penalty += jnp.sum(W ** 2)
    # Activation derivative norms (for SwiGLU: σ(x) = x · sigmoid(x))
    penalty += jnp.sum(swiglu_derivative(activations) ** 2)
    return penalty
```

**What it gives:** An upper bound on the Jacobian nuclear norm. Not the exact nuclear norm, but it encourages the same qualitative behavior (low local rank). The bound is tight when the sub-Jacobians are well-conditioned.

**Paper's additional contribution:** They also develop a *denoising-style* estimator that provides a tighter bound by sampling noise perturbations. The denoising version is slightly more expensive (one extra forward pass per step) but provably tighter.

**Code:** https://github.com/cscarv/nuclear-norm-reg-dl (PyTorch). No existing JAX port, but the core computation is 5–10 lines of JAX.

**Verdict:** **The most practical option for pretraining.** Near-zero computational overhead, theoretically grounded, no SVD needed. The main downside is that it's an upper bound, not the exact nuclear norm — but as a regularizer, the exact value doesn't matter, only the gradient signal.

### Approach D: Hutchinson Trace Estimator for Jacobian Frobenius Norm

**Algorithm:** The Frobenius norm of the Jacobian satisfies ||J||_F² = tr(J^T J). The Hutchinson estimator approximates this without materializing J:

> ||J_f(x)||_F² ≈ E_z[||J_f(x) z||²] where z ~ N(0, I) or Rademacher(±1)

Each sample requires one Jacobian-vector product (JVP), which JAX computes via `jax.jvp` in one forward pass — no Jacobian materialization.

**Complexity:** O(k × forward_pass_cost) where k = number of random samples (typically 4–10). For our FFN layer: ~4–10× the cost of one forward pass through that layer.

**Memory:** O(batch_size × d_model) per sample — minimal.

**Key reference:** Hoffman et al. (ICLR 2020, arXiv:1908.02729), with efficient implementation at https://github.com/facebookresearch/jacobian_regularizer.

**Variance:** With k=10 Rademacher samples, the estimator has relative error ~1/√(10) ≈ 30%. This is noisy but sufficient for a regularizer (the gradient signal is unbiased). Hutch++ (Meyer et al., 2021) can halve the variance for the same number of samples.

**What it gives:** The Jacobian Frobenius norm, not the nuclear norm. Recall ||A||_* ≤ √rank(A) · ||A||_F, so Frobenius is an upper bound on nuclear norm (up to a rank factor). Penalizing Frobenius encourages low Jacobian norm overall but doesn't specifically target rank reduction as strongly as nuclear norm.

**Implementation in JAX:**
```python
def jac_frobenius_hutchinson(f, x, key, num_samples=10):
    keys = jax.random.split(key, num_samples)
    def single_sample(k):
        z = jax.random.rademacher(k, x.shape)
        _, Jz = jax.jvp(f, (x,), (z,))  # one forward pass
        return jnp.sum(Jz ** 2)
    return jnp.mean(jax.vmap(single_sample)(keys))
```

**Verdict:** A solid mid-range option. More principled than Approach C (targets the actual Jacobian, not just weight norms) but ~5–10× more expensive. Good for validating that Approach C is working as intended.

### Approach E: Variational Factorization

**Mathematical identity:** ||A||_* = min_{UV^T = A} (1/2)(||U||_F² + ||V||_F²)

This means: instead of penalizing nuclear norm directly, factorize each weight matrix W = UV^T and penalize (||U||_F² + ||V||_F²)/2. The minimum of this penalty over all factorizations equals the nuclear norm exactly.

**For pretraining:** This amounts to replacing each FFN weight matrix with an explicit low-rank factorization W = UV^T where U ∈ R^{m×r} and V ∈ R^{n×r}, and applying weight decay to U and V. The rank r is a hyperparameter.

**Connection to LoRA:** This is literally the LoRA parameterization applied during pretraining rather than fine-tuning. Arora et al. (arXiv:2407.09835) tested this up to 1.3B parameters and found that structured (low-rank) FFNs show steeper scaling curves than dense, with 2.6× FFN speedup and 32% parameter reduction.

**Complexity:** Depends on rank r. Forward pass through UV^T x costs O(nr + mr) instead of O(mn). If r << min(m,n), this is a substantial speedup. Penalty computation is just weight decay on U, V — essentially free.

**What it gives:** Exact nuclear norm regularization (in the limit of optimal factorization), plus a hard rank constraint (rank ≤ r). This is stronger than nuclear norm alone: it doesn't just encourage low rank, it enforces it.

**Verdict:** Architecturally clean and well-understood via the LoRA literature. The main drawback is that it changes the model architecture (from dense to factored), which muddies the comparison: is any behavioral difference due to the regularization signal or due to the restricted capacity? If we want a clean comparison against dense and MoE, we should impose sparsity via a *penalty* (soft constraint) rather than a *parameterization* (hard constraint).

### Approach F: Randomized SVD

**Algorithm:** Approximate the top-r singular values/vectors via random projection: project the m×n matrix A to an m×r matrix via A·Q where Q is random Gaussian, then compute the SVD of the smaller matrix.

**Complexity:** O(m·n·r + r³) where r is the target rank. For r=32, d_model=512, d_ff=1365: ~4.5 × 10^7 FLOPs per layer — ~10× cheaper than full SVD but ~30× more expensive than Approach C.

**What it gives:** Approximate nuclear norm (truncated to top-r singular values). Good approximation if the matrix is approximately rank-r; poor if the spectrum is flat.

**Verdict:** A useful diagnostic tool for measuring how low-rank the FFN Jacobians actually become during training. Not recommended as the per-step penalty due to cost — use Approach C or D for the actual regularizer and Approach F for periodic monitoring (e.g., every 1000 steps).

### Approach G: Direct Weight Nuclear Norm via SVD (Periodic)

**Algorithm:** Every k steps: compute full SVD of each FFN weight matrix, compute penalty = λ · Σ_i σ_i, apply gradient.

**Amortized cost:** If applied every k=100 steps, the per-step amortized cost drops to ~1% of full SVD. But the gradient signal is stale (100 steps old), which may cause oscillation.

**Literature:** No strong evidence that periodic application works well. The penalty landscape changes with each step, so a gradient from 100 steps ago points in the wrong direction. The Scarvelis paper applies the penalty every step.

**Verdict:** Fragile and poorly motivated. Avoid.

---

## 4. What to Apply the Regularizer To

Independently of the computational approach, we must choose which components of the transformer to regularize:

### Option 1: FFN Weight Matrices Only (Recommended)

Penalize ||W_gate||_*, ||W_up||_*, ||W_down||_* for each transformer layer.

**Rationale:** Our research question compares FFN-level sparsity (MoE routes tokens to different FFN experts). The most direct analogue is to encourage the FFN to be low-rank — which means only some "directions" in the FFN are active for any given input, analogous to only some experts being active in MoE.

**Advantage:** Clean comparison. The attention mechanism is identical across Dense, MoE, and Sparse-Reg, isolating the FFN as the source of architectural variation.

### Option 2: FFN Jacobians (Functional Regularization)

Penalize ||J_FFN(x)||_* for each FFN block.

**Rationale:** This constrains what the FFN *does* (its local behavior) rather than what its weights *look like*. A weight matrix can have high nuclear norm but still produce low-rank Jacobians if the nonlinearity (SwiGLU) "selects" only a few directions.

**Advantage:** More directly relevant to the model's behavior. A low-rank Jacobian means the FFN produces outputs that vary along only a few directions — which is functionally similar to MoE's routing (where only a few expert outputs contribute).

**Disadvantage:** More expensive to compute (requires Approach C or D, not just weight norms).

### Option 3: Both (Weight + Jacobian)

Penalize a combination: λ_w · Σ ||W||_* + λ_J · ||J_FFN||_F².

**Disadvantage:** Two hyperparameters to tune, potentially confounding.

### Recommendation

**Use Option 2 (FFN Jacobians) via Approach C (Composition Frobenius).** This gives the most conceptually clean comparison with MoE: both approaches constrain which "directions" the FFN is active along, but MoE does it via discrete routing while Jacobian nuclear norm does it via continuous penalization. And thanks to the composition decomposition, the cost reduces to summing squared weights and squared activation derivatives — almost identical in cost to Option 1 anyway.

---

## 5. Ranked Options for Our Setting

Taking into account: 100M–300M scale, JAX/Levanter, 4×A40, pretraining for 3–5B tokens, need for clean comparison with MoE.

### Rank 1: Composition Frobenius on FFN Jacobians (Approach C + Option 2)

**What:** Decompose the FFN Jacobian nuclear norm into per-sublayer Frobenius norms using Scarvelis & Solomon's compositional bound. In practice, this reduces to penalizing Σ(||W_gate||_F² + ||W_up||_F² + ||W_down||_F² + ||σ'(z)||²).

**Overhead:** <1% of training step time (negligible — it's a sum over weights that are already in memory).

**Hyperparameters:** One: λ (regularization strength). Sweep 3 values in pilot.

**Strengths:**
- Theoretically grounded upper bound on Jacobian nuclear norm
- Near-zero computational overhead
- No SVD, no Jacobian materialization, no stochastic estimation
- Simple to implement in JAX (5–10 lines)
- Targets FFN behavior (functional sparsity), not just weight structure
- The penalty gradient is deterministic (no estimator variance)

**Weaknesses:**
- It's an *upper bound*, not the exact nuclear norm. The bound is tight only when sub-Jacobians are well-conditioned.
- Empirically, the Frobenius-of-weights component dominates (activation derivatives are small for well-trained networks), so this may behave like "enhanced weight decay" rather than a genuinely novel regularizer.
- No one has tested this on transformer pretraining at any scale (the original paper tests on image tasks).

**Risk mitigation:** Monitor the actual Jacobian nuclear norm (via periodic randomized SVD, Approach F) to verify that the compositional penalty is indeed reducing it.

**Implementation sketch:**
```python
def sparse_reg_loss(model, batch, lambda_nn=0.01):
    lm_loss = standard_lm_loss(model, batch)

    nn_penalty = 0.0
    for layer in model.transformer.layers:
        ffn = layer.ffn
        # Weight Frobenius norms (trivially cheap)
        nn_penalty += jnp.sum(ffn.w_gate ** 2)
        nn_penalty += jnp.sum(ffn.w_up ** 2)
        nn_penalty += jnp.sum(ffn.w_down ** 2)
        # Activation derivative norm (requires one forward through FFN)
        z = ffn.w_gate @ layer_input  # gate pre-activation
        nn_penalty += jnp.sum(swiglu_deriv(z) ** 2)

    return lm_loss + lambda_nn * nn_penalty
```

### Rank 2: Hutchinson Jacobian Frobenius (Approach D + Option 2)

**What:** Estimate ||J_FFN(x)||_F² via Hutchinson's trace estimator with k=4–8 random JVPs per step.

**Overhead:** ~15–30% of training step time (k extra forward passes through each FFN block).

**Hyperparameters:** Two: λ (strength) and k (number of Hutchinson samples). k=8 is a safe default.

**Strengths:**
- Targets the *actual* Jacobian Frobenius norm (not an upper bound)
- Well-validated in the robustness literature (Hoffman et al., ICLR 2020)
- Unbiased estimator (correct in expectation)
- No SVD needed
- Good JAX integration (jax.jvp is efficient)

**Weaknesses:**
- 15–30% overhead is meaningful over 60+ hours of pretraining (~10–18 extra hours)
- Stochastic: adds noise to the loss, which may interact badly with Adam's momentum
- Still targets Frobenius norm (||J||_F), not nuclear norm (||J||_*). These differ: Frobenius penalizes large singular values more, while nuclear norm penalizes all equally. For encouraging low rank, nuclear norm is theoretically preferred.
- Requires careful batching with `jax.vmap` to amortize overhead

**When to prefer over Rank 1:** If Rank 1 turns out to be "too close to weight decay" in practice (i.e., it doesn't produce qualitatively different behavior from a dense model with strong weight decay), Rank 2 provides a genuinely input-dependent regularizer.

### Rank 3: Weight Nuclear Norm via Power Iteration (Approach B + Option 1)

**What:** Penalize σ_max(W) of each FFN weight matrix using power iteration (1–3 iterations per step). Optionally extend to a soft version: estimate top-r singular values via r parallel power iterations and penalize their sum.

**Overhead:** ~3–5% of step time (a few matrix-vector products per layer).

**Hyperparameters:** Two: λ (strength) and optionally r (number of singular values to track).

**Strengths:**
- Very well-proven in practice (spectral norm is standard in GAN training)
- Extremely cheap
- Stable training dynamics (Miyato et al., 2018)
- dm-haiku already provides a JAX reference implementation

**Weaknesses:**
- Spectral norm (σ_max only) is a Lipschitz constraint, NOT a low-rank regularizer. It prevents any one direction from dominating but doesn't encourage overall low rank.
- Extending to nuclear norm requires tracking ALL singular values, which brings us back to SVD.
- Tracking the top-r singular values via r parallel power iterations costs O(r·m·n) per step, which gets expensive for large r.
- Less conceptually clean as a "sparsity" mechanism: Lipschitz constraint ≠ rank constraint.

**When to prefer:** As a supplementary regularizer alongside Rank 1 or Rank 2, not as the primary mechanism. Adding a soft spectral norm constraint prevents training instability without affecting the low-rank signal.

### Rank 4: Variational Factorization (Approach E)

**What:** Replace each FFN weight matrix W ∈ R^{m×n} with UV^T where U ∈ R^{m×r}, V ∈ R^{n×r}. Apply standard weight decay to U, V.

**Overhead:** Negative — the factored FFN is *faster* than dense (forward pass costs O(nr + mr) instead of O(mn)). For r = 64 with d_model=512, d_ff=1365: ~50% FFN speedup.

**Strengths:**
- Exact nuclear norm regularization (weight decay on factors ↔ nuclear norm on their product)
- Computationally cheaper than dense (not just "low overhead" — actually faster)
- Well-studied at transformer scale (Arora et al., arXiv:2407.09835 — up to 1.3B parameters)
- Rank r is a transparent, interpretable hyperparameter
- No Jacobian computation, no stochastic estimation

**Weaknesses:**
- **Fundamental concern for our study:** This changes the model architecture. The Sparse-Reg model is no longer a "dense model with a regularization penalty" — it's a "reduced-rank model." This confounds the comparison: if the Sparse-Reg model steers differently from dense, is it because of the regularization signal or because it has fewer effective parameters? MoE doesn't reduce FFN capacity — it increases total parameters while routing selectively. Factorization reduces capacity outright.
- Hard rank constraint (rank ≤ r) is inflexible. The network can't decide that some layers need higher rank than others (without per-layer r tuning).
- The rank r must be chosen before training. Too small → underfitting. Too large → no regularization effect.

**When to prefer:** If the research question evolves from "regularization-based sparsity vs MoE" to "low-rank architectures vs MoE," this becomes the best option. It's also useful as an **ablation**: compare Rank 1 (soft nuclear norm, preserves dense architecture) vs Rank 4 (hard rank constraint, changes architecture) to isolate the effect of soft vs hard sparsity.

### Rank 5: Full SVD, Periodic (Approach G)

**Not recommended for the primary regularizer.** Useful only as a diagnostic: every 1000 steps, compute the actual nuclear norm of each FFN weight matrix and log it. This lets us verify that the Rank 1 or Rank 2 penalty is actually reducing nuclear norm as intended.

---

## 6. Practical Considerations Specific to Our Setup

### JAX / Levanter Compatibility

All recommended approaches are JAX-compatible:

- **Rank 1 (Composition Frobenius):** Pure arithmetic on weights and activations. Fully compatible with `jax.jit`, `jax.grad`, and Haliax named axes.
- **Rank 2 (Hutchinson):** Requires `jax.jvp` inside the training loop, which is supported but adds compilation complexity. Must be carefully `vmap`-ed over the Hutchinson samples.
- **Rank 3 (Power iteration):** dm-haiku has a reference implementation. Porting to Haliax/Equinox is straightforward.
- **Rank 4 (Factorization):** Requires modifying the model architecture (different `haliax.nn.Linear` shapes), which is a deeper integration.

### Interaction with FSDP

FSDP shards parameters across devices. The Composition Frobenius penalty (Rank 1) computes `jnp.sum(W ** 2)` per weight shard, then all-reduces. This is identical to how weight decay works in FSDP — no special handling needed.

The Hutchinson estimator (Rank 2) requires a forward pass through the FFN with a random input. Under FSDP, this means gathering the full weight matrix for the JVP computation, which may increase communication. Needs testing in the pilot.

### Interaction with bfloat16 Mixed Precision

Nuclear norm (sum of singular values) is sensitive to floating-point precision. In bfloat16:
- The Composition Frobenius penalty (Rank 1) computes sums of squared weights, which is stable in bfloat16 (same numerics as weight decay).
- The Hutchinson estimator (Rank 2) involves JVPs through the FFN, which should be computed in float32 for stability. This is standard practice in JAX (upcast for the regularizer, keep bfloat16 for the main loss).

### Integration Point in Levanter

Levanter's training loop accepts a `loss_fn(model, batch) → scalar`. The regularization penalty can be added directly inside this function:

```python
def loss_fn_with_nuclear_reg(model, batch):
    lm_loss = standard_loss(model, batch)
    reg = composition_frobenius_penalty(model)  # Rank 1
    return lm_loss + lambda_nn * reg
```

No modification to the optimizer, checkpointing, or data loading needed. The `nuclear_norm_weight` and `nuclear_norm_every_k_steps` config fields in `SparseRegLlamaConfig` control λ and application frequency.

---

## 7. The Pilot Sweep

For the nuclear norm coefficient sweep (budgeted at ~1.5 × 10^18 FLOPs in the proposals), we recommend:

**Method:** Rank 1 (Composition Frobenius).

**Sweep values:** λ ∈ {0.001, 0.01, 0.1}, all at 100M scale, same 1B tokens each.

**Selection criterion:** Choose the λ that maximally reduces the actual FFN Jacobian rank (measured via periodic randomized SVD every 1000 steps) without degrading validation perplexity by more than 5% relative to the unregularized dense baseline.

**Diagnostic logging (all runs):**
- Validation perplexity (every 100 steps)
- FFN weight nuclear norms per layer (every 1000 steps, via full SVD — affordable at 100M scale)
- FFN Jacobian approximate rank (every 1000 steps, via randomized SVD with r=32)
- Effective rank metric: ||σ||_1 / ||σ||_∞ (ratio of nuclear to spectral norm)

---

## 8. Key References

### Core

- Scarvelis & Solomon (2024). Nuclear Norm Regularization for Deep Learning. NeurIPS 2024. [arXiv:2405.14544](https://arxiv.org/abs/2405.14544). Code: [github.com/cscarv/nuclear-norm-reg-dl](https://github.com/cscarv/nuclear-norm-reg-dl)

### Spectral / Lipschitz Regularization

- Miyato et al. (2018). Spectral Normalization for Generative Adversarial Networks. ICLR 2018. [arXiv:1802.05957](https://arxiv.org/abs/1802.05957)
- Yoshida & Miyato (2017). Spectral Norm Regularization for Improving Generalizability. [arXiv:1705.10941](https://arxiv.org/abs/1705.10941)
- Johansson et al. (2022). Exact Spectral Norm Regularization for Neural Networks. [arXiv:2206.13581](https://arxiv.org/abs/2206.13581)

### Jacobian Regularization

- Hoffman, Roberts & Yaida (2020). Robust Learning with Jacobian Regularization. ICLR 2020. [arXiv:1908.02729](https://arxiv.org/abs/1908.02729). Code: [github.com/facebookresearch/jacobian_regularizer](https://github.com/facebookresearch/jacobian_regularizer)
- Sokolić et al. (2017). Robust Large Margin Deep Neural Networks. IEEE Trans. Signal Processing 65(16).

### Low-Rank Training for Transformers

- Arora et al. (2024). Investigating Low-Rank Training in Transformer Language Models. [arXiv:2407.09835](https://arxiv.org/abs/2407.09835)
- Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

### Low-Rank Structure in Transformers

- Dong et al. (2021). Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth. ICML 2021.
- Bhojanapalli et al. (2020). Low-Rank Bottleneck in Multi-Head Attention Models. ICML 2020.
- Zhai et al. (2023). Stabilizing Transformer Training by Preventing Attention Entropy Collapse. ICLR 2023.

### Trace Estimation

- Hutchinson (1989). A Stochastic Estimator of the Trace of the Influence Matrix. Communications in Statistics.
- Meyer et al. (2021). Hutch++: Optimal Stochastic Trace Estimation. [arxiv.org/abs/2010.09649](https://arxiv.org/abs/2010.09649)

### Weight Decay and Implicit Rank

- Galanti et al. (2022). On the Implicit Bias of Adam. [arXiv:2210.14415](https://arxiv.org/abs/2210.14415)
- "Weight Decay Induces Low-Rank Attention Layers." OpenReview: oDeqjIM9Sk.

### JAX Implementations

- dm-haiku spectral norm: [github.com/google-deepmind/dm-haiku](https://github.com/google-deepmind/dm-haiku/blob/main/haiku/_src/spectral_norm.py)
- traceax (Hutchinson in JAX): [github.com/mjo22/traceax](https://github.com/mjo22/traceax)
- JAX autodiff cookbook: [docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)
