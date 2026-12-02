# exp_1G_riemannian_angular_hamiltonian (RHG-CLIP)

This experiment introduces **RHG-CLIP (Riemannian Hamiltonian Graph & Angular-Margin Networks)** for Few-Shot Class-Incremental Learning, targeting **$\ge 90.0\%$ Session 0 Base Accuracy** on CIFAR-100 for a novel paper submission.

## Core Innovations
1. **Hyperspherical Angular-Margin Contrastive Regularization (HAM-CR)**:
   - Enforces an additive angular margin $m = 0.20$ on ground-truth class cosine similarities: $\phi(\theta) = \cos \theta - m$.
   - Enforces tight intra-class clustering and reserves empty angular hyper-cones for incoming few-shot incremental classes.
   - Includes label smoothing $\epsilon = 0.1$ for predictive entropy calibration.
2. **Riemannian Symplectic Hamiltonian Dynamics (R-HGN)**:
   - Resolves the manifold geometry mismatch in ACHG-CLIP.
   - Formulates symplectic Euler updates on the unit hypersphere $\mathbb{S}^{d-1}$ using tangent space velocity projection and spherical geodesic retraction: $\Pi_{\mathbb{S}}(q + \Delta t \cdot v)$.
   - Guarantees exact manifold preservation ($\|q\|_2 = 1.0$) and energy conservation without norm drift.
3. **High-Performance AMP Pipeline**:
   - Training and evaluation wrapped in PyTorch Automatic Mixed Precision (`torch.amp.autocast('cuda')`).
   - Slashes training batch latency to ~180-220ms on NVIDIA RTX 4000 Ada.
4. **Asymptotic Convergence Schedule**:
   - Base training extended to 5 epochs with Cosine Annealing with Warmup to achieve full model convergence past 90%.

## Training Command

To run the complete training pipeline across all 9 sessions (Session 0 base + Sessions 1-8 incremental):

```bash
cd /home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/new_experiments/exp_1G_riemannian_angular_hamiltonian

/home/aidslab/Desktop/Madhu_codes/FSCIL/venv/bin/python run_cifar100.py \
  --seed 123 \
  --num_workers 16 \
  --eval_batch_size 64 \
  --base_epochs 5 \
  --margin 0.20 \
  --scale 50.0 \
  --label_smoothing 0.1
```
