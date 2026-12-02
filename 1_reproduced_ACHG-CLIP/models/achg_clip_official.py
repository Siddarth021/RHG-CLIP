"""
ACHG-CLIP Official Paper Implementation
=======================================
Faithful reproduction of:
"A Few-Shot Class Incremental Learning Method Using Graph Neural Networks"
(Ma et al., IEEE TIP 2026)

Key architectural components:
1. Frozen CLIP ViT-B/16 backbone (openai/clip-vit-base-patch16)
2. Learnable deep prompts G in R^{L x M x d} (L=12 layers, M=2 prompts, d=512)
3. Linear prompt projection: d_text (512) -> d_vision (768)
4. Prompt Graph Construction:
   - 24 prompt nodes (12 layers x 2 prompts)
   - Cosine similarity thresholded at 0.8 to form adjacency A
   - Degree normalization
5. 4-layer GIN (hidden dim 16, GELU activation, learnable epsilon)
6. ACGA (Adversarially Constrained Graph Autoencoder):
   - Latent dimension K = 64
   - Adjacency reconstruction loss (BCE)
   - 2-layer discriminator with Wasserstein adversarial loss vs N(0, I)
7. HGN-EC (Hamiltonian Graph Network with Energy Conservation):
   - Initial state: [X_gin, A_norm @ X_gin] (dim 32)
   - Linear compression to dim 8
   - Generalized coordinates q and momenta p initialized to compressed features
   - GIN-MLP Hamiltonian energy function H(q, p)
   - Symplectic Euler integrator with dt = 0.01
   - Linear restoration to prompt dim 512
   - Energy conservation loss MSE(H(q0, p0), H(q1, p1))
8. Updated prompts q_final (12, 2, 512) injected into CLIP text and vision transformer layers
9. Loss: L_total = L_CE + 0.04 * L_ACGA + 0.04 * L_energy
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer


class GINLayer(nn.Module):
    """
    Graph Isomorphism Network (GIN) Layer:
    h_v^{(k)} = MLP^{(k)} ( (1 + eps^{(k)}) h_v^{(k-1)} + sum_{u in N(v)} h_u^{(k-1)} )
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x: [N, in_dim], adj_norm: [N, N]
        neighbor_sum = torch.mm(adj_norm, x)
        out = (1.0 + self.eps) * x + neighbor_sum
        return self.mlp(out)


class ACGAModule(nn.Module):
    """
    Adversarially Constrained Graph Autoencoder (ACGA):
    - Encodes GIN features into latent space Z in R^{N x K} (K=64)
    - Reconstructs adjacency: A_hat = sigmoid(Z @ Z.T)
    - 2-layer Discriminator distinguishes Z from prior N(0, I)
    """
    def __init__(self, in_dim: int = 16, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.discriminator = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x_gin: torch.Tensor, adj_binary: torch.Tensor):
        # x_gin: [N, in_dim], adj_binary: [N, N]
        z = self.encoder(x_gin)  # [N, K]
        # Reconstruction of adjacency matrix
        adj_hat = torch.sigmoid(torch.mm(z, z.t()))  # [N, N]
        # Reconstruction loss (BCE)
        loss_recon = F.binary_cross_entropy(adj_hat, adj_binary)
        
        # Adversarial regularization: Wasserstein-style
        z_prior = torch.randn_like(z)
        d_real = self.discriminator(z_prior).mean()
        d_fake = self.discriminator(z).mean()
        loss_adv = d_real - d_fake
        
        loss_acga = loss_recon + 0.1 * loss_adv
        return z, loss_acga


class HGNECModule(nn.Module):
    """
    Hamiltonian Graph Network with Energy Conservation (HGN-EC):
    - Initial state: [X_gin, A_norm @ X_gin] (dim: 2 * in_dim = 32)
    - Compress to dimension 8
    - Symplectic Euler integration with dt=0.01
    - Restore to prompt dimension d_model (512)
    - Energy conservation loss
    """
    def __init__(self, in_dim: int = 16, compressed_dim: int = 8, out_dim: int = 512, dt: float = 0.01):
        super().__init__()
        self.dt = dt
        self.compress = nn.Linear(in_dim * 2, compressed_dim)
        
        # Hamiltonian energy network H(q, p)
        self.h_net = nn.Sequential(
            nn.Linear(compressed_dim * 2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        self.restore = nn.Linear(compressed_dim, out_dim)

    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        qp = torch.cat([q, p], dim=-1)
        return self.h_net(qp).sum()

    def forward(self, x_gin: torch.Tensor, adj_norm: torch.Tensor):
        # 1. Initial State Formation: [X, A @ X]
        neighbor_feats = torch.mm(adj_norm, x_gin)
        s0 = torch.cat([x_gin, neighbor_feats], dim=-1)  # [N, 32]
        
        # 2. Feature Compression
        compressed = self.compress(s0)  # [N, 8]
        
        # 3. System Initialization
        q0 = compressed.clone()
        p0 = compressed.clone()
        
        # 4. Hamiltonian Energy & Symplectic Euler Step
        with torch.enable_grad():
            q = q0.clone().requires_grad_(True)
            p = p0.clone().requires_grad_(True)
            h_initial = self.hamiltonian(q, p)
            
            grad_q, = torch.autograd.grad(h_initial, q, create_graph=self.training)
            p1 = p0 - self.dt * grad_q
            
            # dH/dp at (q0, p1)
            p1_var = p1.clone().requires_grad_(True)
            h_mid = self.hamiltonian(q0, p1_var)
            grad_p, = torch.autograd.grad(h_mid, p1_var, create_graph=self.training)
            q1 = q0 + self.dt * grad_p
            
            h_final = self.hamiltonian(q1, p1)
            
            # 5. Energy Conservation Loss
            loss_energy = (h_initial - h_final) ** 2
        
        # 6. State Restoration
        q_restored = self.restore(q1)  # [N, out_dim = 512]
        return q_restored, loss_energy


class PromptTunedTextModel(nn.Module):
    """
    CLIP Text Encoder with Per-Layer Prompt Concatenation
    Matches CPE-CLIP & ACHG-CLIP Section IV.A.1
    """
    def __init__(self, text_model: nn.Module, deep_g: int = 12):
        super().__init__()
        self.model = text_model
        self.deep_g = deep_g
        self.d_model = 512

    def forward(self, text_tokens: torch.Tensor, attn_mask: torch.Tensor, g_prompt: torch.Tensor):
        bs = g_prompt.size(0)
        x = self.model.embeddings.token_embedding(text_tokens)
        g = g_prompt[:, 0]  # [bs, L_g, 512]
        L_g = g.size(1)

        x = torch.cat([x[:, 0:1, :], g, x[:, 1:, :]], dim=1)
        x = x + self.model.embeddings.position_embedding(torch.arange(x.size(1), device=attn_mask.device).unsqueeze(0))
        attn_mask_ = torch.cat([torch.ones(bs, L_g, device=attn_mask.device), attn_mask], dim=-1)

        for i, l in enumerate(self.model.encoder.layers):
            if i > 0 and i < self.deep_g:
                g = g_prompt[:, i]
                x = torch.cat([x[:, 0:1, :], g, x[:, (L_g+1):, :]], dim=1)
                L_g = g.size(1)

            res = x
            x = l.layer_norm1(x)

            q = l.self_attn.q_proj(x) * 0.125
            k = l.self_attn.k_proj(x)
            v = l.self_attn.v_proj(x)

            extended_attn_mask = (attn_mask_.unsqueeze(1).unsqueeze(1) == 0).float()
            extended_attn_mask[extended_attn_mask == 1] = torch.finfo(x.dtype).min

            q = q.view(x.size(0), x.size(1), 8, -1).transpose(1, 2)
            k = k.view(x.size(0), x.size(1), 8, -1).transpose(1, 2)
            v = v.view(x.size(0), x.size(1), 8, -1).transpose(1, 2)
            w = q @ k.transpose(-1, -2)
            
            tgt_len = x.size(1)
            c_mask = torch.triu(torch.full((tgt_len, tgt_len), fill_value=torch.finfo(x.dtype).min, device=attn_mask.device), diagonal=1).unsqueeze(0).unsqueeze(0)
            w = w + c_mask + extended_attn_mask
            w = w.softmax(dim=-1)
            v = (w @ v).transpose(1, 2).contiguous().view(x.size(0), x.size(1), -1)
            x = l.self_attn.out_proj(v)
            x = res + x

            res = x
            x = l.layer_norm2(x)
            x = l.mlp(x)
            x = res + x

        x = self.model.final_layer_norm(x)
        index = text_tokens.argmax(dim=-1) + L_g
        return x[torch.arange(x.size(0)), index]


class PromptTunedVisionModel(nn.Module):
    """
    CLIP Vision Encoder with Per-Layer Prompt Concatenation
    Matches CPE-CLIP & ACHG-CLIP Section IV.A.2
    """
    def __init__(self, vision_model: nn.Module, deep_g: int = 12):
        super().__init__()
        self.model = vision_model
        self.deep_g = deep_g
        self.d_model = 768

    def forward(self, image: torch.Tensor, g_prompt: torch.Tensor):
        x = self.model.embeddings(image)
        g = g_prompt[:, 0]  # [bs, L_g, 768]
        x = torch.cat([x, g], dim=1)
        x = self.model.pre_layrnorm(x)
        L_g = g.size(1)

        for i, l in enumerate(self.model.encoder.layers):
            if i > 0 and i < self.deep_g:
                # Accumulate vision prompt tokens across layers
                prev_g = x[:, -L_g:, :]
                g = torch.cat([prev_g, g_prompt[:, i]], dim=1)
                x = torch.cat([x[:, :-L_g, :], g], dim=1)
                L_g = g.size(1)

            res = x
            x = l.layer_norm1(x)

            q = l.self_attn.q_proj(x) * 0.125
            k = l.self_attn.k_proj(x)
            v = l.self_attn.v_proj(x)

            q = q.view(x.size(0), x.size(1), 12, -1).transpose(1, 2)
            k = k.view(x.size(0), x.size(1), 12, -1).transpose(1, 2)
            v = v.view(x.size(0), x.size(1), 12, -1).transpose(1, 2)
            w = q @ k.transpose(-1, -2)
            w = w.softmax(dim=-1)
            v = (w @ v).transpose(1, 2).contiguous().view(x.size(0), x.size(1), -1)
            x = l.self_attn.out_proj(v)
            x = res + x

            res = x
            x = l.layer_norm2(x)
            x = l.mlp(x)
            x = res + x

        return self.model.post_layernorm(x[:, 0, :])


class ACHGCLIPOfficial(nn.Module):
    """
    Complete ACHG-CLIP Framework:
    - Backbone: ViT-B/16 (frozen)
    - Learnable Prompts: G in R^{12 x 2 x 512}
    - Prompt Projection: Linear(512, 768)
    - GIN: 4 layers, hidden dim 16
    - ACGA: Latent 64, BCE reconstruction + Wasserstein discriminator
    - HGN-EC: Symplectic Euler dt=0.01, Energy conservation loss
    """
    def __init__(self, L_g: int = 2, deep_g: int = 12, adj_thresh: float = 0.8):
        super().__init__()
        self.L_g = L_g
        self.deep_g = deep_g
        self.num_prompt_nodes = deep_g * L_g  # 12 * 2 = 24
        self.adj_thresh = adj_thresh

        # 1. Frozen CLIP Backbone
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
        self.text_model = PromptTunedTextModel(self.clip.text_model, deep_g=deep_g)
        self.vision_model = PromptTunedVisionModel(self.clip.vision_model, deep_g=deep_g)
        self.image_proj = self.clip.visual_projection
        self.text_proj = self.clip.text_projection

        # Freeze CLIP parameters
        self.eval()
        for p in self.clip.parameters():
            p.requires_grad = False

        # 2. Learnable Prompts & Prompt Projection
        self.g_values = nn.Parameter(torch.zeros(deep_g, L_g, 512))
        nn.init.xavier_uniform_(self.g_values.data)
        self.prompt_proj = nn.Linear(512, 768)

        # 3. GIN Subsystem (4 layers, hidden dim 16)
        self.node_proj = nn.Linear(512, 16)
        self.gin_layers = nn.ModuleList([
            GINLayer(16, 16) for _ in range(4)
        ])

        # 4. ACGA Module (latent dim 64)
        self.acga = ACGAModule(in_dim=16, latent_dim=64)

        # 5. HGN-EC Module (Symplectic Euler dt=0.01)
        self.hgn_ec = HGNECModule(in_dim=16, compressed_dim=8, out_dim=512, dt=0.01)

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def build_prompt_graph(self, prompt_nodes: torch.Tensor):
        # prompt_nodes: [24, 512]
        # Cosine similarity
        norm_nodes = F.normalize(prompt_nodes, dim=-1)
        sim = torch.mm(norm_nodes, norm_nodes.t())  # [24, 24]
        
        # Binarize with threshold
        adj_binary = (sim >= self.adj_thresh).float()
        
        # Symmetrize & add self-loops
        adj_sym = torch.max(adj_binary, adj_binary.t())
        adj_sym = adj_sym + torch.eye(adj_sym.size(0), device=adj_sym.device)
        adj_sym = (adj_sym > 0).float()
        
        # Degree normalization: D^{-1/2} A D^{-1/2}
        deg = adj_sym.sum(dim=-1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        d_mat = torch.diag(deg_inv_sqrt)
        adj_norm = torch.mm(torch.mm(d_mat, adj_sym), d_mat)
        
        return adj_binary, adj_norm

    def process_prompts(self):
        """
        Runs GIN -> ACGA -> HGN-EC on the prompt graph to obtain updated prompts
        """
        # Reshape G to [24, 512]
        prompt_nodes = self.g_values.view(self.num_prompt_nodes, 512)
        adj_binary, adj_norm = self.build_prompt_graph(prompt_nodes)

        # GIN Processing (4 layers, hidden dim 16)
        x_gin = self.node_proj(prompt_nodes)  # [24, 16]
        for gin_layer in self.gin_layers:
            x_gin = gin_layer(x_gin, adj_norm)

        # ACGA Branch
        z, loss_acga = self.acga(x_gin, adj_binary)

        # HGN-EC Branch
        q_restored, loss_energy = self.hgn_ec(x_gin, adj_norm)

        # Residual update to prompts
        g_updated = self.g_values + q_restored.view(self.deep_g, self.L_g, 512)
        return g_updated, loss_acga, loss_energy

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._cached_g_updated = None
            self._cached_text_embed = None
        return self

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor, attn_mask: torch.Tensor):
        batch_size = images.shape[0]

        if not self.training and getattr(self, '_cached_g_updated', None) is not None:
            g_updated = self._cached_g_updated
            text_embed = self._cached_text_embed
            loss_acga = torch.tensor(0.0, device=images.device)
            loss_energy = torch.tensor(0.0, device=images.device)
        else:
            # 1. Process prompts through GIN + ACGA + HGN-EC
            g_updated, loss_acga, loss_energy = self.process_prompts()
            # 2. Text Prompts & Encoders
            text_g = g_updated.repeat(text_tokens.size(0), 1, 1, 1)  # [n_classes, 12, 2, 512]
            text_out = self.text_model(text_tokens, attn_mask, text_g)
            text_embed = F.normalize(self.text_proj(text_out), dim=-1)
            if not self.training:
                self._cached_g_updated = g_updated
                self._cached_text_embed = text_embed

        # 3. Vision Prompts & Encoder
        vision_g = self.prompt_proj(g_updated.repeat(batch_size, 1, 1, 1))  # [bs, 12, 2, 768]
        img_out = self.vision_model(images, vision_g)
        img_embed = F.normalize(self.image_proj(img_out), dim=-1)

        # 4. Logits
        logits = 100.0 * torch.mm(img_embed, text_embed.t())

        return logits, loss_acga, loss_energy
