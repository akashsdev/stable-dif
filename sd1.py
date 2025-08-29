# Full minimal Stable Diffusion-like pipeline in PyTorch
# - VAE: RGB 512x512 -> latent (4, 64, 64)
# - UNet: predicts noise epsilon given z_t, timestep t, and text conditioning
# - Text encoder: small Transformer producing (batch, T, d_text)
# - Shapes are annotated throughout

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from typing import Tuple

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Utilities: time embedding, normalization
# ----------------------------
def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int):
    """
    timesteps: (batch,) long tensor
    returns: (batch, dim) float tensor
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=timesteps.device) / half)
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros(len(timesteps), 1, device=timesteps.device)], dim=-1)
    return emb  # (batch, dim)

# Small GroupNorm wrapper used in many places
def get_norm(channels):
    return nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True)

# ----------------------------
# VAE (simple) - Encoder and Decoder
# ----------------------------
class SimpleVAEEncoder(nn.Module):
    """
    Input: (B, 3, 512, 512)
    Output: latent z0 (B, 4, 64, 64)
    We'll not implement reparam (mu/logvar) sampling to keep it simple;
    but I'll include mu/logvar output in case you want to make it probabilistic.
    """
    def __init__(self, latent_channels=4):
        super().__init__()
        # downsample x8 -> 512 -> 64
        # Basic conv stack with stride=2 reductions
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1)   # -> (B,64,256,256)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1) # -> (B,128,128,128)
        self.conv3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)# -> (B,256,64,64)
        # final mapping to latent channels (we output mu and logvar optionally)
        self.conv_mu = nn.Conv2d(256, latent_channels, 3, padding=1)     # -> (B,4,64,64)
        self.conv_logvar = nn.Conv2d(256, latent_channels, 3, padding=1) # -> (B,4,64,64)
        self.act = nn.SiLU()
        self.norm1 = get_norm(64)
        self.norm2 = get_norm(128)
        self.norm3 = get_norm(256)

    def forward(self, x):
        # x: (B, 3, 512, 512)
        x = self.act(self.norm1(self.conv1(x)))   # -> (B,64,256,256)
        x = self.act(self.norm2(self.conv2(x)))   # -> (B,128,128,128)
        x = self.act(self.norm3(self.conv3(x)))   # -> (B,256,64,64)
        mu = self.conv_mu(x)       # (B,4,64,64)
        logvar = self.conv_logvar(x)  # (B,4,64,64)
        return mu, logvar

class SimpleVAEDecoder(nn.Module):
    """
    Input: latent z (B,4,64,64)
    Output: reconstructed RGB (B,3,512,512)
    We'll mirror the encoder with upsampling.
    """
    def __init__(self, latent_channels=4):
        super().__init__()
        self.conv1 = nn.Conv2d(latent_channels, 256, 3, padding=1)  # -> (B,256,64,64)
        self.conv_up1 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1) # -> (B,128,128,128)
        self.conv_up2 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)  # -> (B,64,256,256)
        self.conv_up3 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)   # -> (B,32,512,512)
        self.conv_out = nn.Conv2d(32, 3, 3, padding=1)  # -> (B,3,512,512)
        self.norm1 = get_norm(256)
        self.norm2 = get_norm(128)
        self.norm3 = get_norm(64)
        self.act = nn.SiLU()

    def forward(self, z):
        # z: (B,4,64,64)
        x = self.act(self.norm1(self.conv1(z)))  # (B,256,64,64)
        x = self.act(self.norm2(self.conv_up1(x))) # (B,128,128,128)
        x = self.act(self.norm3(self.conv_up2(x))) # (B,64,256,256)
        x = self.act(self.conv_up3(x))             # (B,32,512,512)
        out = self.conv_out(x)                     # (B,3,512,512)
        return out

# Simple reparameterization helper (if using mu/logvar)
def reparameterize(mu, logvar):
    # mu/logvar shapes: (B, C, H, W)
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# ----------------------------
# Small text encoder (toy) -> produces token embeddings
# ----------------------------
class TinyTextEncoder(nn.Module):
    """
    A tiny Transformer-based text encoder to produce contextual token embeddings.
    Input: token ids (B, T) -> embeddings (B, T, d_text)
    For real use, replace with CLIP text encoder.
    """
    def __init__(self, vocab_size=10000, d_text=768, n_layers=4, n_heads=8, max_len=77):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_text)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_text, nhead=n_heads, dim_feedforward=2048, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_emb = nn.Parameter(torch.randn(max_len, d_text))
        self.d_text = d_text
        self.max_len = max_len

    def forward(self, token_ids):
        # token_ids: (B, T)
        B, T = token_ids.shape
        assert T <= self.max_len
        x = self.token_emb(token_ids) + self.pos_emb[:T].unsqueeze(0)  # (B, T, d_text)
        # TransformerEncoder expects (T, B, d)
        x = self.transformer(x.permute(1,0,2)).permute(1,0,2)  # -> (B, T, d_text)
        return x  # (B, T, d_text)

# ----------------------------
# Attention modules used in UNet
# ----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads=8):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, q, k, v, mask=None):
        # q: (B, Nq, dim)
        # k: (B, Nk, dim)
        # v: (B, Nk, dim)
        B, Nq, _ = q.shape
        Nk = k.shape[1]
        # linear projections
        q = self.to_q(q).view(B, Nq, self.n_heads, self.head_dim).transpose(1,2)  # (B, heads, Nq, head_dim)
        k = self.to_k(k).view(B, Nk, self.n_heads, self.head_dim).transpose(1,2)  # (B, heads, Nk, head_dim)
        v = self.to_v(v).view(B, Nk, self.n_heads, self.head_dim).transpose(1,2)  # (B, heads, Nk, head_dim)
        # dot product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, heads, Nq, Nk)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)  # (B, heads, Nq, Nk)
        out = torch.matmul(attn, v)  # (B, heads, Nq, head_dim)
        out = out.transpose(1,2).reshape(B, Nq, self.n_heads * self.head_dim)  # (B, Nq, dim)
        return self.to_out(out)

# ----------------------------
# Residual Block used in UNet
# ----------------------------
class ResBlock(nn.Module):
    """
    A residual block that also accepts a timestep embedding to modulate features.
    Input: (B, C, H, W)
    Output: (B, C_out, H, W)
    """
    def __init__(self, in_channels, out_channels, time_emb_dim=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_mlp = None
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_channels)
            )
        self.norm1 = get_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = get_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # if number channels change, use 1x1 conv for skip
        self.nin_shortcut = (in_channels != out_channels)
        if self.nin_shortcut:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

        self.activation = nn.SiLU()

    def forward(self, x, t_emb=None):
        h = self.conv1(self.activation(self.norm1(x)))
        if self.time_mlp is not None and t_emb is not None:
            # t_emb: (B, time_emb_dim) -> (B, out_channels) -> unsqueeze to add
            temb = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
            h = h + temb
        h = self.conv2(self.activation(self.norm2(h)))
        if self.nin_shortcut:
            x = self.shortcut(x)
        return x + h

# ----------------------------
# Cross-Attention Block for UNet (image tokens Q, text tokens K/V)
# ----------------------------
class CrossAttentionBlock(nn.Module):
    """
    Input: image feature map (B, C, H, W) -> we flatten to tokens and do cross-attention with text tokens.
    """
    def __init__(self, channels, d_text, n_heads=8):
        super().__init__()
        self.channels = channels
        self.d_model = channels  # we use channels as model dim for simplicity
        self.norm = get_norm(channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(d_text, channels)
        self.to_v = nn.Linear(d_text, channels)
        self.mha = MultiHeadAttention(channels, n_heads=n_heads)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x, text_emb):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        N = H * W
        # flatten spatial -> tokens
        x_in = x
        x = self.norm(x)  # (B, C, H, W)
        x = x.view(B, C, N).permute(0, 2, 1)  # -> (B, N, C)
        # project Q from image tokens
        Q = self.to_q(x)  # (B, N, C)
        # text_emb: (B, T, d_text) -> project to K,V
        K = self.to_k(text_emb)  # (B, T, C)
        V = self.to_v(text_emb)  # (B, T, C)
        # Multi-Head attention: Q (B,N,C) attends to K/V (B,T,C)
        out = self.mha(Q, K, V)  # (B, N, C)
        out = self.proj_out(out)  # (B, N, C)
        out = out.permute(0, 2, 1).view(B, C, H, W)  # (B, C, H, W)
        return x_in + out  # residual connection

# ----------------------------
# Self-Attention block (optional) for UNet bottleneck or feature maps
# ----------------------------
class SelfAttentionBlock(nn.Module):
    def __init__(self, channels, n_heads=8):
        super().__init__()
        self.norm = get_norm(channels)
        self.mha = MultiHeadAttention(channels, n_heads=n_heads)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x_in = x
        x = self.norm(x)
        x = x.view(B, C, N).permute(0, 2, 1)  # (B, N, C)
        out = self.mha(x, x, x)  # self-attention
        out = self.proj_out(out)
        out = out.permute(0, 2, 1).view(B, C, H, W)
        return x_in + out

# ----------------------------
# The full UNet (small, but complete)
# ----------------------------
class SmallUNet(nn.Module):
    """
    A U-Net with:
    - input latent (B, 4, 64, 64)
    - several ResBlocks down, mid, and up
    - cross-attention at certain resolutions
    - outputs predicted noise shape (B, 4, 64, 64)
    """
    def __init__(self, latent_channels=4, base_channels=128, time_emb_dim=256, text_dim=768):
        super().__init__()
        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim*2),
            nn.SiLU(),
            nn.Linear(time_emb_dim*2, time_emb_dim)
        )
        # input conv to base channels
        self.input_conv = nn.Conv2d(latent_channels, base_channels, 3, padding=1)  # (B, base, 64,64)

        # Encoder blocks (downsample)
        # We'll make 3 down levels: 64->32->16 (then bottleneck)
        self.enc1 = nn.ModuleList([ResBlock(base_channels, base_channels, time_emb_dim),
                                   ResBlock(base_channels, base_channels, time_emb_dim)])
        self.down1 = nn.Conv2d(base_channels, base_channels*2, 3, stride=2, padding=1)  # 64->32

        self.enc2 = nn.ModuleList([ResBlock(base_channels*2, base_channels*2, time_emb_dim),
                                   ResBlock(base_channels*2, base_channels*2, time_emb_dim)])
        self.down2 = nn.Conv2d(base_channels*2, base_channels*4, 3, stride=2, padding=1)  # 32->16

        self.enc3 = nn.ModuleList([ResBlock(base_channels*4, base_channels*4, time_emb_dim),
                                   ResBlock(base_channels*4, base_channels*4, time_emb_dim)])

        # Bottleneck
        self.mid_res1 = ResBlock(base_channels*4, base_channels*4, time_emb_dim)
        self.mid_attn = CrossAttentionBlock(base_channels*4, d_text=text_dim, n_heads=8)
        self.mid_res2 = ResBlock(base_channels*4, base_channels*4, time_emb_dim)

        # Decoder (upsample)
        self.up1 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 4, stride=2, padding=1) # 16 -> 32
        self.dec2 = nn.ModuleList([ResBlock(base_channels*4, base_channels*2, time_emb_dim),
                                   ResBlock(base_channels*2, base_channels*2, time_emb_dim)])
        self.up2 = nn.ConvTranspose2d(base_channels*2, base_channels, 4, stride=2, padding=1)   # 32 -> 64
        self.dec1 = nn.ModuleList([ResBlock(base_channels*2, base_channels, time_emb_dim),
                                   ResBlock(base_channels, base_channels, time_emb_dim)])

        # Final conv to predict noise with same channels as latent
        self.final_conv = nn.Sequential(
            get_norm(base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, latent_channels, 3, padding=1)
        )

        # Cross-attention blocks at decoder levels (optional add)
        self.cross_attn2 = CrossAttentionBlock(base_channels*2, d_text=text_dim, n_heads=8)  # at 32x32 features
        self.cross_attn1 = CrossAttentionBlock(base_channels, d_text=text_dim, n_heads=8)  # at 64x64 features

        # shapes summary:
        # input z_t: (B, 4, 64, 64)
        # after input_conv: (B, base_channels, 64, 64)

    def forward(self, z_t, timesteps, text_emb):
        """
        z_t: (B, 4, 64, 64)
        timesteps: (B,) long tensor
        text_emb: (B, T, d_text)
        returns: predicted noise eps_hat: (B, 4, 64, 64)
        """
        B = z_t.shape[0]
        # time embedding
        t_emb_raw = sinusoidal_timestep_embedding(timesteps, dim=self.time_mlp[0].in_features)  # (B, time_emb_dim)
        t_emb = self.time_mlp(t_emb_raw)  # (B, time_emb_dim)

        # Input conv
        x = self.input_conv(z_t)  # (B, base, 64, 64)

        # --- Encoder level 1 (64x64) ---
        for block in self.enc1:
            x = block(x, t_emb)  # (B, base, 64,64)
        skip1 = x  # for U-Net skip connection -> (B, base, 64,64)
        x = self.down1(x)  # (B, base*2, 32,32)

        # --- Encoder level 2 (32x32) ---
        for block in self.enc2:
            x = block(x, t_emb)  # (B, base*2, 32,32)
        # cross-attn optionally at encoder
        x = self.cross_attn2(x, text_emb)  # (B, base*2, 32,32)
        skip2 = x  # (B, base*2, 32,32)
        x = self.down2(x)  # (B, base*4, 16,16)

        # --- Encoder level 3 (16x16) ---
        for block in self.enc3:
            x = block(x, t_emb)  # (B, base*4, 16,16)

        # --- Bottleneck ---
        x = self.mid_res1(x, t_emb)  # (B, base*4, 16,16)
        x = self.mid_attn(x, text_emb)  # cross-attn w/ text at 16x16 -> (B, base*4, 16,16)
        x = self.mid_res2(x, t_emb)  # (B, base*4, 16,16)

        # --- Decoder ---
        x = self.up1(x)  # (B, base*2, 32,32)
        # concat skip2 (enc 32x32) -> channels double
        x = torch.cat([x, skip2], dim=1)  # (B, base*4, 32,32)
        for block in self.dec2:
            x = block(x, t_emb)  # (B, base*2, 32,32)
        # cross attention at 32x32
        x = self.cross_attn2(x, text_emb)  # (B, base*2, 32,32)

        x = self.up2(x)  # (B, base, 64,64)
        # concat skip1
        x = torch.cat([x, skip1], dim=1)  # (B, base*2, 64,64)
        for block in self.dec1:
            x = block(x, t_emb)  # (B, base, 64,64)
        # cross-attention at 64x64
        x = self.cross_attn1(x, text_emb)  # (B, base, 64,64)

        eps_hat = self.final_conv(x)  # (B, 4, 64,64) predicted noise
        return eps_hat

# ----------------------------
# Diffusion noise schedule utilities
# ----------------------------
def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

class DiffusionSchedule:
    def __init__(self, timesteps=1000, device=device):
        self.timesteps = timesteps
        betas = linear_beta_schedule(timesteps).to(device)  # (T,)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)  # \bar{alpha}_t
        self.register = {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
            "alphas_prev": torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]])
        }
        # small helper lambdas
    def betas(self): return self.register["betas"]
    def alphas(self): return self.register["alphas"]
    def alphas_cumprod(self): return self.register["alphas_cumprod"]
    def sqrt_alphas_cumprod(self): return self.register["sqrt_alphas_cumprod"]
    def sqrt_one_minus_alphas_cumprod(self): return self.register["sqrt_one_minus_alphas_cumprod"]

# Helper to sample z_t from z_0
def q_sample(z0, t, schedule: DiffusionSchedule, noise=None):
    """
    z0: (B, C, H, W)
    t: (B,) long tensor timesteps in [0..T-1]
    returns: z_t = sqrt(alpha_bar_t) * z0 + sqrt(1-alpha_bar_t) * eps
    shapes preserved
    """
    if noise is None:
        noise = torch.randn_like(z0)
    # gather scalars per batch element
    sqrt_alpha_cumprod = schedule.sqrt_alphas_cumprod()[t].view(-1, 1, 1, 1)
    sqrt_one_minus = schedule.sqrt_one_minus_alphas_cumprod()[t].view(-1, 1, 1, 1)
    return sqrt_alpha_cumprod * z0 + sqrt_one_minus * noise, noise

# ----------------------------
# Training loss (epsilon prediction)
# ----------------------------
def diffusion_loss(vae, unet, text_encoder, x0_images, token_ids, schedule: DiffusionSchedule):
    """
    one training step loss on a batch
    x0_images: (B,3,512,512)
    token_ids: (B,T)
    """
    B = x0_images.shape[0]
    # 1) VAE encode x0 -> z0
    mu, logvar = vae.encoder(x0_images)  # mu/logvar: (B,4,64,64)
    # we can sample z0 or use mu; stable diffusion uses deterministic encoder in many variants
    z0 = mu  # (B,4,64,64)
    # 2) sample random timesteps
    t = torch.randint(0, schedule.timesteps, (B,), device=x0_images.device).long()  # (B,)
    # 3) sample noise and produce z_t
    zt, eps = q_sample(z0, t, schedule)
    # 4) text embeddings
    text_emb = text_encoder(token_ids)  # (B, T, d_text)
    # 5) UNet predicts eps_hat
    eps_hat = unet(zt, t, text_emb)  # (B, 4, 64, 64)
    # 6) loss MSE between eps and eps_hat
    loss = F.mse_loss(eps_hat, eps)
    return loss

# ----------------------------
# Inference sampling (simplified DDPM sampling)
# ----------------------------
@torch.no_grad()
def sample_from_model(vae, unet, text_encoder, token_ids, schedule: DiffusionSchedule, steps=None):
    """
    token_ids: (B, T)
    returns: generated images (B, 3, 512, 512)
    We'll run ancestral DDPM sampling for steps == schedule.timesteps or a shorter number.
    """
    B = token_ids.shape[0]
    text_emb = text_encoder(token_ids)  # (B, T, d_text)
    T = schedule.timesteps
    steps = steps or T

    # start from gaussian noise in latent space
    z = torch.randn(B, 4, 64, 64, device=device)  # z_T ~ N(0,I)

    # we will use the discrete reverse step formulation (DDPM)
    betas = schedule.betas()
    alphas = schedule.alphas()
    alphas_cumprod = schedule.alphas_cumprod()

    for t_idx in reversed(range(T)):
        t = torch.full((B,), t_idx, device=device, dtype=torch.long)
        eps_hat = unet(z, t, text_emb)  # predict noise -> (B,4,64,64)
        beta_t = betas[t_idx]
        alpha_t = alphas[t_idx]
        alpha_cum_t = alphas_cumprod[t_idx]

        # compute posterior mean mu_theta
        # formula: mu = 1/sqrt(alpha_t) * (z_t - beta_t / sqrt(1 - alpha_bar_t) * eps_hat)
        coef1 = 1.0 / math.sqrt(alpha_t.item())
        coef2 = (beta_t.item() / math.sqrt(1.0 - alpha_cum_t.item()))
        mu = coef1 * (z - coef2 * eps_hat)

        if t_idx > 0:
            # sample z_{t-1} ~ N(mu, sigma_t^2 I) with sigma_t^2 = beta_t (simple choice)
            sigma = math.sqrt(beta_t.item())
            z = mu + sigma * torch.randn_like(z)
        else:
            z = mu  # final step
    # decode latent z -> image
    x_gen = vae.decoder(z)  # (B,3,512,512)
    return x_gen

# ----------------------------
# Put it all together: model wrappers
# ----------------------------
class ToyStableDiffusion:
    def __init__(self, device=device):
        self.device = device
        self.vae = type("VAEPair", (), {})()
        self.vae.encoder = SimpleVAEEncoder(latent_channels=4).to(device)
        self.vae.decoder = SimpleVAEDecoder(latent_channels=4).to(device)
        self.text_encoder = TinyTextEncoder(vocab_size=5000, d_text=768, n_layers=4, n_heads=8, max_len=77).to(device)
        self.unet = SmallUNet(latent_channels=4, base_channels=128, time_emb_dim=256, text_dim=768).to(device)
        self.schedule = DiffusionSchedule(timesteps=1000, device=device)

    def parameters(self):
        return list(self.vae.encoder.parameters()) + list(self.vae.decoder.parameters()) + \
               list(self.text_encoder.parameters()) + list(self.unet.parameters())

# ----------------------------
# Example usage: single training step pseudocode
# ----------------------------
if __name__ == "__main__":
    model = ToyStableDiffusion(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # toy batch (random) just to check shapes
    B = 2
    x_images = torch.randn(B, 3, 512, 512, device=device)
    # toy token ids (B, T)
    T_len = 16
    token_ids = torch.randint(0, 5000, (B, T_len), device=device)

    # one training step
    optimizer.zero_grad()
    loss = diffusion_loss(model.vae, model.unet, model.text_encoder, x_images, token_ids, model.schedule)
    print("Loss shape scalar:", loss.item())
    loss.backward()
    optimizer.step()

    # sample
    with torch.no_grad():
        out_images = sample_from_model(model.vae, model.unet, model.text_encoder, token_ids, model.schedule, steps=1000)
    print("Generated images shape:", out_images.shape)  # (B,3,512,512)

