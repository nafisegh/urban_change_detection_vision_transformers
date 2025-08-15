#!/usr/bin/env python3
# train_vit_change.py
import os, json, glob, math, random
from pathlib import Path
import numpy as np
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# 1) Dataset & normalization
# ----------------------------
class ChangeNPZ(Dataset):
    """
    Reads .npz patches: x -> (H,W,C) in [0,1], y -> (H,W) mask (0/1).
    Normalizes using stats.json if present; otherwise computes quick stats.
    """
    def __init__(self, root, split='train'):
        self.root = Path(root)
        self.files = sorted((self.root / 'patches' / split).glob('*.npz'))
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz files under {self.root/'patches'/split}")

        # Load stats if available; else compute from a small sample
        stats_path = self.root / 'stats.json'
        if stats_path.exists():
            meta = json.load(open(stats_path))
            self.mean = torch.tensor(meta['mean']).view(-1,1,1)
            self.std  = torch.tensor(meta['std']).view(-1,1,1)
            self.channels = meta.get('input_channels', len(meta['mean']))
        else:
            # compute from up to 200 patches
            sample = self.files[:min(200, len(self.files))]
            sums = None; sums2 = None; count = 0
            for f in sample:
                z = np.load(f)
                x = z['x']            # (H,W,C)
                x = np.transpose(x, (2,0,1))  # (C,H,W)
                if sums is None:
                    C = x.shape[0]
                    sums  = np.zeros(C, dtype=np.float64)
                    sums2 = np.zeros(C, dtype=np.float64)
                X = x.reshape(x.shape[0], -1)
                sums  += X.sum(axis=1)
                sums2 += (X**2).sum(axis=1)
                count += X.shape[1]
            mean = sums / count
            var  = sums2 / count - mean**2
            std  = np.sqrt(np.maximum(var, 1e-12))
            self.mean = torch.tensor(mean).view(-1,1,1)
            self.std  = torch.tensor(std).view(-1,1,1)
            self.channels = self.mean.shape[0]

        # cache channel count for sanity
        z0 = np.load(self.files[0])
        self.H, self.W, C = z0['x'].shape
        if C != self.channels:
            # if stats.json channels differ, trust actual file channels
            self.channels = C
            # broadcast mean/std if needed
            if self.mean.numel() != C:
                self.mean = self.mean.flatten()
                self.std  = self.std.flatten()
                if self.mean.numel() == 1:
                    self.mean = self.mean.repeat(C)
                    self.std  = self.std.repeat(C)
                self.mean = self.mean.view(-1,1,1)
                self.std  = self.std.view(-1,1,1)

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        x = z['x']                      # (H,W,C)
        y = z['y']                      # (H,W)
        x = np.transpose(x, (2,0,1))    # (C,H,W)
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).float().unsqueeze(0)  # (1,H,W)
        # normalize
        x = (x - self.mean) / (self.std + 1e-6)
        return x, y


# ----------------------------
# 2) Vision Transformer pieces
# ----------------------------
class PatchEmbed(nn.Module):
    """
    Convert image into a grid of patch tokens with a Conv2d:
    kernel_size = stride = patch_size.
    """
    def __init__(self, in_ch, dim=256, patch=16):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.patch = patch
        self.dim = dim

    def forward(self, x):
        # x: (B,C,H,W)
        x = self.proj(x)                # (B,dim,H/patch,W/patch)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, dim), where N=H*W
        return tokens, (H, W)


class TransformerBlock(nn.Module):
    """
    One encoder block: LayerNorm -> Multihead Self-Attention -> MLP (feed-forward).
    """
    def __init__(self, dim=256, heads=4, mlp_ratio=4.0, p_drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=p_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, int(dim*mlp_ratio)),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(int(dim*mlp_ratio), dim),
        )

    def forward(self, x):
        # x: (B,N,dim)
        z = self.norm1(x)
        x = x + self.attn(z, z, z)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViTChange(nn.Module):
    """
    A tiny ViT encoder + lightweight decoder for binary change masks.
    - Input: (B, C_in, H, W)
    - Output: (B, 1, H, W) logits
    """
    def __init__(self, in_ch=6, patch=16, dim=256, depth=4, heads=4, p_drop=0.1):
        super().__init__()
        self.embed = PatchEmbed(in_ch=in_ch, dim=dim, patch=patch)
        self.pos   = None  # will initialize lazily to match N (token count)
        self.blocks = nn.ModuleList([TransformerBlock(dim=dim, heads=heads, mlp_ratio=4.0, p_drop=p_drop)
                                     for _ in range(depth)])
        # Simple decoder: reshape tokens to (B,dim,h,w) and upsample to (H,W)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 128, kernel_size=4, stride=2, padding=1),  # x2
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # x2
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)                                    # logits
        )
        self.dim = dim
        self.patch = patch

    def forward(self, x):
        B, C, H, W = x.shape
        tokens, (h, w) = self.embed(x)           # tokens: (B, N, dim) with N=h*w

        # Learnable positional embeddings (1,N,dim)
        if (self.pos is None) or (self.pos.shape[1] != tokens.shape[1]):
            self.pos = nn.Parameter(torch.zeros(1, tokens.shape[1], self.dim, device=x.device))
            nn.init.trunc_normal_(self.pos, std=0.02)

        z = tokens + self.pos
        for blk in self.blocks:
            z = blk(z)

        z = z.transpose(1, 2).reshape(B, self.dim, h, w)  # (B,dim,h,w)
        y = self.decoder(z)                               # (B,1,h*4,w*4) if 2 transposed layers
        # Make sure size matches input H,W (e.g., if patch/upsample factors differ)
        y = F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)
        return y


# ----------------------------
# 3) Training / validation
# ----------------------------
def f1_score_from_logits(logits, target, thr=0.5, eps=1e-6):
    # logits: (B,1,H,W), target: (B,1,H,W)
    pred = (torch.sigmoid(logits) > thr).float()
    tp = (pred * target).sum(dim=[1,2,3])
    fp = (pred * (1 - target)).sum(dim=[1,2,3])
    fn = ((1 - pred) * target).sum(dim=[1,2,3])
    f1 = (2*tp) / (2*tp + fp + fn + eps)
    return f1.mean().item()

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    losses = []
    f1s = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        losses.append(loss.item())
        f1s.append(f1_score_from_logits(logits, yb))
    return float(np.mean(losses)), float(np.mean(f1s))


# ----------------------------
# 4) Main
# ----------------------------
def main():
    # ==== Configure these paths ====
    DATA_ROOT = "/Users/nafisehghasemiansorboni/urban_change_detection_vision_transformers"   # folder that contains patches/train and patches/val
    BATCH_SIZE = 8
    EPOCHS = 5
    PATCH_SIZE = 256              # just for reference; model is patch=16 inside
    MODEL_PATCH = 16              # ViT patch size
    DIM = 256
    DEPTH = 4
    HEADS = 4
    LR = 1e-3
    WEIGHT_DECAY = 1e-4

    # Datasets
    train_ds = ChangeNPZ(DATA_ROOT, 'train')
    val_ds   = ChangeNPZ(DATA_ROOT, 'val')

    # Infer in_ch from dataset
    in_ch = train_ds.mean.shape[0]
    print(f"Channels in: {in_ch} | train patches: {len(train_ds)} | val patches: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TinyViTChange(in_ch=in_ch, patch=MODEL_PATCH, dim=DIM, depth=DEPTH, heads=HEADS).to(device)

    # Loss: binary segmentation
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_f1 = 0.0
    for ep in range(1, EPOCHS+1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_f1 = validate(model, val_loader, criterion, device)
        print(f"Epoch {ep:02d}: train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  val_f1={va_f1:.3f}")

        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({'model': model.state_dict(),
                        'in_ch': in_ch,
                        'patch': MODEL_PATCH,
                        'dim': DIM, 'depth': DEPTH, 'heads': HEADS},
                       'vit_change_best.pt')
            print(f"  ✓ Saved checkpoint (best F1={best_f1:.3f})")

if __name__ == "__main__":
    main()
