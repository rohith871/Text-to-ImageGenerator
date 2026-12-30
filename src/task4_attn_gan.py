import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from src.task3_cgan import DEFAULT_FLOWER_CLASSES, load_flowers_cgan_loader


def diff_augment(x: torch.Tensor, policy: str = "color,translation,cutout") -> torch.Tensor:
    """Differentiable augmentation for small-dataset GAN training (expects x in [-1, 1])."""
    if not policy:
        return x
    policies = [p.strip() for p in policy.split(",") if p.strip()]
    out = x
    for p in policies:
        if p == "color":
            out = _aug_brightness(out)
            out = _aug_contrast(out)
            out = _aug_saturation(out)
        elif p == "translation":
            out = _aug_translation(out, ratio=0.125)
        elif p == "cutout":
            out = _aug_cutout(out, ratio=0.35)
    return out


def _aug_brightness(x: torch.Tensor) -> torch.Tensor:
    factor = torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) - 0.5
    return torch.clamp(x + factor * 0.4, -1.0, 1.0)


def _aug_contrast(x: torch.Tensor) -> torch.Tensor:
    factor = torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) + 0.5
    mean = x.mean(dim=(2, 3), keepdim=True)
    return torch.clamp((x - mean) * factor + mean, -1.0, 1.0)


def _aug_saturation(x: torch.Tensor) -> torch.Tensor:
    factor = torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0
    mean = x.mean(dim=1, keepdim=True)
    return torch.clamp((x - mean) * factor + mean, -1.0, 1.0)


def _aug_translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:
    h, w = x.size(2), x.size(3)
    shift_y = int(h * ratio + 0.5)
    shift_x = int(w * ratio + 0.5)
    if shift_x == 0 and shift_y == 0:
        return x

    bsz = x.size(0)
    tx = torch.randint(-shift_x, shift_x + 1, size=(bsz, 1, 1), device=x.device)
    ty = torch.randint(-shift_y, shift_y + 1, size=(bsz, 1, 1), device=x.device)

    grid_b, grid_y, grid_x = torch.meshgrid(
        torch.arange(bsz, dtype=torch.long, device=x.device),
        torch.arange(h, dtype=torch.long, device=x.device),
        torch.arange(w, dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_y = torch.clamp(grid_y + ty + 1, 0, h + 1)
    grid_x = torch.clamp(grid_x + tx + 1, 0, w + 1)

    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0], mode="replicate")
    return (
        x_pad.permute(0, 2, 3, 1)
        .contiguous()[grid_b, grid_y, grid_x]
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def _aug_cutout(x: torch.Tensor, ratio: float = 0.35) -> torch.Tensor:
    h, w = x.size(2), x.size(3)
    cut_h = int(h * ratio + 0.5)
    cut_w = int(w * ratio + 0.5)
    if cut_h <= 0 or cut_w <= 0:
        return x

    bsz = x.size(0)
    off_y = torch.randint(0, h + (1 - cut_h % 2), size=(bsz, 1, 1), device=x.device)
    off_x = torch.randint(0, w + (1 - cut_w % 2), size=(bsz, 1, 1), device=x.device)

    grid_b, grid_y, grid_x = torch.meshgrid(
        torch.arange(bsz, dtype=torch.long, device=x.device),
        torch.arange(cut_h, dtype=torch.long, device=x.device),
        torch.arange(cut_w, dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_y = torch.clamp(grid_y + off_y - cut_h // 2, min=0, max=h - 1)
    grid_x = torch.clamp(grid_x + off_x - cut_w // 2, min=0, max=w - 1)

    mask = torch.ones((bsz, h, w), dtype=x.dtype, device=x.device)
    mask[grid_b, grid_y, grid_x] = 0.0
    return x * mask.unsqueeze(1)


class SelfAttention2d(nn.Module):
    """SAGAN-style non-local self-attention with learnable zero-init gamma."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(channels // 8, 1)
        self.query = spectral_norm(nn.Conv2d(channels, mid, kernel_size=1, bias=False))
        self.key = spectral_norm(nn.Conv2d(channels, mid, kernel_size=1, bias=False))
        self.value = spectral_norm(nn.Conv2d(channels, channels, kernel_size=1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        q = self.query(x).view(b, -1, n).permute(0, 2, 1)
        k = self.key(x).view(b, -1, n)
        attn = F.softmax(torch.bmm(q, k), dim=-1)

        v = self.value(x).view(b, c, n)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return x + self.gamma * out


class AttnCondGenerator(nn.Module):
    """Self-attention conditional generator matching saved Upsample+Conv2d checkpoint keys."""

    def __init__(
        self,
        z_dim: int = 100,
        emb_dim: int = 32,
        num_classes: int = 10,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.base_ch = base_ch

        self.label_emb = nn.Embedding(num_classes, emb_dim)
        in_dim = z_dim + emb_dim

        self.fc = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, base_ch * 8 * 4 * 4, bias=False)),
            nn.BatchNorm1d(base_ch * 8 * 4 * 4),
            nn.ReLU(True),
        )
        self.up1 = self._block(base_ch * 8, base_ch * 4)
        self.up2 = self._block(base_ch * 4, base_ch * 2)
        self.attn = SelfAttention2d(base_ch * 2)
        self.up3 = self._block(base_ch * 2, base_ch)
        self.to_rgb = nn.Sequential(
            spectral_norm(nn.Conv2d(base_ch, 3, kernel_size=3, stride=1, padding=1)),
            nn.Tanh(),
        )

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        h = self.fc(torch.cat([z, emb], dim=1)).view(z.size(0), self.base_ch * 8, 4, 4)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.up2(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.attn(h)
        h = self.up3(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.to_rgb(F.interpolate(h, scale_factor=2, mode="nearest"))


class ConvTransposeAttnCondGenerator(nn.Module):
    """Self-attention conditional generator matching legacy ConvTranspose2d 4x4 checkpoints."""

    def __init__(
        self,
        z_dim: int = 100,
        emb_dim: int = 32,
        num_classes: int = 10,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.base_ch = base_ch

        self.label_emb = nn.Embedding(num_classes, emb_dim)
        in_dim = z_dim + emb_dim

        self.fc = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, base_ch * 8 * 4 * 4, bias=False)),
            nn.BatchNorm1d(base_ch * 8 * 4 * 4),
            nn.ReLU(True),
        )
        self.up1 = self._block(base_ch * 8, base_ch * 4)
        self.up2 = self._block(base_ch * 4, base_ch * 2)
        self.attn = SelfAttention2d(base_ch * 2)
        self.up3 = self._block(base_ch * 2, base_ch)
        self.to_rgb = nn.Sequential(
            spectral_norm(nn.ConvTranspose2d(base_ch, 3, 4, 2, 1)),
            nn.Tanh(),
        )

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            spectral_norm(nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        h = self.fc(torch.cat([z, emb], dim=1)).view(z.size(0), self.base_ch * 8, 4, 4)
        h = self.up1(h)
        h = self.up2(h)
        h = self.attn(h)
        h = self.up3(h)
        return self.to_rgb(h)


def load_attn_generator_from_state_dict(
    state: Dict[str, torch.Tensor],
    z_dim: int = 100,
    emb_dim: int = 32,
    num_classes: int = 10,
    base_ch: int = 64,
    device: Union[torch.device, str] = "cpu",
) -> Tuple[nn.Module, str]:
    """Instantiate the matching Attn-GAN generator architecture and load checkpoint weights."""
    cleaned = {k.removeprefix("module."): v for k, v in state.items()}
    up1_w = cleaned.get("up1.0.weight_orig")
    is_conv_transpose = (
        isinstance(up1_w, torch.Tensor) and up1_w.ndim == 4 and up1_w.shape[-2:] == (4, 4)
    )

    model: nn.Module = (
        ConvTransposeAttnCondGenerator(
            z_dim=z_dim, emb_dim=emb_dim, num_classes=num_classes, base_ch=base_ch
        )
        if is_conv_transpose
        else AttnCondGenerator(
            z_dim=z_dim, emb_dim=emb_dim, num_classes=num_classes, base_ch=base_ch
        )
    ).to(device)

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    arch = "ConvTranspose2d-4x4" if is_conv_transpose else "Upsample+Conv2d-3x3"
    info = f"{arch} (missing={len(missing)}, unexpected={len(unexpected)})"
    return model.eval(), info


class AttnProjectionDiscriminator(nn.Module):
    """Self-attention projection discriminator with spectral normalization."""

    def __init__(self, num_classes: int = 10, base_ch: int = 64) -> None:
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(3, base_ch, 4, 2, 1))
        self.conv2 = spectral_norm(nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1, bias=False))
        self.attn = SelfAttention2d(base_ch * 2)
        self.conv3 = spectral_norm(nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(base_ch * 4, base_ch * 8, 4, 2, 1, bias=False))

        feat_dim = base_ch * 8
        self.linear_real = spectral_norm(nn.Linear(feat_dim, 1))
        self.embed = spectral_norm(nn.Embedding(num_classes, feat_dim))

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.conv1(x), 0.2, inplace=True)
        h = F.leaky_relu(self.conv2(h), 0.2, inplace=True)
        h = self.attn(h)
        h = F.leaky_relu(self.conv3(h), 0.2, inplace=True)
        h = F.leaky_relu(self.conv4(h), 0.2, inplace=True)

        phi = h.sum(dim=(2, 3))
        uncond = self.linear_real(phi).squeeze(-1)
        proj = (self.embed(labels) * phi).sum(dim=-1)
        return uncond + proj


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        if b_ema.dtype.is_floating_point:
            b_ema.data.mul_(decay).add_(b.data, alpha=1.0 - decay)
        else:
            b_ema.data.copy_(b.data)


def save_task4_checkpoints(
    ema_generator: nn.Module,
    raw_generator: nn.Module,
    discriminator: Optional[AttnProjectionDiscriminator],
    ckpt_dir: Union[str, Path] = "outputs/task4_attn_gan",
    metadata: Optional[Dict] = None,
) -> Dict[str, str]:
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ema_path = out_dir / "ema_generator.pt"
    raw_path = out_dir / "generator.pt"
    meta_path = out_dir / "checkpoint_meta.json"

    ema_state = {k: v.detach().cpu() for k, v in ema_generator.state_dict().items()}
    raw_state = {k: v.detach().cpu() for k, v in raw_generator.state_dict().items()}

    torch.save(ema_state, ema_path)
    torch.save(raw_state, raw_path)

    saved = {
        "ema_generator": str(ema_path),
        "generator": str(raw_path),
    }

    if discriminator is not None:
        disc_path = out_dir / "discriminator.pt"
        disc_state = {k: v.detach().cpu() for k, v in discriminator.state_dict().items()}
        torch.save(disc_state, disc_path)
        saved["discriminator"] = str(disc_path)

    payload = {
        "z_dim": getattr(ema_generator, "z_dim", 100),
        "emb_dim": getattr(ema_generator, "emb_dim", 32),
        "num_classes": getattr(ema_generator, "num_classes", 10),
        "base_ch": getattr(ema_generator, "base_ch", 64),
        **(metadata or {}),
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    saved["metadata"] = str(meta_path)
    return saved


def generate_attn_flowers_by_class(
    generator: nn.Module,
    class_idx: int,
    num_samples: int = 4,
    z_dim: int = 100,
    seed: int = 123,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    dev = device or next(generator.parameters()).device
    g_cpu = torch.Generator().manual_seed(seed)
    z = torch.randn(num_samples, z_dim, generator=g_cpu).to(dev)
    labels = torch.full((num_samples,), class_idx, dtype=torch.long, device=dev)

    generator.eval()
    with torch.inference_mode():
        imgs = generator(z, labels).cpu()
    return (imgs + 1.0) * 0.5


def plot_task4_results(
    d_losses: List[float],
    g_losses: List[float],
    gamma_g: List[float],
    gamma_d: List[float],
    generator: nn.Module,
    class_names: List[str],
    z_dim: int,
    device: torch.device,
    save_path: str = "outputs/task4_attn_gan_flowers_results.png",
) -> str:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    fig = plt.figure(figsize=(15, max(6.5, num_classes * 1.15)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.45], wspace=0.25, hspace=0.35)

    epochs = range(1, len(d_losses) + 1)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_loss.plot(epochs, d_losses, label="Discriminator Hinge Loss")
    ax_loss.plot(epochs, g_losses, label="Generator Hinge Loss")
    ax_loss.set_title("Task 4: SAGAN + Projection Hinge Loss (Upsample+DiffAug)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_gamma = fig.add_subplot(gs[1, 0])
    ax_gamma.plot(epochs, gamma_g, label="Generator Attn gamma (EMA)")
    ax_gamma.plot(epochs, gamma_d, label="Discriminator Attn gamma")
    ax_gamma.set_title("Self-Attention Gate (gamma) Trajectory")
    ax_gamma.set_xlabel("Epoch")
    ax_gamma.set_ylabel("gamma")
    ax_gamma.legend()
    ax_gamma.grid(True, alpha=0.3)

    sub_gs = gs[:, 1].subgridspec(num_classes, 4, hspace=0.22, wspace=0.08)
    for r_idx, name in enumerate(class_names):
        imgs = generate_attn_flowers_by_class(
            generator, class_idx=r_idx, num_samples=4, z_dim=z_dim, seed=200 + r_idx, device=device
        )
        for c_idx in range(4):
            ax = fig.add_subplot(sub_gs[r_idx, c_idx])
            ax.imshow(imgs[c_idx].permute(1, 2, 0).numpy().clip(0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(name, fontsize=9, fontweight="bold", rotation=0, labelpad=58, va="center")

    fig.suptitle(
        f"Task 4: Self-Attention Projection CGAN ({num_classes} Classes, 64x64 RGB, EMA)",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task4(
    data_root: str = "data/flowers102",
    class_names: Sequence[str] = DEFAULT_FLOWER_CLASSES,
    img_size: int = 64,
    epochs: int = 80,
    batch_size: int = 32,
    z_dim: int = 100,
    lr_g: float = 1e-4,
    lr_d: float = 4e-4,
    ema_decay: float = 0.999,
    diffaug_policy: str = "color,translation,cutout",
    include_test: bool = True,
    save_path: str = "outputs/task4_attn_gan_flowers_results.png",
    ckpt_dir: str = "outputs/task4_attn_gan",
    save_discriminator: bool = False,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, orig_ids, clean_names, total_samples = load_flowers_cgan_loader(
        data_root=data_root,
        class_names=class_names,
        img_size=img_size,
        batch_size=batch_size,
        include_test=include_test,
    )

    num_classes = len(clean_names)
    gen = AttnCondGenerator(z_dim=z_dim, num_classes=num_classes).to(device)
    ema_gen = copy.deepcopy(gen).to(device).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = AttnProjectionDiscriminator(num_classes=num_classes).to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.0, 0.9))

    d_losses, g_losses, gamma_g, gamma_d = [], [], [], []

    for _ in range(epochs):
        gen.train()
        disc.train()
        d_sum, g_sum, steps = 0.0, 0.0, 0

        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)
            bsz = real_imgs.size(0)

            opt_d.zero_grad(set_to_none=True)
            z = torch.randn(bsz, z_dim, device=device)
            fake_imgs = gen(z, labels).detach()
            aug_real = diff_augment(real_imgs, policy=diffaug_policy)
            aug_fake = diff_augment(fake_imgs, policy=diffaug_policy)

            real_scores = disc(aug_real, labels)
            fake_scores = disc(aug_fake, labels)

            loss_d = F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()
            loss_d.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bsz, z_dim, device=device)
            gen_imgs = gen(z, labels)
            aug_gen = diff_augment(gen_imgs, policy=diffaug_policy)
            gen_scores = disc(aug_gen, labels)
            loss_g = -gen_scores.mean()
            loss_g.backward()
            opt_g.step()

            _update_ema(ema_gen, gen, decay=ema_decay)

            d_sum += loss_d.item()
            g_sum += loss_g.item()
            steps += 1

        d_losses.append(d_sum / max(steps, 1))
        g_losses.append(g_sum / max(steps, 1))
        gamma_g.append(ema_gen.attn.gamma.item())
        gamma_d.append(disc.attn.gamma.item())

    saved_ckpts = save_task4_checkpoints(
        ema_generator=ema_gen,
        raw_generator=gen,
        discriminator=disc if save_discriminator else None,
        ckpt_dir=ckpt_dir,
        metadata={
            "class_names": clean_names,
            "orig_class_ids": orig_ids,
            "img_size": img_size,
            "epochs": epochs,
            "ema_decay": ema_decay,
            "final_d_loss": d_losses[-1],
            "final_g_loss": g_losses[-1],
            "final_gamma_g": gamma_g[-1],
            "final_gamma_d": gamma_d[-1],
        },
    )

    chart_path = plot_task4_results(
        d_losses=d_losses,
        g_losses=g_losses,
        gamma_g=gamma_g,
        gamma_d=gamma_d,
        generator=ema_gen,
        class_names=clean_names,
        z_dim=z_dim,
        device=device,
        save_path=save_path,
    )

    print("=== TASK 4: SELF-ATTENTION PROJECTION CGAN (EMA + DIFFAUG) ===")
    print(f"Device            : {device} | Classes: {num_classes} | Samples: {total_samples}")
    print(f"Final D / G Loss  : {d_losses[-1]:.4f} / {g_losses[-1]:.4f}")
    print(f"Final gamma (G/D) : {gamma_g[-1]:.4f} / {gamma_d[-1]:.4f}")
    print(f"Saved EMA ckpt    : {saved_ckpts['ema_generator']}")
    print(f"Saved results plot: {chart_path}")

    return {
        "generator": ema_gen,
        "raw_generator": gen,
        "discriminator": disc,
        "orig_class_ids": orig_ids,
        "class_names": clean_names,
        "total_samples": total_samples,
        "d_losses": d_losses,
        "g_losses": g_losses,
        "gamma_g": gamma_g,
        "gamma_d": gamma_d,
        "chart_path": chart_path,
        "checkpoints": saved_ckpts,
    }
