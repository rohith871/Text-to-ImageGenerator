import copy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102

from src.task1_dataset import FLOWERS102_CLASSES

# Documented 10-class subset from Oxford-102 Flowers for CGAN conditioning
DEFAULT_FLOWER_CLASSES: List[str] = [
    "pink primrose",
    "sunflower",
    "rose",
    "lotus",
    "water lily",
    "daffodil",
    "snapdragon",
    "columbine",
    "passion flower",
    "hibiscus",
]


class FilteredFlowersDataset(Dataset):
    """Wraps a Flowers102 split and remaps selected class IDs to contiguous [0, K-1]."""

    def __init__(
        self,
        base_dataset: Flowers102,
        selected_label_ids: Sequence[int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.selected_label_ids = list(selected_label_ids)
        self.id_to_local = {orig_id: idx for idx, orig_id in enumerate(self.selected_label_ids)}
        self.transform = transform

        raw_labels = getattr(base_dataset, "_labels", None)
        if raw_labels is not None:
            self.indices = [i for i, lbl in enumerate(raw_labels) if int(lbl) in self.id_to_local]
        else:
            self.indices = [
                i for i in range(len(base_dataset)) if int(base_dataset[i][1]) in self.id_to_local
            ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, orig_label = self.base_dataset[self.indices[idx]]
        img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        local_label = self.id_to_local[int(orig_label)]
        return img, torch.tensor(local_label, dtype=torch.long)


def resolve_flower_class_ids(class_names: Sequence[str]) -> List[int]:
    """Map flower class names to official Oxford-102 Flowers 0-based indices."""
    name_to_id = {name.lower(): idx for idx, name in enumerate(FLOWERS102_CLASSES)}
    resolved: List[int] = []
    for name in class_names:
        key = name.strip().lower()
        if key not in name_to_id:
            raise ValueError(f"Unknown Flowers102 class '{name}'. Check FLOWERS102_CLASSES.")
        resolved.append(name_to_id[key])
    return resolved


def load_flowers_cgan_loader(
    data_root: str = "data/flowers102",
    class_names: Sequence[str] = DEFAULT_FLOWER_CLASSES,
    img_size: int = 64,
    batch_size: int = 32,
    include_test: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, List[int], List[str], int]:
    """Load real Oxford-102 Flowers RGB samples for the selected classes."""
    root_path = Path(data_root)
    root_path.mkdir(parents=True, exist_ok=True)

    orig_ids = resolve_flower_class_ids(class_names)
    clean_names = [FLOWERS102_CLASSES[i].replace("?", "").strip() for i in orig_ids]

    tfm = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    splits = ["train", "val", "test"] if include_test else ["train", "val"]
    subsets = [
        FilteredFlowersDataset(
            Flowers102(root=str(root_path), split=split, download=True),
            selected_label_ids=orig_ids,
            transform=tfm,
        )
        for split in splits
    ]

    combined = ConcatDataset(subsets)
    if len(combined) == 0:
        raise RuntimeError("Filtered Flowers102 subset has 0 samples.")

    loader = DataLoader(
        combined,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=len(combined) >= batch_size,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, orig_ids, clean_names, len(combined)


class FlowerConditionalGenerator(nn.Module):
    """CGAN Generator using Upsample+Conv2d for 64x64 RGB flowers without checkerboard griding."""

    def __init__(
        self,
        z_dim: int = 100,
        num_classes: int = 10,
        emb_dim: int = 32,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.label_emb = nn.Embedding(num_classes, emb_dim)
        in_dim = z_dim + emb_dim

        self.fc = nn.Sequential(
            nn.Linear(in_dim, base_ch * 8 * 4 * 4, bias=False),
            nn.BatchNorm1d(base_ch * 8 * 4 * 4),
            nn.ReLU(True),
        )

        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn(nn.Conv2d(base_ch * 8, base_ch * 4, 3, 1, 1, bias=False)),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn(nn.Conv2d(base_ch * 4, base_ch * 2, 3, 1, 1, bias=False)),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn(nn.Conv2d(base_ch * 2, base_ch, 3, 1, 1, bias=False)),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn(nn.Conv2d(base_ch, 3, 3, 1, 1, bias=False)),
            nn.Tanh(),
        )
        self.base_ch = base_ch

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c_emb = self.label_emb(labels)
        h = self.fc(torch.cat([z, c_emb], dim=1)).view(-1, self.base_ch * 8, 4, 4)
        return self.net(h)


class FlowerConditionalDiscriminator(nn.Module):
    """CGAN Discriminator with spectral norm and spatial label conditioning for RGB flowers."""

    def __init__(
        self,
        num_classes: int = 10,
        img_size: int = 64,
        base_ch: int = 64,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.label_map = nn.Sequential(
            nn.Embedding(num_classes, img_size * img_size),
            nn.Unflatten(1, (1, img_size, img_size)),
        )

        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(4, base_ch, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 4, base_ch * 8, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 8, 1, 4, 1, 0)),
        )

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_map(labels)
        x = torch.cat([img, cond], dim=1)
        return self.net(x).view(-1)


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        if b_ema.dtype.is_floating_point:
            b_ema.data.mul_(decay).add_(b.data, alpha=1.0 - decay)
        else:
            b_ema.data.copy_(b.data)


def generate_flowers_by_class(
    generator: FlowerConditionalGenerator,
    class_idx: int,
    num_samples: int = 4,
    z_dim: int = 100,
    seed: int = 123,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate RGB flower images [0, 1] for a local subset class index."""
    dev = device or next(generator.parameters()).device
    g_cpu = torch.Generator().manual_seed(seed)
    z = torch.randn(num_samples, z_dim, generator=g_cpu).to(dev)
    labels = torch.full((num_samples,), class_idx, dtype=torch.long, device=dev)

    generator.eval()
    with torch.inference_mode():
        imgs = generator(z, labels).cpu()
    return (imgs + 1.0) * 0.5


def plot_flower_cgan_results(
    d_losses: List[float],
    g_losses: List[float],
    generator: FlowerConditionalGenerator,
    class_names: List[str],
    z_dim: int,
    device: torch.device,
    save_path: str = "outputs/task3_cgan_flowers_results.png",
) -> str:
    """Save loss curves and a grid of generated Oxford-102 Flowers per class."""
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    fig = plt.figure(figsize=(14, max(6.5, num_classes * 1.15)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.25)

    ax_loss = fig.add_subplot(gs[0, 0])
    epochs = range(1, len(d_losses) + 1)
    ax_loss.plot(epochs, d_losses, label="Discriminator Loss")
    ax_loss.plot(epochs, g_losses, label="Generator Loss")
    ax_loss.set_title("Flowers102 CGAN Loss per Epoch (Upsample+EMA)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCEWithLogits Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    sub_gs = gs[0, 1].subgridspec(num_classes, 4, hspace=0.22, wspace=0.08)
    for r_idx, name in enumerate(class_names):
        imgs = generate_flowers_by_class(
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
        f"Task 3: CGAN on Oxford-102 Flowers Subset ({num_classes} Classes, 64x64 RGB, EMA)",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task3(
    data_root: str = "data/flowers102",
    class_names: Sequence[str] = DEFAULT_FLOWER_CLASSES,
    img_size: int = 64,
    epochs: int = 80,
    batch_size: int = 32,
    z_dim: int = 100,
    lr_g: float = 2e-4,
    lr_d: float = 2e-4,
    ema_decay: float = 0.999,
    include_test: bool = True,
    save_path: str = "outputs/task3_cgan_flowers_results.png",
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
    gen = FlowerConditionalGenerator(z_dim=z_dim, num_classes=num_classes).to(device)
    ema_gen = copy.deepcopy(gen).to(device).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = FlowerConditionalDiscriminator(num_classes=num_classes, img_size=img_size).to(device)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.5, 0.999))

    d_losses: List[float] = []
    g_losses: List[float] = []

    for _ in range(epochs):
        gen.train()
        disc.train()
        d_sum, g_sum, steps = 0.0, 0.0, 0

        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)
            bsz = real_imgs.size(0)

            real_targets = torch.full((bsz,), 0.9, device=device)
            fake_targets = torch.zeros(bsz, device=device)

            opt_d.zero_grad(set_to_none=True)
            real_logits = disc(real_imgs, labels)
            loss_real = criterion(real_logits, real_targets)

            z = torch.randn(bsz, z_dim, device=device)
            fake_imgs = gen(z, labels).detach()
            fake_logits = disc(fake_imgs, labels)
            loss_fake = criterion(fake_logits, fake_targets)

            loss_d = 0.5 * (loss_real + loss_fake)
            loss_d.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bsz, z_dim, device=device)
            gen_imgs = gen(z, labels)
            gen_logits = disc(gen_imgs, labels)
            loss_g = criterion(gen_logits, torch.ones(bsz, device=device))
            loss_g.backward()
            opt_g.step()

            _update_ema(ema_gen, gen, decay=ema_decay)

            d_sum += loss_d.item()
            g_sum += loss_g.item()
            steps += 1

        d_losses.append(d_sum / max(steps, 1))
        g_losses.append(g_sum / max(steps, 1))

    chart_path = plot_flower_cgan_results(
        d_losses=d_losses,
        g_losses=g_losses,
        generator=ema_gen,
        class_names=clean_names,
        z_dim=z_dim,
        device=device,
        save_path=save_path,
    )

    print("=== TASK 3: CGAN ON OXFORD-102 FLOWERS SUBSET (UPSAMPLE + EMA) ===")
    print(f"Device            : {device} | Splits used: {'train+val+test' if include_test else 'train+val'}")
    print(f"Subset classes    : {list(zip(orig_ids, clean_names))}")
    print(f"Total real images : {total_samples} (resized to {img_size}x{img_size} RGB)")
    print(f"Final D / G Loss  : {d_losses[-1]:.4f} / {g_losses[-1]:.4f}")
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
        "chart_path": chart_path,
    }
