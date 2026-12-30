import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from src.task2_embeddings import TransformerTextEncoder
from src.task3_cgan import (
    DEFAULT_FLOWER_CLASSES,
    generate_flowers_by_class,
    load_flowers_cgan_loader,
)
from src.task4_attn_gan import generate_attn_flowers_by_class


def build_text_prompts(class_names: Sequence[str]) -> List[str]:
    """Create canonical text prompts matching Task 1/Task 2 formatting."""
    return [
        f"A {name.replace('?', '').strip()} flower, botanical photograph in natural daylight, crisp petal detail."
        for name in class_names
    ]


def encode_condition_embeddings(
    class_names: Sequence[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: Optional[torch.device] = None,
    encoder: Optional[TransformerTextEncoder] = None,
) -> Dict[str, object]:
    """Run Task 2 text preprocessing + Transformer encoding for the target flower prompts."""
    prompts = build_text_prompts(class_names)
    enc = encoder or TransformerTextEncoder(
        model_name=model_name,
        device=str(device) if device is not None else None,
    )
    encoded = enc.encode(prompts, normalize=True)
    embeddings = encoded["embeddings"]
    if device is not None and isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.to(device)
    return {
        "prompts": prompts,
        "cleaned_texts": encoded["cleaned_texts"],
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "embeddings": embeddings,
        "model_name": model_name,
        "encoder": enc,
    }


def match_prompt_to_class(
    user_prompt: str,
    class_names: Sequence[str],
    class_embeddings: torch.Tensor,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: Optional[torch.device] = None,
    encoder: Optional[TransformerTextEncoder] = None,
) -> Tuple[int, str, float]:
    """Route a free-form text prompt to the closest flower class using cosine similarity."""
    target_device = device or (
        class_embeddings.device if isinstance(class_embeddings, torch.Tensor) else torch.device("cpu")
    )
    enc = encoder or TransformerTextEncoder(
        model_name=model_name,
        device=str(target_device),
    )
    query_emb = enc.encode([user_prompt], normalize=True)["embeddings"].to(target_device)
    class_emb = F.normalize(class_embeddings.to(target_device), dim=-1)
    sims = (query_emb @ class_emb.T).squeeze(0)
    best_idx = int(torch.argmax(sims).item())
    return best_idx, class_names[best_idx], float(sims[best_idx].item())


class FeatureExtractor(nn.Module):
    """VRAM-light Inception-V3 pool3 feature extractor with offline spatial-color fallback."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.enabled = True
        self.fallback_reason: Optional[str] = None
        try:
            weights = models.Inception_V3_Weights.DEFAULT
            net = models.inception_v3(weights=weights, aux_logits=True)
            net.fc = nn.Identity()
            self.net = net.to(device).eval()
            self.preprocess = transforms.Compose([
                transforms.Resize((299, 299), antialias=True),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        except Exception as exc:
            self.enabled = False
            self.fallback_reason = str(exc)
            self.net = None
            self.preprocess = None

    @torch.inference_mode()
    def extract(self, imgs_01: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        feats: List[torch.Tensor] = []
        for i in range(0, imgs_01.size(0), batch_size):
            batch = imgs_01[i : i + batch_size].to(self.device)
            if self.enabled and self.net is not None:
                x = self.preprocess(batch)
                out = self.net(x)
                if isinstance(out, tuple):
                    out = out[0]
                feats.append(out.detach().cpu())
            else:
                pooled = F.adaptive_avg_pool2d(batch, (4, 4)).flatten(1)
                feats.append(pooled.detach().cpu())
        return torch.cat(feats, dim=0)


def frechet_distance(real_feats: torch.Tensor, fake_feats: torch.Tensor) -> float:
    """Compute Fréchet distance between real and generated feature distributions."""
    mu1 = real_feats.mean(dim=0).numpy().astype(np.float64)
    mu2 = fake_feats.mean(dim=0).numpy().astype(np.float64)

    cov1 = np.cov(real_feats.numpy().astype(np.float64), rowvar=False)
    cov2 = np.cov(fake_feats.numpy().astype(np.float64), rowvar=False)

    eps = 1e-6
    cov1 += np.eye(cov1.shape[0]) * eps
    cov2 += np.eye(cov2.shape[0]) * eps

    diff = mu1 - mu2
    eigvals, eigvecs = np.linalg.eigh(cov1)
    eigvals = np.clip(eigvals, 0.0, None)
    sqrt_cov1 = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T

    prod = sqrt_cov1 @ cov2 @ sqrt_cov1
    prod_vals = np.linalg.eigvalsh(0.5 * (prod + prod.T))
    covmean_trace = float(np.sum(np.sqrt(np.clip(prod_vals, 0.0, None))))

    fd = float(diff @ diff + np.trace(cov1) + np.trace(cov2) - 2.0 * covmean_trace)
    return max(fd, 0.0)


def collect_real_samples(
    data_root: str,
    class_names: Sequence[str],
    img_size: int,
    include_test: bool,
    max_per_class: int = 80,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    loader, _, clean_names, _ = load_flowers_cgan_loader(
        data_root=data_root,
        class_names=class_names,
        img_size=img_size,
        batch_size=64,
        include_test=include_test,
    )
    per_class: Dict[int, List[torch.Tensor]] = {i: [] for i in range(len(clean_names))}
    for imgs, labels in loader:
        imgs_01 = (imgs + 1.0) * 0.5
        for img, lbl in zip(imgs_01, labels.tolist()):
            if len(per_class[lbl]) < max_per_class:
                per_class[lbl].append(img)

    all_imgs, all_labels = [], []
    for lbl, items in per_class.items():
        if items:
            stacked = torch.stack(items, dim=0)
            all_imgs.append(stacked)
            all_labels.append(torch.full((stacked.size(0),), lbl, dtype=torch.long))
    return torch.cat(all_imgs, dim=0), torch.cat(all_labels, dim=0), clean_names


def sample_generator_bank(
    gen_fn,
    generator: nn.Module,
    num_classes: int,
    samples_per_class: int,
    z_dim: int,
    device: torch.device,
    base_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    imgs_list, lbl_list = [], []
    for c in range(num_classes):
        imgs = gen_fn(
            generator,
            class_idx=c,
            num_samples=samples_per_class,
            z_dim=z_dim,
            seed=base_seed + c * 31,
            device=device,
        )
        imgs_list.append(imgs)
        lbl_list.append(torch.full((samples_per_class,), c, dtype=torch.long))
    return torch.cat(imgs_list, dim=0), torch.cat(lbl_list, dim=0)


def mean_class_cosine(
    real_feats: torch.Tensor,
    real_labels: torch.Tensor,
    fake_feats: torch.Tensor,
    fake_labels: torch.Tensor,
    num_classes: int,
) -> float:
    sims: List[float] = []
    for c in range(num_classes):
        r_c = real_feats[real_labels == c]
        f_c = fake_feats[fake_labels == c]
        if r_c.numel() == 0 or f_c.numel() == 0:
            continue
        r_mean = F.normalize(r_c.mean(dim=0, keepdim=True), dim=-1)
        f_mean = F.normalize(f_c.mean(dim=0, keepdim=True), dim=-1)
        sims.append(float((r_mean * f_mean).sum().item()))
    return float(np.mean(sims)) if sims else 0.0


def generate_from_text_prompt(
    user_prompt: str,
    task4_outputs: Dict,
    text_bundle: Dict[str, object],
    num_samples: int = 4,
    z_dim: int = 100,
    seed: int = 42,
    save_path: str = "outputs/task5_text_to_gan_demo.png",
) -> Dict:
    """End-to-end Task 5 demo: raw text -> Task 2 embedding -> nearest class -> Task 4 Attn-GAN image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = task4_outputs["class_names"]
    class_embeddings = text_bundle["embeddings"]

    best_idx, best_class, sim_score = match_prompt_to_class(
        user_prompt=user_prompt,
        class_names=class_names,
        class_embeddings=class_embeddings,
        model_name=str(text_bundle["model_name"]),
        device=device,
        encoder=text_bundle.get("encoder"),  # type: ignore[arg-type]
    )

    gen = task4_outputs["generator"].to(device)
    imgs = generate_attn_flowers_by_class(
        gen,
        class_idx=best_idx,
        num_samples=num_samples,
        z_dim=z_dim,
        seed=seed,
        device=device,
    )

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 2.8, 3.2))
    if num_samples == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(imgs[i].permute(1, 2, 0).numpy().clip(0.0, 1.0))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f'Prompt: "{user_prompt}" -> {best_class} (cos={sim_score:.3f})',
        fontsize=10,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "prompt": user_prompt,
        "matched_class_idx": best_idx,
        "matched_class_name": best_class,
        "cosine_similarity": sim_score,
        "images": imgs,
        "demo_path": str(out_file),
    }


def plot_task5_comparison(
    metrics: Dict,
    task3_gen: nn.Module,
    task4_gen: nn.Module,
    class_names: List[str],
    z_dim: int,
    device: torch.device,
    save_path: str = "outputs/task5_gan_comparison.png",
) -> str:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    fig = plt.figure(figsize=(16.5, max(7.0, num_classes * 1.15)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.8], wspace=0.28)

    metric_gs = gs[0, 0].subgridspec(2, 1, hspace=0.4)
    ax_fd = fig.add_subplot(metric_gs[0, 0])
    ax_cos = fig.add_subplot(metric_gs[1, 0])

    models_lbl = ["Task 3 (CGAN)", "Task 4 (Attn-EMA)"]
    fd_vals = [metrics["task3"]["fd"], metrics["task4"]["fd"]]
    cos_vals = [metrics["task3"]["class_cosine"], metrics["task4"]["class_cosine"]]
    colors = ["#1f77b4", "#ff7f0e"]

    bars_fd = ax_fd.bar(models_lbl, fd_vals, color=colors, width=0.55)
    ax_fd.set_title("FD (lower = better)")
    ax_fd.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars_fd, fd_vals):
        ax_fd.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    bars_cos = ax_cos.bar(models_lbl, cos_vals, color=colors, width=0.55)
    ax_cos.set_title("Class CosSim (higher = better)")
    ax_cos.set_ylim(0.0, 1.0)
    ax_cos.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars_cos, cos_vals):
        ax_cos.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    sub_gs = gs[0, 1].subgridspec(num_classes, 4, hspace=0.25, wspace=0.08)
    for r_idx, name in enumerate(class_names):
        t3_imgs = generate_flowers_by_class(task3_gen, r_idx, num_samples=2, z_dim=z_dim, seed=500 + r_idx, device=device)
        t4_imgs = generate_attn_flowers_by_class(task4_gen, r_idx, num_samples=2, z_dim=z_dim, seed=500 + r_idx, device=device)
        pair = [t3_imgs[0], t3_imgs[1], t4_imgs[0], t4_imgs[1]]
        col_tags = ["T3-1", "T3-2", "T4-1", "T4-2"]
        for c_idx, img in enumerate(pair):
            ax = fig.add_subplot(sub_gs[r_idx, c_idx])
            ax.imshow(img.permute(1, 2, 0).numpy().clip(0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_tags[c_idx], fontsize=8, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(name, fontsize=9, fontweight="bold", rotation=0, labelpad=58, va="center")

    fig.suptitle("Task 5: End-to-End Text-Embedding + Task 3 vs. Task 4 Evaluation", fontsize=13, fontweight="bold")
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task5(
    task3_outputs: Dict,
    task4_outputs: Dict,
    demo_prompt: str = "A bright yellow sunflower in natural garden sunlight",
    data_root: str = "data/flowers102",
    class_names: Sequence[str] = DEFAULT_FLOWER_CLASSES,
    img_size: int = 64,
    z_dim: int = 100,
    samples_per_class: int = 40,
    max_real_per_class: int = 80,
    include_test: bool = True,
    save_path: str = "outputs/task5_gan_comparison.png",
    demo_save_path: str = "outputs/task5_text_to_gan_demo.png",
    metrics_json_path: str = "outputs/task5_metrics.json",
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_imgs, real_labels, clean_names = collect_real_samples(
        data_root=data_root,
        class_names=class_names,
        img_size=img_size,
        include_test=include_test,
        max_per_class=max_real_per_class,
    )
    num_classes = len(clean_names)

    text_bundle = encode_condition_embeddings(class_names=clean_names, device=device)

    t3_gen = task3_outputs["generator"].to(device)
    t4_gen = task4_outputs["generator"].to(device)

    t3_imgs, t3_labels = sample_generator_bank(
        generate_flowers_by_class, t3_gen, num_classes, samples_per_class, z_dim, device, base_seed=700
    )
    t4_imgs, t4_labels = sample_generator_bank(
        generate_attn_flowers_by_class, t4_gen, num_classes, samples_per_class, z_dim, device, base_seed=700
    )

    extractor = FeatureExtractor(device)
    if not extractor.enabled:
        print(f"[WARN] Inception_V3 fallback active ({extractor.fallback_reason})")

    real_feats = extractor.extract(real_imgs)
    t3_feats = extractor.extract(t3_imgs)
    t4_feats = extractor.extract(t4_imgs)

    metrics = {
        "feature_backend": "inception_v3_pool3" if extractor.enabled else "fallback_spatial_color",
        "num_classes": num_classes,
        "class_names": clean_names,
        "text_encoder": str(text_bundle["model_name"]),
        "text_embedding_shape": list(text_bundle["embeddings"].shape),
        "task3": {
            "fd": frechet_distance(real_feats, t3_feats),
            "class_cosine": mean_class_cosine(real_feats, real_labels, t3_feats, t3_labels, num_classes),
            "final_d_loss": float(task3_outputs["d_losses"][-1]),
            "final_g_loss": float(task3_outputs["g_losses"][-1]),
        },
        "task4": {
            "fd": frechet_distance(real_feats, t4_feats),
            "class_cosine": mean_class_cosine(real_feats, real_labels, t4_feats, t4_labels, num_classes),
            "final_d_loss": float(task4_outputs["d_losses"][-1]),
            "final_g_loss": float(task4_outputs["g_losses"][-1]),
            "final_gamma_g": float(task4_outputs["gamma_g"][-1]),
            "final_gamma_d": float(task4_outputs["gamma_d"][-1]),
        },
    }

    metrics_file = Path(metrics_json_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    chart_path = plot_task5_comparison(
        metrics=metrics,
        task3_gen=t3_gen,
        task4_gen=t4_gen,
        class_names=clean_names,
        z_dim=z_dim,
        device=device,
        save_path=save_path,
    )

    demo = generate_from_text_prompt(
        user_prompt=demo_prompt,
        task4_outputs=task4_outputs,
        text_bundle=text_bundle,
        num_samples=4,
        z_dim=z_dim,
        seed=42,
        save_path=demo_save_path,
    )

    print("=== TASK 5: END-TO-END PIPELINE & GAN EVALUATION ===")
    print(f"Text encoder      : {metrics['text_encoder']} | shape={tuple(metrics['text_embedding_shape'])}")
    print(f"Prompt demo       : '{demo['prompt']}' -> {demo['matched_class_name']} (cos={demo['cosine_similarity']:.4f})")
    print(f"Feature backend   : {metrics['feature_backend']} | Real N={len(real_imgs)} | Fake/model={len(t3_imgs)}")
    print(f"Task 3 FD / Cos   : {metrics['task3']['fd']:.2f} / {metrics['task3']['class_cosine']:.4f}")
    print(f"Task 4 FD / Cos   : {metrics['task4']['fd']:.2f} / {metrics['task4']['class_cosine']:.4f}")
    print(f"Saved metrics     : {metrics_file}")
    print(f"Saved comparison  : {chart_path}")
    print(f"Saved prompt demo : {demo['demo_path']}")

    return {
        "metrics": metrics,
        "text_bundle": text_bundle,
        "demo": demo,
        "chart_path": chart_path,
        "metrics_json_path": str(metrics_file),
    }
