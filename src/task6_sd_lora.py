from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

from src.task3_cgan import DEFAULT_FLOWER_CLASSES, load_flowers_cgan_loader


def build_class_prompt_map(class_names: Sequence[str]) -> Dict[int, str]:
    """Map local [0, K-1] flower indices to domain prompts for SD LoRA tuning."""
    return {
        idx: f"a botanical close-up photograph of {name.replace('?', '').strip()} flower, crisp petals, natural lighting"
        for idx, name in enumerate(class_names)
    }


def _encode_prompts(
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    prompts: List[str],
    device: torch.device,
) -> torch.Tensor:
    tokens = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        out = text_encoder(tokens.input_ids.to(device))[0]
    return out.detach()


def _enable_vram_slicing(pipe: StableDiffusionPipeline) -> None:
    """Enable attention and VAE slicing across diffusers versions without assuming pipe methods."""
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    vae = getattr(pipe, "vae", None)
    if vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    elif hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()


def plot_task6_grid(
    losses: List[float],
    samples_by_class: Dict[int, List[torch.Tensor]],
    class_names: Sequence[str],
    save_path: str = "outputs/task6_sd_lora_results.png",
) -> str:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    fig = plt.figure(figsize=(15, max(6.5, num_classes * 1.15)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.8], wspace=0.25)

    ax_loss = fig.add_subplot(gs[0, 0])
    ax_loss.plot(range(1, len(losses) + 1), losses, label="UNet LoRA MSE Loss")
    ax_loss.set_title("Task 6: SD v1.5 LoRA Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Noise Prediction Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    sub_gs = gs[0, 1].subgridspec(num_classes, 2, hspace=0.25, wspace=0.08)
    for r_idx, name in enumerate(class_names):
        imgs = samples_by_class.get(r_idx, [])
        for c_idx in range(2):
            ax = fig.add_subplot(sub_gs[r_idx, c_idx])
            if c_idx < len(imgs):
                ax.imshow(imgs[c_idx].permute(1, 2, 0).numpy().clip(0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(name, fontsize=9, fontweight="bold", rotation=0, labelpad=58, va="center")

    fig.suptitle("Task 6: Refined Stable Diffusion v1.5 (LoRA) on Flowers102", fontsize=13, fontweight="bold")
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task6_lora(
    model_id: str = "runwayml/stable-diffusion-v1-5",
    data_root: str = "data/flowers102",
    class_names: Sequence[str] = DEFAULT_FLOWER_CLASSES,
    img_size: int = 256,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    lr: float = 1e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    max_steps_per_epoch: Optional[int] = 120,
    include_test: bool = False,
    output_dir: str = "outputs/task6_sd_lora",
    save_path: str = "outputs/task6_sd_lora_results.png",
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    loader, orig_ids, clean_names, total_samples = load_flowers_cgan_loader(
        data_root=data_root,
        class_names=class_names,
        img_size=img_size,
        batch_size=batch_size,
        include_test=include_test,
    )
    prompt_map = build_class_prompt_map(clean_names)

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device)
    base_unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.eval()
    vae.eval()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(base_unet, lora_cfg)
    unet.train()

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-2,
    )

    epoch_losses: List[float] = []
    for _ in range(epochs):
        loss_sum, steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (imgs, labels) in enumerate(loader):
            if max_steps_per_epoch is not None and step_idx >= max_steps_per_epoch:
                break

            imgs = imgs.to(device=device, dtype=dtype)
            prompts = [prompt_map[int(lbl)] for lbl in labels.tolist()]
            encoder_hidden_states = _encode_prompts(tokenizer, text_encoder, prompts, device)

            with torch.inference_mode():
                latents = vae.encode(imgs).latent_dist.sample() * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.size(0),),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            pred_noise = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

            loss = F.mse_loss(pred_noise.float(), noise.float()) / grad_accum_steps
            loss.backward()

            if (step_idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += loss.item() * grad_accum_steps
            steps += 1

        if steps > 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        epoch_losses.append(loss_sum / max(steps, 1))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / "lora_unet"
    unet.save_pretrained(str(lora_dir))

    # Release training UNet/optimizer VRAM before building the LoRA inference pipeline
    del optimizer, unet, base_unet
    if device.type == "cuda":
        torch.cuda.empty_cache()

    inference_base_unet = UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", torch_dtype=dtype
    ).to(device)
    inference_unet = PeftModel.from_pretrained(inference_base_unet, str(lora_dir)).merge_and_unload()
    inference_unet.eval()

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        unet=inference_unet,
        text_encoder=text_encoder,
        vae=vae,
        tokenizer=tokenizer,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    _enable_vram_slicing(pipe)

    samples_by_class: Dict[int, List[torch.Tensor]] = {}
    for c_idx, prompt in prompt_map.items():
        gen_imgs: List[torch.Tensor] = []
        for s_idx in range(2):
            generator = torch.Generator(device=device).manual_seed(900 + c_idx * 10 + s_idx)
            pil_img = pipe(prompt, num_inference_steps=20, guidance_scale=7.0, generator=generator).images[0]
            tensor_img = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float() / 255.0
            gen_imgs.append(tensor_img)
        samples_by_class[c_idx] = gen_imgs

    del pipe, inference_unet, inference_base_unet, text_encoder, vae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    chart_path = plot_task6_grid(epoch_losses, samples_by_class, clean_names, save_path=save_path)
    print("=== TASK 6: SD v1.5 LoRA REFINEMENT ===")
    print(f"Classes ({len(clean_names)}) : {clean_names} | Samples: {total_samples}")
    print(f"Final LoRA Loss   : {epoch_losses[-1]:.4f}")
    print(f"Saved LoRA dir    : {lora_dir}")
    print(f"Saved sample grid : {chart_path}")

    return {
        "losses": epoch_losses,
        "lora_dir": str(lora_dir),
        "chart_path": chart_path,
        "class_names": clean_names,
        "orig_class_ids": orig_ids,
    }
