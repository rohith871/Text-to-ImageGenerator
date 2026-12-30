import json
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel
from PIL import Image

from src.task2_embeddings import TransformerTextEncoder
from src.task3_cgan import DEFAULT_FLOWER_CLASSES
from src.task4_attn_gan import (
    AttnCondGenerator,
    generate_attn_flowers_by_class,
    load_attn_generator_from_state_dict,
)
from src.task5_evaluation import build_text_prompts

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_DIR = Path("outputs/task6_sd_lora/lora_unet")
TASK4_CKPT = Path("outputs/task4_attn_gan/ema_generator.pt")
TASK4_META = Path("outputs/task4_attn_gan/checkpoint_meta.json")
METRICS_JSON = Path("outputs/task5_metrics.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

_sd_pipe: Optional[StableDiffusionPipeline] = None
_sd_loaded_lora: Optional[bool] = None
_sd_status: str = "Not loaded"
_vae_fp32: Optional[AutoencoderKL] = None

_attn_gen: Optional[nn.Module] = None
_attn_ckpt_note: str = "Not loaded"
_text_enc: Optional[TransformerTextEncoder] = None
_class_embs: Optional[torch.Tensor] = None


def _get_fp32_vae() -> AutoencoderKL:
    global _vae_fp32
    if _vae_fp32 is None:
        vae = AutoencoderKL.from_pretrained(
            MODEL_ID, subfolder="vae", torch_dtype=torch.float32
        ).to(DEVICE)
        vae.eval()
        _vae_fp32 = vae
    return _vae_fp32


def _install_safe_vae_decode(pipe: StableDiffusionPipeline) -> None:
    vae = pipe.vae
    vae_dtype = next(vae.parameters()).dtype
    orig_decode = vae.decode

    def _safe_decode(z: torch.Tensor, return_dict: bool = True, generator: Optional[torch.Generator] = None):
        z_cast = z.to(device=vae.device, dtype=vae_dtype)
        if DEVICE.type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                return orig_decode(z_cast, return_dict=return_dict, generator=generator)
        return orig_decode(z_cast, return_dict=return_dict, generator=generator)

    vae.decode = _safe_decode  # type: ignore[method-assign]


def load_sd_lora_pipeline(use_lora: bool = True) -> str:
    global _sd_pipe, _sd_loaded_lora, _sd_status
    if _sd_pipe is not None and _sd_loaded_lora == use_lora:
        return _sd_status

    if _sd_pipe is not None:
        del _sd_pipe
        _sd_pipe = None
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    vae = _get_fp32_vae()

    if use_lora:
        adapter_cfg = LORA_DIR / "adapter_config.json"
        if not LORA_DIR.exists() or not adapter_cfg.exists():
            raise FileNotFoundError(
                f"LoRA adapter not found at {LORA_DIR}. Uncheck 'Merge Task 6 LoRA adapter' "
                "to run base SD v1.5 or restore the adapter files."
            )
        base_unet = UNet2DConditionModel.from_pretrained(
            MODEL_ID, subfolder="unet", torch_dtype=DTYPE
        ).to(DEVICE)
        merged_unet = PeftModel.from_pretrained(base_unet, str(LORA_DIR)).merge_and_unload().eval()
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            unet=merged_unet,
            vae=vae,
            torch_dtype=DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _sd_loaded_lora = True
        _sd_status = f"Loaded SD v1.5 + Task 6 LoRA ({LORA_DIR}) on {DEVICE} [VAE fp32]"
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            vae=vae,
            torch_dtype=DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _sd_loaded_lora = False
        _sd_status = f"Loaded base SD v1.5 on {DEVICE} [VAE fp32, LoRA OFF]"

    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe = pipe.to(DEVICE)
    _install_safe_vae_decode(pipe)
    _sd_pipe = pipe
    return _sd_status


def _is_degenerate_image(img: Image.Image) -> bool:
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0 or not np.isfinite(arr).all():
        return True
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rg = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1])))
        gb = float(np.mean(np.abs(arr[:, :, 1] - arr[:, :, 2])))
        if rg < 1.0 and gb < 1.0 and float(arr.std()) < 5.0:
            return True
    return False


def generate_task6_sd(
    prompt: str,
    negative_prompt: str,
    resolution: int,
    steps: int,
    guidance: float,
    seed: int,
    use_lora: bool,
) -> Tuple[Optional[Image.Image], str]:
    if not prompt.strip():
        return None, "Enter a prompt first."

    status = load_sd_lora_pipeline(use_lora=use_lora)
    assert _sd_pipe is not None

    seed_int = int(seed)
    actual_seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed_int < 0 else seed_int
    res = int(resolution)

    full_prompt = (
        f"full-frame botanical photograph of an entire {prompt.strip()} plant, "
        f"centered wide shot, petals, stem and leaves, natural daylight, sharp focus"
    )
    default_neg = (
        "cropped, close-up, zoomed in, cut off, out of frame, watermark, "
        "blurry, distorted, low quality"
    )
    neg = f"{negative_prompt.strip()}, {default_neg}" if negative_prompt.strip() else default_neg

    def _run_once(cur_seed: int) -> Image.Image:
        gen = torch.Generator(device=DEVICE).manual_seed(cur_seed)
        with torch.inference_mode():
            return _sd_pipe(
                prompt=full_prompt,
                negative_prompt=neg,
                width=res,
                height=res,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                generator=gen,
            ).images[0]

    img = _run_once(actual_seed)
    retry_note = ""
    if _is_degenerate_image(img):
        alt_seed = (actual_seed + 1) % (2**31 - 1)
        img = _run_once(alt_seed)
        retry_note = f" | auto-retried seed={alt_seed} (collapsed frame detected)"

    return img, f"{status} | {res}x{res} | seed={actual_seed}{retry_note}"


def _read_task4_meta() -> dict:
    meta_path = TASK4_CKPT.parent / "checkpoint_meta.json"
    candidate = meta_path if meta_path.exists() else TASK4_META
    if candidate.exists():
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _ensure_task4_router(
    force_reload: bool = False,
) -> Tuple[nn.Module, TransformerTextEncoder, torch.Tensor, str]:
    global _attn_gen, _attn_ckpt_note, _text_enc, _class_embs
    if _text_enc is None or _class_embs is None:
        enc = TransformerTextEncoder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device=str(DEVICE),
        )
        prompts = build_text_prompts(DEFAULT_FLOWER_CLASSES)
        embs = enc.encode(prompts, normalize=True)["embeddings"].to(DEVICE)
        _text_enc = enc
        _class_embs = embs

    if _attn_gen is None or force_reload:
        meta = _read_task4_meta()
        z_dim = int(meta.get("z_dim", 100))
        emb_dim = int(meta.get("emb_dim", 32))
        num_classes = int(meta.get("num_classes", len(DEFAULT_FLOWER_CLASSES)))
        base_ch = int(meta.get("base_ch", 64))

        if TASK4_CKPT.exists():
            try:
                raw_state = torch.load(TASK4_CKPT, map_location="cpu", weights_only=True)
            except TypeError:
                raw_state = torch.load(TASK4_CKPT, map_location="cpu")

            if isinstance(raw_state, dict):
                state = raw_state.get("ema_state_dict", raw_state.get("state_dict", raw_state))
            else:
                raise ValueError(f"Unexpected checkpoint format at {TASK4_CKPT}: {type(raw_state)}")

            gen, arch_info = load_attn_generator_from_state_dict(
                state=state,
                z_dim=z_dim,
                emb_dim=emb_dim,
                num_classes=num_classes,
                base_ch=base_ch,
                device=DEVICE,
            )
            _attn_gen = gen.eval()
            _attn_ckpt_note = f"Trained Task 4 loaded: {TASK4_CKPT} ({arch_info})"
        else:
            gen = AttnCondGenerator(
                z_dim=z_dim,
                emb_dim=emb_dim,
                num_classes=num_classes,
                base_ch=base_ch,
            ).to(DEVICE)
            _attn_gen = gen.eval()
            _attn_ckpt_note = (
                f"Note: {TASK4_CKPT} not found; using fresh AttnCondGenerator weights "
                "(Task 6 LoRA remains the primary trained checkpoint)."
            )

    return _attn_gen, _text_enc, _class_embs, _attn_ckpt_note


def generate_task4_attn_gan(
    prompt_or_label: str,
    class_override: str,
    seed: int,
    force_reload: bool = False,
) -> Tuple[List[Image.Image], str]:
    gen, enc, class_embs, note = _ensure_task4_router(force_reload=bool(force_reload))
    seed_int = int(seed)
    actual_seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed_int < 0 else seed_int

    if class_override != "Auto-route from prompt":
        class_idx = DEFAULT_FLOWER_CLASSES.index(class_override)
        routing_msg = f"Manual class: {class_override}"
    else:
        query_text = prompt_or_label.strip() or "sunflower"
        q_emb = enc.encode([query_text], normalize=True)["embeddings"].to(DEVICE)
        c_emb = F.normalize(class_embs, dim=-1)
        sims = (q_emb @ c_emb.T).squeeze(0)
        class_idx = int(torch.argmax(sims).item())
        matched_name = DEFAULT_FLOWER_CLASSES[class_idx]
        routing_msg = f"Routed '{query_text}' -> {matched_name} (cos={sims[class_idx].item():.3f})"

    z_dim = int(getattr(gen, "z_dim", 100))
    imgs_01 = generate_attn_flowers_by_class(
        gen,
        class_idx=class_idx,
        num_samples=4,
        z_dim=z_dim,
        seed=actual_seed,
        device=DEVICE,
    )
    pil_imgs = [
        Image.fromarray((t.permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255).astype("uint8"))
        for t in imgs_01
    ]
    return pil_imgs, f"{routing_msg} | seed={actual_seed} | {note}"


def read_metrics_summary() -> str:
    if not METRICS_JSON.exists():
        return "outputs/task5_metrics.json not found."
    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    t3 = data.get("task3", {})
    t4 = data.get("task4", {})
    return (
        f"Task 3 CGAN      — FD: {t3.get('fd', 0.0):.2f}, CosSim: {t3.get('class_cosine', 0.0):.4f}\n"
        f"Task 4 Attn-CGAN — FD: {t4.get('fd', 0.0):.2f}, CosSim: {t4.get('class_cosine', 0.0):.4f}, "
        f"gamma: {t4.get('final_gamma_g', 0.0):.4f} / {t4.get('final_gamma_d', 0.0):.4f}"
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Flowers102 Generative Studio") as demo:
        gr.Markdown("# Flowers102 Generative Studio — Task 6 LoRA & Task 4 Attn-GAN")

        with gr.Tab("Task 6: SD v1.5 + LoRA (Primary)"):
            with gr.Row():
                with gr.Column():
                    sd_prompt = gr.Textbox(label="Prompt", value="red rose")
                    sd_neg = gr.Textbox(label="Negative Prompt", value="blurry, distorted, low quality")
                    use_lora = gr.Checkbox(label="Merge Task 6 LoRA adapter", value=True)
                    sd_res = gr.Radio(choices=[256, 384, 512], value=384, label="Resolution (px, square)")
                    sd_steps = gr.Slider(15, 40, value=25, step=1, label="Steps")
                    sd_cfg = gr.Slider(3.0, 12.0, value=7.5, step=0.5, label="Guidance Scale")
                    sd_seed = gr.Number(value=42, label="Seed (-1 for random)")
                    sd_btn = gr.Button("Generate with Task 6 LoRA", variant="primary")
                with gr.Column():
                    sd_out = gr.Image(type="pil", label="Generated Output (Full Frame)", height=420)
                    sd_status_box = gr.Textbox(label="Status", interactive=False)
            sd_btn.click(
                generate_task6_sd,
                inputs=[sd_prompt, sd_neg, sd_res, sd_steps, sd_cfg, sd_seed, use_lora],
                outputs=[sd_out, sd_status_box],
            )

        with gr.Tab("Task 4: Attn-GAN + MiniLM Router"):
            with gr.Row():
                with gr.Column():
                    t4_prompt = gr.Textbox(
                        label="Text Prompt (routed via all-MiniLM-L6-v2)",
                        value="A bright yellow sunflower in natural garden sunlight",
                    )
                    t4_class = gr.Dropdown(
                        choices=["Auto-route from prompt"] + DEFAULT_FLOWER_CLASSES,
                        value="Auto-route from prompt",
                        label="Class Override",
                    )
                    t4_seed = gr.Number(value=200, label="Seed (-1 for random)")
                    t4_reload = gr.Checkbox(label="Force reload checkpoint from disk", value=False)
                    t4_btn = gr.Button("Generate 64x64 Attn-GAN Samples", variant="primary")
                with gr.Column():
                    t4_gallery = gr.Gallery(
                        label="Task 4 Samples (64x64)",
                        columns=2,
                        height="auto",
                        object_fit="contain",
                    )
                    t4_status_box = gr.Textbox(label="Routing & Checkpoint Status", interactive=False)
            t4_btn.click(
                generate_task4_attn_gan,
                inputs=[t4_prompt, t4_class, t4_seed, t4_reload],
                outputs=[t4_gallery, t4_status_box],
            )

        with gr.Tab("Saved Benchmarks"):
            gr.Textbox(value=read_metrics_summary(), label="Task 5 Metrics", interactive=False, lines=3)
            with gr.Row():
                if Path("outputs/task5_gan_comparison.png").exists():
                    gr.Image(value="outputs/task5_gan_comparison.png", label="Task 5 Comparison", height=360)
                if Path("outputs/task4_attn_gan_flowers_results.png").exists():
                    gr.Image(value="outputs/task4_attn_gan_flowers_results.png", label="Task 4 Attn-GAN Results", height=360)
                if Path("outputs/task6_sd_lora_results.png").exists():
                    gr.Image(value="outputs/task6_sd_lora_results.png", label="Task 6 LoRA Results", height=360)

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(),
        server_name="127.0.0.1",
        server_port=7861,
        show_error=True,
    )
    