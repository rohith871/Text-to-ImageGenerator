import json
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel
from PIL import Image

from src.task2_embeddings import TransformerTextEncoder
from src.task3_cgan import DEFAULT_FLOWER_CLASSES
from src.task4_attn_gan import AttnCondGenerator, generate_attn_flowers_by_class
from src.task5_evaluation import build_text_prompts

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_DIR = Path("outputs/task6_sd_lora/lora_unet")
TASK4_CKPT = Path("outputs/task4_attn_gan/ema_generator.pt")
METRICS_JSON = Path("outputs/task5_metrics.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

_sd_pipe: Optional[StableDiffusionPipeline] = None
_sd_status: str = "Not loaded"
_attn_gen: Optional[AttnCondGenerator] = None
_text_enc: Optional[TransformerTextEncoder] = None
_class_embs: Optional[torch.Tensor] = None


def load_sd_lora_pipeline(use_lora: bool = True) -> str:
    global _sd_pipe, _sd_status
    if _sd_pipe is not None:
        return _sd_status

    if use_lora and LORA_DIR.exists():
        base_unet = UNet2DConditionModel.from_pretrained(
            MODEL_ID, subfolder="unet", torch_dtype=DTYPE
        ).to(DEVICE)
        unet = PeftModel.from_pretrained(base_unet, str(LORA_DIR)).merge_and_unload().eval()
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            unet=unet,
            torch_dtype=DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _sd_status = f"Loaded SD v1.5 + Task 6 LoRA ({LORA_DIR}) on {DEVICE}"
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _sd_status = f"Loaded base SD v1.5 on {DEVICE} (LoRA folder not found)"

    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    _sd_pipe = pipe.to(DEVICE)
    return _sd_status


def generate_task6_sd(
    prompt: str,
    negative_prompt: str,
    steps: int,
    guidance: float,
    seed: int,
    use_lora: bool,
) -> Tuple[Optional[Image.Image], str]:
    if not prompt.strip():
        return None, "Enter a prompt first."
    status = load_sd_lora_pipeline(use_lora=use_lora)
    actual_seed = torch.randint(0, 2**32 - 1, (1,)).item() if int(seed) < 0 else int(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(actual_seed)
    full_prompt = f"a botanical photograph of {prompt.strip()}, crisp petals, natural lighting"

    with torch.inference_mode():
        img = _sd_pipe(
            prompt=full_prompt,
            negative_prompt=negative_prompt.strip() or None,
            width=256,
            height=256,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            generator=gen,
        ).images[0]

    return img, f"{status} | seed={actual_seed}"


def _ensure_task4_router() -> Tuple[Optional[AttnCondGenerator], str]:
    global _attn_gen, _text_enc, _class_embs
    if _text_enc is None:
        _text_enc = TransformerTextEncoder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device=str(DEVICE),
        )
        prompts = build_text_prompts(DEFAULT_FLOWER_CLASSES)
        _class_embs = _text_enc.encode(prompts, normalize=True)["embeddings"].to(DEVICE)

    if _attn_gen is None:
        gen = AttnCondGenerator(z_dim=100, num_classes=len(DEFAULT_FLOWER_CLASSES)).to(DEVICE)
        if TASK4_CKPT.exists():
            state = torch.load(TASK4_CKPT, map_location=DEVICE)
            gen.load_state_dict(state)
            _attn_gen = gen.eval()
            return _attn_gen, f"Loaded Task 4 EMA weights from {TASK4_CKPT}"
        _attn_gen = gen.eval()
        return _attn_gen, (
            f"Note: {TASK4_CKPT} not found; using fresh AttnCondGenerator weights "
            "(Task 6 LoRA remains the primary trained checkpoint)."
        )
    return _attn_gen, f"Task 4 generator ready on {DEVICE}"


def generate_task4_attn_gan(
    prompt_or_label: str,
    class_override: str,
    seed: int,
) -> Tuple[list, str]:
    gen, note = _ensure_task4_router()
    actual_seed = torch.randint(0, 2**32 - 1, (1,)).item() if int(seed) < 0 else int(seed)

    if class_override != "Auto-route from prompt":
        class_idx = DEFAULT_FLOWER_CLASSES.index(class_override)
        routing_msg = f"Manual class: {class_override}"
    else:
        q_emb = _text_enc.encode([prompt_or_label], normalize=True)["embeddings"].to(DEVICE)
        c_emb = F.normalize(_class_embs, dim=-1)
        sims = (q_emb @ c_emb.T).squeeze(0)
        class_idx = int(torch.argmax(sims).item())
        matched_name = DEFAULT_FLOWER_CLASSES[class_idx]
        routing_msg = f"Routed '{prompt_or_label}' -> {matched_name} (cos={sims[class_idx].item():.3f})"

    imgs_01 = generate_attn_flowers_by_class(
        gen, class_idx=class_idx, num_samples=4, z_dim=100, seed=actual_seed, device=DEVICE
    )
    pil_imgs = [
        Image.fromarray((t.permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255).astype("uint8"))
        for t in imgs_01
    ]
    return pil_imgs, f"{routing_msg} | seed={actual_seed} | {note}"


def read_metrics_summary() -> str:
    if not METRICS_JSON.exists():
        return "outputs/task5_metrics.json not found."
    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    t3, t4 = data["task3"], data["task4"]
    return (
        f"Task 3 CGAN      — FD: {t3['fd']:.2f}, CosSim: {t3['class_cosine']:.4f}\n"
        f"Task 4 Attn-CGAN — FD: {t4['fd']:.2f}, CosSim: {t4['class_cosine']:.4f}, "
        f"gamma: {t4.get('final_gamma_g', 0):.4f} / {t4.get('final_gamma_d', 0):.4f}"
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Flowers102 Generative Studio") as demo:
        gr.Markdown("# Flowers102 Generative Studio — Task 6 LoRA & Task 4 Attn-GAN")

        with gr.Tab("Task 6: SD v1.5 + LoRA (Primary)"):
            with gr.Row():
                with gr.Column():
                    sd_prompt = gr.Textbox(label="Prompt", value="passion flower")
                    sd_neg = gr.Textbox(label="Negative Prompt", value="blurry, distorted, low quality")
                    use_lora = gr.Checkbox(label="Merge Task 6 LoRA adapter", value=True)
                    sd_steps = gr.Slider(10, 40, value=20, step=1, label="Steps")
                    sd_cfg = gr.Slider(2.0, 12.0, value=7.0, step=0.5, label="Guidance Scale")
                    sd_seed = gr.Number(value=42, label="Seed (-1 for random)")
                    sd_btn = gr.Button("Generate with Task 6 LoRA", variant="primary")
                with gr.Column():
                    sd_out = gr.Image(type="pil", label="Generated Output (256x256)")
                    sd_status_box = gr.Textbox(label="Status", interactive=False)
            sd_btn.click(
                generate_task6_sd,
                inputs=[sd_prompt, sd_neg, sd_steps, sd_cfg, sd_seed, use_lora],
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
                    t4_btn = gr.Button("Generate 64x64 Attn-GAN Samples", variant="primary")
                with gr.Column():
                    t4_gallery = gr.Gallery(label="Task 4 Samples (64x64)", columns=2, height="auto")
                    t4_status_box = gr.Textbox(label="Routing & Checkpoint Status", interactive=False)
            t4_btn.click(
                generate_task4_attn_gan,
                inputs=[t4_prompt, t4_class, t4_seed],
                outputs=[t4_gallery, t4_status_box],
            )

        with gr.Tab("Saved Benchmarks"):
            gr.Textbox(value=read_metrics_summary(), label="Task 5 Metrics", interactive=False, lines=3)
            with gr.Row():
                if Path("outputs/task5_gan_comparison.png").exists():
                    gr.Image(value="outputs/task5_gan_comparison.png", label="Task 5 Comparison")
                if Path("outputs/task6_sd_lora_results.png").exists():
                    gr.Image(value="outputs/task6_sd_lora_results.png", label="Task 6 LoRA Results")

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), server_name="0.0.0.0", server_port=7861)

