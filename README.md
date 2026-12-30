# Flowers102 Text-to-Image Generative Studio

An end-to-end text-to-image generation pipeline built on the **Oxford-102 Flowers** dataset, progressing from classical Conditional GANs (CGAN) and Self-Attention Projection GANs (SAGAN) to **LoRA-refined Stable Diffusion v1.5**, all served through a unified **Gradio** web interface (`app.py`).

---

## Project Overview

This repository implements and benchmarks a 6-task generative AI workflow:

1. **Task 1 — Dataset Exploration (`src/task1_dataset.py`)**  
   Explores the Oxford-102 Flowers dataset across 102 classes (`train`: 1,020, `val`: 1,020, `test`: 6,149; total: 8,189 images) and generates visual summaries (`outputs/task1_flowers102_overview.png`).
2. **Task 2 — Text Preprocessing & Embeddings (`src/task2_embeddings.py`)**  
   Encodes botanical prompts into 384-dimensional normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` (`outputs/task2_embeddings_summary.png`).
3. **Task 3 — Conditional GAN (`src/task3_cgan.py`)**  
   Baseline 64×64 RGB CGAN trained on a 10-class Flowers102 subset (1,217 images across `train+val+test`, 80 epochs).
4. **Task 4 — Self-Attention Projection CGAN (`src/task4_attn_gan.py`)**  
   Adds SAGAN-style non-local self-attention (`SelfAttention2d`), spectral normalization, projection discriminator, EMA generator weights, and DiffAugment (`color,translation,cutout`). Includes architecture auto-detection (`load_attn_generator_from_state_dict`) supporting both `ConvTranspose2d-4x4` and `Upsample+Conv2d-3x3` checkpoints.
5. **Task 5 — Pipeline Evaluation (`src/task5_evaluation.py`)**  
   Evaluates Task 3 and Task 4 using Inception-v3 (`pool3`) Fréchet Distance (FD) and cosine similarity, plus MiniLM prompt-to-class routing (`outputs/task5_metrics.json`).
6. **Task 6 — Stable Diffusion v1.5 + LoRA Refinement (`src/task6_sd_lora.py`)**  
   Fine-tunes `runwayml/stable-diffusion-v1-5` UNet with LoRA adapters on the 10-class Flowers102 subset (200 training samples, 256×256, 3 epochs, final LoRA loss: `0.1844`) for high-resolution text-to-image synthesis.

---

## Key Results

### GAN Quantitative Comparison (Task 5 — Inception-v3 `pool3`)
| Model | Real / Fake N | Fréchet Distance (FD) ↓ | Cosine Similarity ↑ | Final Attention Gate `γ` (G / D) |
| :--- | :---: | :---: | :---: | :---: |
| **Task 3: Baseline CGAN** | 720 / 400 | `261.33` | `0.6274` | — |
| **Task 4: Self-Attention Projection CGAN** | 720 / 400 | **`231.10`** | **`0.6951`** | `-0.1362 / -0.2157` |

### Text-to-Class Routing Demo
- Prompt: *"A bright yellow sunflower in natural garden sunlight"*
- Matched class: **`sunflower`** (`cosine similarity = 0.7423`)

### Task 6: SD v1.5 + LoRA Verification
- Final LoRA training loss: **`0.1844`**
- Non-verbatim dataset adaptation verified via baseline vs. LoRA MAE shift (`89.29` vs. `74.02`) and seed-42 pixel difference (`52.4286`).

---

## Repository Structure

```text
Text-to-ImageGenerator/
├── app.py                              # Unified Gradio UI (Task 6 LoRA + Task 4 Attn-GAN)
├── model_diffusion.ipynb               # Full end-to-end experiment notebook (LAUNCH_UI = False)
├── src/
│   ├── task1_dataset.py                # Dataset exploration & statistics
│   ├── task2_embeddings.py             # all-MiniLM-L6-v2 text encoder
│   ├── task3_cgan.py                   # Baseline CGAN (64x64)
│   ├── task4_attn_gan.py               # Self-Attention Projection CGAN + checkpoint loader
│   ├── task5_evaluation.py             # FD / Cosine evaluation & prompt routing demo
│   └── task6_sd_lora.py                # SD v1.5 LoRA training pipeline
└── outputs/
    ├── task1_flowers102_overview.png
    ├── task2_embeddings_summary.png
    ├── task3_cgan_flowers_results.png
    ├── task4_attn_gan_flowers_results.png
    ├── task4_attn_gan/
    │   ├── ema_generator.pt            # Trained Task 4 EMA weights (~14.96 MB)
    │   ├── generator.pt                # Raw generator weights (~14.96 MB)
    │   ├── discriminator.pt            # Discriminator weights (~10.66 MB)
    │   └── checkpoint_meta.json        # Architecture & class metadata
    ├── task5_metrics.json
    ├── task5_gan_comparison.png
    ├── task5_text_to_gan_demo.png
    ├── task6_sd_lora_results.png
    └── task6_sd_lora/
        └── lora_unet/                  # Saved PEFT LoRA adapter weights

