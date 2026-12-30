# Oxford-102 Flowers Generative Modeling: CGANs to Stable Diffusion LoRA

A 6-stage computer vision pipeline built on a 10-class subset of Oxford-102 Flowers. It progresses from dataset curation and Transformer-based text routing to from-scratch conditional GANs (baseline CGAN and Self-Attention Projection CGAN) and LoRA fine-tuning of `runwayml/stable-diffusion-v1-5`.

## Pipeline Architecture

1. **Dataset Curation (`src/task1_dataset.py`):** Filters `torchvision.datasets.Flowers102` to 10 classes (`pink primrose`, `sunflower`, `rose`, `lotus`, `water lily`, `daffodil`, `snapdragon`, `columbine`, `passion flower`, `hibiscus`), totaling 1,217 RGB images across `train+val+test` with contiguous label remapping (`0–9`).
2. **Text Embeddings (`src/task2_embeddings.py`):** Preprocesses flower prompts and extracts normalized 384-dimensional embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
3. **Baseline CGAN (`src/task3_cgan.py`):** 64×64 class-conditional GAN using `Upsample + Conv2d`, spectral normalization, and EMA generator weights.
4. **Self-Attention Projection CGAN (`src/task4_attn_gan.py`):** Adds SAGAN-style non-local self-attention with learnable `gamma` gates, projection discriminator with hinge loss, DiffAugment (`color`, `translation`, `cutout`), and EMA (`decay=0.999`).
5. **Routing & Quantitative Evaluation (`src/task5_evaluation.py`):** Uses Task 2 embeddings as a semantic prompt-to-class router for the discrete-label GANs and benchmarks Tasks 3 and 4 using Inception-v3 `pool3` Fréchet Distance (FD) and class-conditional cosine similarity.
6. **Diffusion Refinement (`src/task6_sd_lora.py`):** Fine-tunes `runwayml/stable-diffusion-v1-5` UNet attention layers with LoRA at 256×256 resolution for direct text-conditioned synthesis via CLIP cross-attention.

## Results Summary

| Stage | Model / Method | Key Configuration | Quantitative Result | Output Artifact |
| :--- | :--- | :--- | :--- | :--- |
| Tasks 1–2 | `Flowers102` + `all-MiniLM-L6-v2` | 10 classes, 384-d embeddings | Prompt demo: `"A bright yellow sunflower in natural garden sunlight"` → `sunflower` (`cos=0.742`) | `outputs/task1_flowers102_overview.png`, `outputs/task2_embeddings_summary.png` |
| Task 3 | Conditional GAN (EMA) | 64×64, 80 epochs, `batch_size=32` | D/G loss: `0.6265 / 1.1455` \| FD: `261.33` \| CosSim: `0.6274` | `outputs/task3_cgan_flowers_results.png` |
| Task 4 | Self-Attention Projection CGAN | 64×64, 80 epochs, Hinge + DiffAugment + EMA | D/G loss: `1.1390 / 0.9365` \| FD: `231.10` \| CosSim: `0.6951` \| `gamma`: `0.1522 / 0.2161` | `outputs/task4_attn_gan_flowers_results.png` |
| Task 5 | `inception_v3_pool3` Evaluation | 400 samples/model vs. real | Task 4 vs. Task 3: FD **`-30.23`**, CosSim **`+0.0677`** | `outputs/task5_metrics.json`, `outputs/task5_gan_comparison.png`, `outputs/task5_text_to_gan_demo.png` |
| Task 6 | `runwayml/stable-diffusion-v1-5` + LoRA | 256×256, 3 epochs, FP16 | Final MSE noise-prediction loss: `0.1844` | `outputs/task6_sd_lora/lora_unet`, `outputs/task6_sd_lora_results.png` |

## Key Findings

- **GAN Stabilization:** On a small multi-class dataset (~120 images per class), combining `Upsample + Conv2d`, DiffAugment, and EMA reduced Task 4 Fréchet Distance from `252.80` to `231.10` and increased class cosine similarity from `0.6441` to `0.6951`.
- **GAN vs. Diffusion:** From-scratch 64×64 GANs capture coarse color palettes and silhouettes, while LoRA fine-tuning on Stable Diffusion v1.5 produces sharp petal textures and true free-text conditioning.
- **Architectural Note:** Tasks 3 and 4 take discrete class indices (with Task 5 routing text prompts via cosine similarity), whereas Task 6 conditions directly on text via CLIP cross-attention.

## Repository Structure

```text
├── model_diffusion.ipynb        # End-to-end executed notebook (Tasks 1–6)
├── src/
│   ├── task1_dataset.py         # Dataset loading & class registry
│   ├── task2_embeddings.py      # Text preprocessing & MiniLM encoder
│   ├── task3_cgan.py            # Baseline CGAN
│   ├── task4_attn_gan.py        # Self-Attention Projection CGAN + DiffAugment
│   ├── task5_evaluation.py      # Inception-v3 FD, cosine similarity & routing demo
│   └── task6_sd_lora.py         # Stable Diffusion v1.5 LoRA training & inference
└── outputs/                     # Generated grids, task5_metrics.json & LoRA weights
