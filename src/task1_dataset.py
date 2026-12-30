from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.datasets import Flowers102

# Official 102 category names from torchvision's Flowers102 dataset
FLOWERS102_CLASSES: List[str] = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise",
    "monkshood", "globe thistle", "snapdragon", "colt's foot", "king protea",
    "spear thistle", "yellow iris", "globe-flower", "purple coneflower",
    "peruvian lily", "balloon flower", "giant white arum lily", "fire lily",
    "pincushion flower", "fritillary", "red ginger", "grape hyacinth",
    "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke",
    "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower",
    "great masterwort", "siam tulip", "lenten rose", "barbeton daisy",
    "daffodil", "sword lily", "poinsettia", "bolero deep blue", "wallflower",
    "marigold", "buttercup", "oxeye daisy", "common dandelion", "petunia",
    "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff",
    "gaura", "geranium", "orange dahlia", "pink-yellow dahlia?", "cautleya spicata",
    "japanese anemone", "black-eyed susan", "silverbush", "californian poppy",
    "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy",
    "gazania", "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani",
    "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum",
    "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia",
    "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]


def build_flower_description(class_name: str, width: int, height: int, idx: int) -> str:
    """Create a deterministic, descriptive caption paired with a flower sample."""
    clean_name = class_name.replace("?", "").strip()
    styles = [
        "botanical photograph in natural daylight, crisp petal detail",
        "close-up garden photo with soft depth of field, vibrant colors",
        "detailed floral study in natural outdoor lighting, sharp focus",
    ]
    style = styles[idx % len(styles)]
    return f"A {clean_name} flower, {style} ({width}x{height} px)."


def load_flowers_splits(data_root: str = "data/flowers102") -> Dict[str, Flowers102]:
    """Load train, val, and test splits of Oxford-102 Flowers."""
    root_path = Path(data_root)
    root_path.mkdir(parents=True, exist_ok=True)
    return {
        split: Flowers102(root=str(root_path), split=split, download=True)
        for split in ("train", "val", "test")
    }


def analyze_dataset(splits: Dict[str, Flowers102], max_res_samples: int = 1500) -> Dict:
    """Compute class counts, image resolutions, and text description length stats."""
    split_counts = {name: len(ds) for name, ds in splits.items()}
    num_classes = len(FLOWERS102_CLASSES)

    widths: List[int] = []
    heights: List[int] = []
    word_counts: List[int] = []
    char_counts: List[int] = []
    samples_with_captions: List[Tuple[Image.Image, str, str]] = []

    train_ds = splits["train"]
    sample_limit = min(len(train_ds), max_res_samples)

    for idx in range(sample_limit):
        img, label = train_ds[idx]
        w, h = img.size
        class_name = FLOWERS102_CLASSES[label]
        caption = build_flower_description(class_name, w, h, idx)

        widths.append(w)
        heights.append(h)
        word_counts.append(len(caption.split()))
        char_counts.append(len(caption))

        if len(samples_with_captions) < 8:
            samples_with_captions.append((img, class_name, caption))

    stats = {
        "num_classes": num_classes,
        "split_counts": split_counts,
        "total_images": sum(split_counts.values()),
        "analyzed_samples": sample_limit,
        "width": {
            "min": int(np.min(widths)),
            "median": float(np.median(widths)),
            "max": int(np.max(widths)),
        },
        "height": {
            "min": int(np.min(heights)),
            "median": float(np.median(heights)),
            "max": int(np.max(heights)),
        },
        "words_per_description": {
            "min": int(np.min(word_counts)),
            "mean": round(float(np.mean(word_counts)), 2),
            "max": int(np.max(word_counts)),
        },
        "chars_per_description": {
            "min": int(np.min(char_counts)),
            "mean": round(float(np.mean(char_counts)), 2),
            "max": int(np.max(char_counts)),
        },
        "widths": widths,
        "heights": heights,
        "word_counts": word_counts,
    }
    return stats, samples_with_captions


def plot_dataset_overview(
    stats: Dict,
    samples: List[Tuple[Image.Image, str, str]],
    save_path: str = "outputs/task1_flowers102_overview.png",
) -> str:
    """Save a summary figure of resolutions, description lengths, and sample image-text pairs."""
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.3)

    # Top row: Resolution scatter & description word-length histogram
    ax_res = fig.add_subplot(gs[0, :2])
    ax_res.scatter(stats["widths"], stats["heights"], alpha=0.35, s=14)
    ax_res.set_title("Image Resolutions (Width vs. Height)")
    ax_res.set_xlabel("Width (px)")
    ax_res.set_ylabel("Height (px)")

    ax_len = fig.add_subplot(gs[0, 2:])
    ax_len.hist(stats["word_counts"], bins=12, edgecolor="black", alpha=0.8)
    ax_len.set_title("Text Description Word Count Distribution")
    ax_len.set_xlabel("Words per Description")
    ax_len.set_ylabel("Frequency")

    # Bottom two rows: 8 sample images paired with class & caption
    for i, (img, class_name, caption) in enumerate(samples[:8]):
        row = 1 + (i // 4)
        col = i % 4
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img)
        ax.set_title(class_name, fontsize=9, fontweight="bold")
        ax.set_xlabel(caption, fontsize=7, wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Task 1: Oxford-102 Flowers Exploration ({stats['num_classes']} Classes, {stats['total_images']} Total Images)",
        fontsize=13,
        fontweight="bold",
    )
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task1(data_root: str = "data/flowers102", save_path: str = "outputs/task1_flowers102_overview.png") -> Dict:
    splits = load_flowers_splits(data_root=data_root)
    stats, samples = analyze_dataset(splits)
    chart_path = plot_dataset_overview(stats, samples, save_path=save_path)

    print("=== TASK 1: DATASET EXPLORATION SUMMARY ===")
    print(f"Classes: {stats['num_classes']} | Splits: {stats['split_counts']} | Total: {stats['total_images']}")
    print(f"Width  (min/median/max): {stats['width']['min']} / {stats['width']['median']} / {stats['width']['max']} px")
    print(f"Height (min/median/max): {stats['height']['min']} / {stats['height']['median']} / {stats['height']['max']} px")
    print(f"Words/desc (min/mean/max): {stats['words_per_description']['min']} / {stats['words_per_description']['mean']} / {stats['words_per_description']['max']}")
    print(f"Saved overview figure to: {chart_path}")
    return stats
