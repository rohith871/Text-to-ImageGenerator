import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import torch
from transformers import AutoModel, AutoTokenizer


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters while keeping descriptive text."""
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TransformerTextEncoder:
    """Preprocesses text descriptions into tokenized IDs and dense transformer embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        max_length: int = 64,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool token representations using attention mask to ignore padding tokens."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def encode(self, texts: List[str], normalize: bool = True) -> Dict[str, torch.Tensor]:
        """Return cleaned strings, token IDs, attention masks, and dense embeddings."""
        cleaned_texts = [clean_text(t) for t in texts]
        if not cleaned_texts or any(len(t) == 0 for t in cleaned_texts):
            raise ValueError("All input texts must be non-empty after cleaning.")

        encoded = self.tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = self._mean_pool(outputs.last_hidden_state, attention_mask)
            if normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)

        return {
            "cleaned_texts": cleaned_texts,
            "input_ids": input_ids.cpu(),
            "attention_mask": attention_mask.cpu(),
            "embeddings": embeddings.cpu(),
            "tokens_per_sample": [self.tokenizer.convert_ids_to_tokens(ids) for ids in input_ids.cpu()],
        }


def plot_embedding_diagnostics(
    embeddings: torch.Tensor,
    token_counts: List[int],
    save_path: str = "outputs/task2_embeddings_summary.png",
) -> str:
    """Save a compact visual summary of embedding norms, similarity matrix, and token lengths."""
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    norms = torch.linalg.norm(embeddings, dim=-1).numpy()
    sim_matrix = (embeddings @ embeddings.T).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].bar(range(1, len(norms) + 1), norms)
    axes[0].set_title("L2 Norm per Sample Embedding")
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("L2 Norm")

    axes[1].bar(range(1, len(token_counts) + 1), token_counts)
    axes[1].set_title("Tokenized Sequence Length")
    axes[1].set_xlabel("Sample Index")
    axes[1].set_ylabel("Token Count")

    im = axes[2].imshow(sim_matrix, cmap="viridis", vmin=-1.0, vmax=1.0)
    axes[2].set_title("Pairwise Cosine Similarity")
    axes[2].set_xlabel("Sample Index")
    axes[2].set_ylabel("Sample Index")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(f"Task 2: Transformer Text Embeddings (shape={tuple(embeddings.shape)})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_file)


def run_task2(
    sample_texts: Optional[List[str]] = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    save_path: str = "outputs/task2_embeddings_summary.png",
) -> Dict[str, torch.Tensor]:
    if sample_texts is None:
        sample_texts = [
            "A pink primrose flower, botanical photograph in natural daylight, crisp petal detail.",
            "A sunflower, close-up garden photo with soft depth of field, vibrant colors.",
            "A lotus flower floating on calm water, detailed floral study in natural outdoor lighting.",
            "A cyberpunk cityscape at night with neon reflections and rain.",
        ]

    encoder = TransformerTextEncoder(model_name=model_name)
    result = encoder.encode(sample_texts, normalize=True)

    token_counts = [int(mask.sum().item()) for mask in result["attention_mask"]]
    chart_path = plot_embedding_diagnostics(result["embeddings"], token_counts, save_path=save_path)

    print("=== TASK 2: TEXT PREPROCESSING & TRANSFORMER EMBEDDINGS ===")
    print(f"Encoder model     : {model_name} (device={encoder.device})")
    print(f"input_ids shape   : {tuple(result['input_ids'].shape)}")
    print(f"attention_mask    : {tuple(result['attention_mask'].shape)}")
    print(f"embeddings shape  : {tuple(result['embeddings'].shape)}")
    print(f"Sample 0 tokens   : {result['tokens_per_sample'][0][:10]}")
    print(f"Saved summary plot: {chart_path}")
    return result
