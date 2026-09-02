"""Thin wrappers around the scoring models, so notebooks can compare them
through one interface.

Each class takes a `ModelInput` and returns a score. Bleurt and Mpnet are
binary (0.0 / 1.0); the ModernBERT classes are regression heads that return a
raw float on the 1-4 scale (see 5.1-find-thresholds.ipynb for turning those
floats into discrete 1-4 scores).

Model checkpoints live in the repo's `results/` directory. Paths are resolved
relative to THIS file, so they work no matter which directory a notebook or
script is started from.
"""

from dataclasses import dataclass
from pathlib import Path

from transformers import AutoTokenizer, pipeline

# results/ at the repo root, two levels up from src/modernbert-on-four-point-scale/
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

bleurt_model = "vaiibhavgupta/finetuned-bleurt-large"
mpnet_model = "lear-lab/short-answer-classification"

# Trained by 4.1-train-modernbert.ipynb. Other checkpoints in results/:
#   modernbert_authentic_multirc                          (no reference answer)
#   modernbert_authentic_multirc_with_reference           (+ reference answer)
#   modernbert_authentic_multirc_with_reference_with_label (+ reference and label)
modernbert_model = str(RESULTS_DIR / "modernbert_multirc_reading_engagement")

bleurt_threshold = 0.7


@dataclass
class ModelInput:
    """Unified input structure for all models."""

    candidate: str
    reference: str
    text: str = None
    question: str = None

    @classmethod
    def from_dict(cls, data_dict: dict):
        """Create ModelInput from dict, filtering out extra keys."""
        # Get valid field names from the dataclass
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        # Filter the dictionary to only include valid fields
        filtered_dict = {k: v for k, v in data_dict.items() if k in valid_fields}
        return cls(**filtered_dict)


class Bleurt:
    threshold = bleurt_threshold

    def __init__(self, name_or_path=bleurt_model):
        self.model_name = name_or_path
        self.classifier = pipeline(
            "text-classification",
            model=self.model_name,
            device="cuda",
        )

    def __call__(self, model_input: ModelInput) -> int:
        sequence = f"{model_input.candidate}[SEP]{model_input.reference}"
        result = self.classifier(sequence)
        score = result[0]["score"]
        return 1.0 if score > self.threshold else 0.0


class Mpnet:
    revision = "77b846ec4606bfcfdf913888d7f0ab51f977a579"

    def __init__(self, name_or_path=mpnet_model):
        self.model_name = name_or_path
        self.classifier = pipeline(
            "text-classification",
            model=self.model_name,
            revision=self.revision,
            device="cuda",
        )

    def __call__(self, model_input: ModelInput) -> int:
        sequence = f"{model_input.candidate}</s>{model_input.reference}"
        result = self.classifier(sequence)
        label = result[0]["label"]
        return 1.0 if label == "correct_answer" else 0.0


class ModernBERT:
    """Scores passage + question + student response (no reference answer)."""

    tokenizer_name = "answerdotai/ModernBERT-base"

    def __init__(self, name_or_path=modernbert_model):
        self.model_name = name_or_path
        self.classifier = pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=AutoTokenizer.from_pretrained(self.tokenizer_name),
            device="cuda",
        )

    def __call__(self, model_input: ModelInput) -> int:
        if not model_input.text or not model_input.question:
            raise ValueError("ModernBERT requires 'text' and 'question' fields")

        seq = f"{model_input.text}\n\n\n{model_input.question}\n\n\n{model_input.candidate}"
        out = self.classifier(seq)[0]
        return out["score"]


class ModernBERT_v2:
    """Adds the reference answer to the input, using the same labelled prompt
    format as training (4.1-train-modernbert.ipynb). This is the current model."""

    tokenizer_name = "answerdotai/ModernBERT-base"

    def __init__(self, name_or_path=modernbert_model):
        self.model_name = name_or_path
        self.classifier = pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=AutoTokenizer.from_pretrained(self.tokenizer_name),
            device="cuda",
        )

    def __call__(self, model_input: ModelInput) -> int:
        if (
            not model_input.text
            or not model_input.question
            or not model_input.reference
            or not model_input.candidate
        ):
            raise ValueError(
                "ModernBERT_v2 requires 'text', 'question', 'reference', 'candidate' fields"
            )

        seq = "\n\n\n".join(
            [
                f"Passage: {model_input.text}",
                f"Question: {model_input.question}",
                f"Reference Answer: {model_input.reference}",
                f"Student Response: {model_input.candidate}",
            ]
        )
        out = self.classifier(seq)[0]
        return out["score"]
