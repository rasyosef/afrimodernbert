"""Per-architecture defaults used when a config leaves a field unset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    base_tokenizer: str
    model_max_length: int
    # Caveat logged as a warning when the preset is used.
    note: str | None = None


PRESETS: dict[str, ModelPreset] = {
    "modernbert": ModelPreset(base_tokenizer="answerdotai/ModernBERT-base", model_max_length=8192),
    "roberta": ModelPreset(base_tokenizer="FacebookAI/roberta-base", model_max_length=512),
    # Cased: keeps case and accents, the safe choice for multilingual / diacritic-heavy text.
    "bert": ModelPreset(base_tokenizer="google-bert/bert-base-cased", model_max_length=512),
    "bert-uncased": ModelPreset(
        base_tokenizer="google-bert/bert-base-uncased",
        model_max_length=512,
        note=(
            "bert-uncased lowercases text AND strips accents/diacritics (e.g. Yoruba tone marks). "
            "Use --model-type bert (cased) if your languages rely on them."
        ),
    ),
}


def get_preset(model_type: str) -> ModelPreset:
    try:
        return PRESETS[model_type]
    except KeyError:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Choose one of: {', '.join(PRESETS)}"
        ) from None
