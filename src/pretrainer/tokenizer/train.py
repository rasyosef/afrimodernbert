"""Train a new tokenizer that reuses a base tokenizer's pipeline (``train_new_from_iterator``)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from ..config import TokenizerTrainingConfig
from ..data.corpus import Corpus, batched
from ..presets import PRESETS

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "pretrainer_tokenizer_config.json"
STATS_FILENAME = "training_stats.json"


@dataclass
class TokenizerTrainingResult:
    tokenizer: Any  # transformers.PreTrainedTokenizerFast
    config: TokenizerTrainingConfig
    stats: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None


def load_base_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    if not getattr(tok, "is_fast", False):
        raise ValueError(
            f"{name_or_path!r} has no fast (Rust) tokenizer, which train_new_from_iterator needs. "
            "Pick a base tokenizer that ships a tokenizer.json."
        )
    return tok


def train_tokenizer(cfg: TokenizerTrainingConfig, save: bool = True) -> TokenizerTrainingResult:
    """Train, save (``save=True``) and optionally push a tokenizer as described by ``cfg``."""
    cfg = cfg.resolved()
    corpus = Corpus(cfg.dataset)  # validates the dataset section before any download

    if cfg.vocab_size % 64:
        logger.warning(
            "vocab_size=%d is not a multiple of 64; the embedding matrix will be padded later.",
            cfg.vocab_size,
        )

    preset = PRESETS.get(cfg.model_type)
    if preset and preset.note and cfg.base_tokenizer == preset.base_tokenizer:
        logger.warning(preset.note)

    logger.info("Loading base tokenizer %s", cfg.base_tokenizer)
    base = load_base_tokenizer(cfg.base_tokenizer)

    sample: list[str] = []

    def docs() -> Iterator[str]:
        bar = tqdm(corpus, total=corpus.estimated_docs(), unit=" docs", desc="Reading corpus")
        for text in bar:
            if not sample:
                sample.append(text)
            yield text

    start = time.time()
    tokenizer = base.train_new_from_iterator(
        batched(docs(), cfg.batch_size),
        vocab_size=cfg.vocab_size,
        new_special_tokens=cfg.new_special_tokens or None,
        min_frequency=cfg.min_frequency,
    )
    elapsed = time.time() - start
    if not sample:
        raise RuntimeError("The corpus yielded no documents; check the dataset settings.")
    tokenizer.model_max_length = cfg.model_max_length
    if _model_kind(tokenizer) == "BPE":
        # Cleanup strips spaces before punctuation, which corrupts BPE decoding.
        tokenizer.clean_up_tokenization_spaces = False

    stats = _build_stats(tokenizer, corpus, elapsed, sample[0])
    result = TokenizerTrainingResult(tokenizer=tokenizer, config=cfg, stats=stats)

    if save:
        out = Path(cfg.output_dir)
        save_tokenizer(result, out)
        if cfg.push_to_hub:
            from ..hub import push_folder_to_hub

            push_folder_to_hub(out, cfg.hub_repo_id, private=cfg.hub_private)
    return result


def save_tokenizer(result: TokenizerTrainingResult, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.tokenizer.save_pretrained(str(out))
    result.config.to_json_file(out / CONFIG_FILENAME)
    (out / STATS_FILENAME).write_text(
        json.dumps(result.stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result.output_dir = out
    logger.info("Saved tokenizer to %s", out.resolve())
    return out


def _build_stats(tokenizer, corpus: Corpus, elapsed: float, sample_text: str) -> dict[str, Any]:
    vocab_len = len(tokenizer)
    snippet = sample_text[:300]
    ids = tokenizer(snippet, add_special_tokens=False)["input_ids"]
    kind = _model_kind(tokenizer)
    # Byte-level BPE should be lossless; WordPiece decoding re-spaces punctuation by design.
    if kind == "BPE":
        roundtrip = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        if roundtrip.strip() != snippet.strip():
            logger.warning("Encode/decode round-trip changed the sample text (normalization?).")

    specials = {
        name: {"token": getattr(tokenizer, name), "id": getattr(tokenizer, f"{name}_id")}
        for name in ("cls_token", "sep_token", "pad_token", "mask_token", "unk_token", "bos_token", "eos_token")
        if getattr(tokenizer, name, None) is not None
    }
    subsets = [s.to_dict() for s in corpus.stats.values()]
    return {
        "tokenizer_model": kind,
        "vocab_size": vocab_len,
        "vocab_size_padded_to_64": -(-vocab_len // 64) * 64,
        "special_tokens": specials,
        "model_max_length": tokenizer.model_max_length,
        "total_docs": sum(s["docs"] * s["repeat"] for s in subsets),
        "subsets": subsets,
        "training_seconds": round(elapsed, 1),
        "sample": {"text": snippet, "tokens": tokenizer.convert_ids_to_tokens(ids)[:64]},
    }


def _model_kind(tokenizer) -> str:
    """Name of the backend model: "BPE", "WordPiece", "Unigram", ..."""
    return type(tokenizer.backend_tokenizer.model).__name__
