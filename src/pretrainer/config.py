"""HF-style JSON configs.

Every config is a dataclass that round-trips through JSON:

    cfg = TokenizerTrainingConfig.from_json_file("cfg.json")
    cfg = cfg.update({"vocab_size": 32768, "dataset": {"subsets": ["swh_Latn"]}})
    cfg.to_json_file("out/pretrainer_tokenizer_config.json")
"""

from __future__ import annotations

import copy
import difflib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar

from .presets import PRESETS, get_preset

FINEWEB2 = "HuggingFaceFW/fineweb-2"

# Dict-valued fields that are replaced wholesale rather than merged key by key.
_ATOMIC_DICT_FIELDS = {"repeat", "data_files"}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if (
            isinstance(value, dict)
            and isinstance(out.get(key), dict)
            and key not in _ATOMIC_DICT_FIELDS
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class BaseConfig:
    """Mixin giving dataclass configs dict/JSON (de)serialization."""

    # field name -> nested config class
    _nested: ClassVar[dict[str, type[BaseConfig]]] = {}

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise TypeError(f"{cls.__name__} expects a JSON object, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = [k for k in data if k not in known]
        if unknown:
            hints = []
            for k in unknown:
                close = difflib.get_close_matches(k, known, n=1)
                hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            raise ValueError(f"Unknown {cls.__name__} key(s): {', '.join(hints)}")
        kwargs = dict(data)
        for name, sub_cls in cls._nested.items():
            if name in kwargs and not isinstance(kwargs[name], BaseConfig):
                kwargs[name] = sub_cls.from_dict(kwargs[name] or {})
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[call-overload]

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def to_json_file(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json_string(), encoding="utf-8")

    def update(self, overrides: dict[str, Any]):
        """Return a new config with ``overrides`` (possibly nested) applied."""
        return type(self).from_dict(deep_merge(self.to_dict(), overrides))


@dataclass
class DatasetConfig(BaseConfig):
    """Where the raw text comes from and how it is sampled."""

    # HF dataset id, or a builder name ("text", "json", "parquet", "csv") used with data_files.
    path: str = FINEWEB2
    # Dataset configs to combine (e.g. fineweb-2 languages). None -> the dataset's default config.
    subsets: list[str] | None = None
    # Local/remote files for builder datasets: str, list of str, or {split: files}.
    data_files: str | list[str] | dict[str, Any] | None = None
    split: str = "train"
    text_column: str = "text"
    # Stream instead of downloading the full dataset.
    streaming: bool = True
    # Cap on documents taken from each subset (after shuffling). None -> use everything.
    max_docs_per_subset: int | None = None
    # Explicit integer upsampling per subset, e.g. {"lug_Latn": 3}. Takes precedence over tiers.
    repeat: dict[str, int] = field(default_factory=dict)
    # [[threshold, factor], ...]: a subset with fewer than `threshold` docs is repeated `factor`
    # times. Checked in order, first match wins.
    upsample_tiers: list[list[int]] = field(default_factory=list)
    shuffle_buffer_size: int = 10_000
    # Truncate each document to this many characters. None -> no truncation.
    max_chars_per_doc: int | None = None
    # Worker processes for non-streaming downloads. None -> datasets' default.
    num_proc: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.subsets, str):
            self.subsets = [s.strip() for s in self.subsets.split(",") if s.strip()]
        if not self.subsets:
            self.subsets = None
        if self.max_docs_per_subset is not None and self.max_docs_per_subset <= 0:
            raise ValueError("dataset.max_docs_per_subset must be a positive integer or null")
        if self.max_chars_per_doc is not None and self.max_chars_per_doc <= 0:
            raise ValueError("dataset.max_chars_per_doc must be a positive integer or null")
        if self.shuffle_buffer_size <= 0:
            raise ValueError("dataset.shuffle_buffer_size must be positive")
        for name, k in self.repeat.items():
            if not isinstance(k, int) or k < 1:
                raise ValueError(f"dataset.repeat[{name!r}] must be an integer >= 1, got {k!r}")
        for tier in self.upsample_tiers:
            if len(tier) != 2 or not all(isinstance(x, int) for x in tier) or tier[1] < 1:
                raise ValueError(
                    "dataset.upsample_tiers entries must be [threshold, factor] integers "
                    f"with factor >= 1, got {tier!r}"
                )
        self.upsample_tiers = [list(t) for t in self.upsample_tiers]

    def check_ready(self) -> None:
        """Validation that only matters when actually loading data."""
        if self.path == FINEWEB2 and not self.subsets:
            raise ValueError(
                "fineweb-2 has one subset per language/script; pick at least one with "
                "--subsets (e.g. --subsets swh_Latn,amh_Ethi,hau_Latn). "
                "See https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 for all codes."
            )
        if self.repeat:
            missing = [k for k in self.repeat if k not in (self.subsets or [])]
            if missing:
                raise ValueError(f"dataset.repeat refers to subsets not in dataset.subsets: {missing}")


@dataclass
class TokenizerTrainingConfig(BaseConfig):
    """Config for `pretrainer tokenizer train`."""

    _nested: ClassVar[dict[str, type[BaseConfig]]] = {"dataset": DatasetConfig}

    # Architecture preset: fills base_tokenizer / model_max_length when they are null.
    model_type: str = "modernbert"
    # Tokenizer whose pipeline (normalizer, pre-tokenizer, specials, post-processor) is reused.
    base_tokenizer: str | None = None
    vocab_size: int = 50368
    min_frequency: int = 2
    model_max_length: int | None = None
    # Extra special tokens to add, e.g. ["[unused0]", "[unused1]"].
    new_special_tokens: list[str] = field(default_factory=list)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Documents per batch fed to the trainer.
    batch_size: int = 1000
    output_dir: str = "tokenizer"
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dataset, dict):
            self.dataset = DatasetConfig.from_dict(self.dataset)
        if self.model_type not in PRESETS and self.base_tokenizer is None:
            raise ValueError(
                f"Unknown model_type {self.model_type!r} (choose {', '.join(PRESETS)}) "
                "or set base_tokenizer explicitly"
            )
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.min_frequency < 0:
            raise ValueError("min_frequency must be >= 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.model_max_length is not None and self.model_max_length <= 0:
            raise ValueError("model_max_length must be positive or null")
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-tokenizer)")

    def resolved(self) -> TokenizerTrainingConfig:
        """Return a copy with preset defaults filled in."""
        if self.model_type not in PRESETS:
            return replace(self)
        preset = get_preset(self.model_type)
        return replace(
            self,
            base_tokenizer=self.base_tokenizer or preset.base_tokenizer,
            model_max_length=self.model_max_length or preset.model_max_length,
        )


@dataclass
class DataPrepConfig(BaseConfig):
    """Config for `pretrainer data prepare`: tokenize a corpus and pack it into fixed-length chunks."""

    _nested: ClassVar[dict[str, type[BaseConfig]]] = {"dataset": DatasetConfig}

    # Trained tokenizer: local folder or Hub id.
    tokenizer: str = "tokenizer"
    # One packed dataset is written per chunk size (tokens per example).
    chunk_sizes: list[int] = field(default_factory=lambda: [512])
    # Wrap each document in the tokenizer's specials ([CLS] ... [SEP]) before concatenating.
    add_special_tokens: bool = True
    # Fraction of packed chunks held out as a validation split. 0 -> train only.
    validation_size: float = 0.0
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Documents per datasets.map batch.
    batch_size: int = 1000
    # Processes for tokenizing/packing. None -> single process.
    num_proc: int | None = None
    output_dir: str = "data"
    # Scratch space for the intermediate (unpacked) Arrow files, deleted afterwards.
    # None -> the system temp dir. Keep the path short on Windows (260-char path limit).
    cache_dir: str | None = None
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dataset, dict):
            self.dataset = DatasetConfig.from_dict(self.dataset)
        sizes = self.chunk_sizes
        if isinstance(sizes, (str, int)):
            sizes = [s for s in str(sizes).split(",") if s.strip()]
        try:
            sizes = [int(str(s).strip().replace("_", "")) for s in sizes]
        except ValueError:
            raise ValueError(f"chunk_sizes must be integers, got {self.chunk_sizes!r}") from None
        if not sizes or any(s < 2 for s in sizes):
            raise ValueError(f"chunk_sizes must be a non-empty list of integers >= 2, got {sizes!r}")
        self.chunk_sizes = sorted(set(sizes))
        if not 0 <= self.validation_size < 1:
            raise ValueError("validation_size must be in [0, 1)")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_proc is not None and self.num_proc <= 0:
            raise ValueError("num_proc must be positive or null")
        if self.push_to_hub and not self.hub_repo_id:
            raise ValueError("push_to_hub requires hub_repo_id (e.g. --hub-repo-id user/my-dataset)")
