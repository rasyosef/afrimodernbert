"""Raw-text corpus iteration: subset mixing, capping, shuffling and upsampling.

Upsampling repeats a subset's stream ``k`` times instead of materializing copies. For
frequency-based trainers (BPE / WordPiece / Unigram) document order is irrelevant, so this is
equivalent to the notebook's ``concatenate_datasets([d] * k)`` followed by a global shuffle.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

from ..config import DatasetConfig

logger = logging.getLogger(__name__)


@dataclass
class SubsetStats:
    subset: str
    docs: int = 0  # unique documents taken
    repeat: int = 1  # times the subset was replayed
    chars: int = 0  # characters yielded, including repeats

    def to_dict(self) -> dict:
        return asdict(self)


def tier_factor(n_docs: int, tiers: list[list[int]]) -> int:
    """First ``[threshold, factor]`` with ``n_docs < threshold`` wins; otherwise 1."""
    for threshold, factor in tiers:
        if n_docs < threshold:
            return factor
    return 1


class Corpus:
    """Iterable over documents described by a :class:`DatasetConfig`.

    Statistics for each subset are collected in :attr:`stats` while iterating.
    """

    def __init__(self, cfg: DatasetConfig):
        cfg.check_ready()
        self.cfg = cfg
        self.stats: dict[str, SubsetStats] = {}

    @property
    def subsets(self) -> list[str | None]:
        return list(self.cfg.subsets) if self.cfg.subsets else [None]

    def estimated_docs(self) -> int | None:
        """Total docs that will be yielded, when knowable up front."""
        cap = self.cfg.max_docs_per_subset
        if cap is None or self.cfg.upsample_tiers:
            return None
        return sum(cap * self.cfg.repeat.get(s or "", 1) for s in self.subsets)

    def load_subset(self, subset: str | None):
        """Load one subset as a (possibly streaming) dataset of ``text_column``, capped/shuffled."""
        from datasets import load_dataset

        cfg = self.cfg
        kwargs = {"name": subset, "split": cfg.split, "streaming": cfg.streaming}
        if cfg.data_files is not None:
            kwargs["data_files"] = cfg.data_files
        if not cfg.streaming and cfg.num_proc:
            kwargs["num_proc"] = cfg.num_proc
        ds = load_dataset(cfg.path, **kwargs)

        if cfg.text_column not in (ds.column_names or [cfg.text_column]):
            raise ValueError(
                f"Column {cfg.text_column!r} not found in {cfg.path}"
                f"{f' ({subset})' if subset else ''}; available: {ds.column_names}. "
                "Set dataset.text_column / --text-column."
            )
        ds = ds.select_columns([cfg.text_column])

        cap = cfg.max_docs_per_subset
        if cap is not None:
            if cfg.streaming:
                ds = ds.shuffle(seed=cfg.seed, buffer_size=cfg.shuffle_buffer_size).take(cap)
            elif len(ds) > cap:
                ds = ds.shuffle(seed=cfg.seed).select(range(cap))
        return ds

    def _texts(self, ds, stats: SubsetStats) -> Iterator[str]:
        col, max_chars = self.cfg.text_column, self.cfg.max_chars_per_doc
        for row in ds:
            text = row[col]
            if not text:
                continue
            if max_chars is not None:
                text = text[:max_chars]
            stats.chars += len(text)
            yield text

    def iter_subset(self, subset: str | None) -> Iterator[str]:
        name = subset or self.cfg.path
        stats = self.stats[name] = SubsetStats(subset=name)
        ds = self.load_subset(subset)

        # Pass 1 counts unique docs; the repeat factor may depend on that count (tiers).
        for text in self._texts(ds, stats):
            stats.docs += 1
            yield text

        if subset is not None and subset in self.cfg.repeat:
            stats.repeat = self.cfg.repeat[subset]
        else:
            stats.repeat = tier_factor(stats.docs, self.cfg.upsample_tiers)
        logger.info(
            "%s: %s docs%s", name, f"{stats.docs:,}",
            f" -> replaying {stats.repeat}x" if stats.repeat > 1 else "",
        )
        # Re-iterating a dataset (incl. a seeded streaming shuffle) yields the same documents.
        for _ in range(stats.repeat - 1):
            yield from self._texts(ds, stats)

    def __iter__(self) -> Iterator[str]:
        for subset in self.subsets:
            yield from self.iter_subset(subset)

    def batches(self, batch_size: int) -> Iterator[list[str]]:
        yield from batched(self, batch_size)


def batched(texts: Iterable[str], batch_size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for text in texts:
        batch.append(text)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
