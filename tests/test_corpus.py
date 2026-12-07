import pytest

from encoder_pretrain.config import DatasetConfig
from encoder_pretrain.data.corpus import Corpus, batched, tier_factor


def make(jsonl_corpus, **kw):
    return DatasetConfig(path="json", data_files=jsonl_corpus[kw.pop("file", "a")], **kw)


@pytest.mark.parametrize("streaming", [True, False])
def test_reads_all_docs(jsonl_corpus, streaming):
    corpus = Corpus(make(jsonl_corpus, streaming=streaming))
    docs = list(corpus)
    assert len(docs) == 30
    assert corpus.stats["json"].docs == 30
    assert corpus.stats["json"].repeat == 1


@pytest.mark.parametrize("streaming", [True, False])
def test_cap_and_truncate(jsonl_corpus, streaming):
    cfg = make(jsonl_corpus, streaming=streaming, max_docs_per_subset=7, max_chars_per_doc=5)
    docs = list(Corpus(cfg))
    assert len(docs) == 7
    assert all(len(d) <= 5 for d in docs)


@pytest.mark.parametrize("streaming", [True, False])
def test_tier_upsampling_replays_same_docs(jsonl_corpus, streaming):
    cfg = make(jsonl_corpus, file="b", streaming=streaming, upsample_tiers=[[3, 9], [10, 3]])
    corpus = Corpus(cfg)
    docs = list(corpus)
    assert corpus.stats["json"].repeat == 3  # 5 docs: not < 3, but < 10
    assert len(docs) == 15
    assert docs[:5] == docs[5:10] == docs[10:]


def test_explicit_repeat_beats_tiers(monkeypatch, jsonl_corpus):
    cfg = DatasetConfig(
        path="json", subsets=["a", "b"], repeat={"b": 2}, upsample_tiers=[[100, 5]], streaming=False
    )
    corpus = Corpus(cfg)
    # Route each named subset to its own file.
    monkeypatch.setattr(
        corpus, "load_subset", lambda s: _load(jsonl_corpus[s]),
    )
    docs = list(corpus)
    assert corpus.stats["a"].repeat == 5 and corpus.stats["b"].repeat == 2
    assert len(docs) == 30 * 5 + 5 * 2


def test_missing_text_column(jsonl_corpus):
    with pytest.raises(ValueError, match="content"):
        list(Corpus(make(jsonl_corpus, text_column="content", streaming=False)))


def test_helpers():
    assert tier_factor(10, [[50, 3], [150, 2]]) == 3
    assert tier_factor(100, [[50, 3], [150, 2]]) == 2
    assert tier_factor(1000, [[50, 3], [150, 2]]) == 1
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]


def _load(path):
    from datasets import load_dataset

    return load_dataset("json", data_files=path, split="train").select_columns(["text"])
