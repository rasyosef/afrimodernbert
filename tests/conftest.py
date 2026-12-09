import json

import pytest


@pytest.fixture
def jsonl_corpus(tmp_path):
    """Two tiny local 'subsets' as JSONL files: a.jsonl (30 docs), b.jsonl (5 docs)."""

    def write(name, n):
        path = tmp_path / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"text": f"{name} document number {i} " * 3, "id": i}) + "\n")
        return str(path)

    return {"a": write("a", 30), "b": write("b", 5)}


@pytest.fixture
def local_tokenizer(tmp_path):
    """A tiny word-level tokenizer with [CLS] $A [SEP] post-processing, built offline."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = ["a", "b", "document", "number"] + [str(i) for i in range(30)]
    vocab = {t: i for i, t in enumerate(specials + words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]", model_max_length=512,
    )
    out = tmp_path / "local_tok"
    fast.save_pretrained(str(out))
    return str(out)
