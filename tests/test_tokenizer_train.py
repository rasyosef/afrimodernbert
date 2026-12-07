import json

import pytest
from typer.testing import CliRunner

from pretrainer.cli import app

runner = CliRunner()


def test_print_config_applies_overrides(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"vocab_size": 1000, "dataset": {"subsets": ["a"]}}))
    result = runner.invoke(
        app,
        ["tokenizer", "train", "-c", str(cfg_path), "--vocab-size", "2048",
         "--repeat", "a=2", "--upsample-tiers", "50_000:3,150000:2", "--print-config"],
    )
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.output)
    assert cfg["vocab_size"] == 2048
    assert cfg["dataset"]["subsets"] == ["a"]
    assert cfg["dataset"]["repeat"] == {"a": 2}
    assert cfg["dataset"]["upsample_tiers"] == [[50000, 3], [150000, 2]]
    assert cfg["base_tokenizer"] == "answerdotai/ModernBERT-base"


def test_bad_config_is_reported(tmp_path):
    result = runner.invoke(app, ["tokenizer", "train", "--max-docs", "0", "--print-config"])
    assert result.exit_code != 0


@pytest.mark.network
@pytest.mark.parametrize("model_type", ["modernbert", "roberta", "bert", "bert-uncased"])
def test_train_end_to_end(tmp_path, jsonl_corpus, model_type):
    from transformers import AutoTokenizer

    out = tmp_path / "tok"
    result = runner.invoke(
        app,
        ["tokenizer", "train", "--model-type", model_type, "--dataset", "json",
         "--data-files", jsonl_corpus["a"], "--vocab-size", "300", "--min-frequency", "1",
         "--model-max-length", "128", "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    tok = AutoTokenizer.from_pretrained(out)
    assert tok.model_max_length == 128
    assert tok.mask_token is not None
    assert (out / "pretrainer_tokenizer_config.json").exists()
    stats = json.loads((out / "training_stats.json").read_text(encoding="utf-8"))
    assert stats["total_docs"] == 30
    if model_type.startswith("bert"):
        assert stats["tokenizer_model"] == "WordPiece"
        ids = tok("a document number 7")["input_ids"]
        assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
        assert any(t.startswith("##") for t in tok.get_vocab())
    else:
        assert stats["tokenizer_model"] == "BPE"
