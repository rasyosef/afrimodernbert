# pretrainer

A CLI to pretrain **ModernBERT**, **RoBERTa** or **BERT** encoders from scratch.

Pipeline (built incrementally):

1. **Tokenizer**: `pretrainer tokenizer train` ✅
2. Packed, tokenized training data at several context lengths (128 / 512 / 1024 / ...) 🚧
3. Model initialization from a default or custom Hugging Face config 🚧
4. Pretraining (MLM) 🚧

## Install

Use a fresh virtual environment (needs Python ≥ 3.10 and `transformers` ≥ 4.48):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

## Train a tokenizer

The default dataset is [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), **streamed**, so nothing is downloaded up front. Pick languages with `--subsets` (alias `--languages`):

```bash
pretrainer tokenizer train --subsets swh_Latn,amh_Ethi,hau_Latn --vocab-size 32768 --max-docs 100000
```

This starts from the ModernBERT tokenizer: it keeps the normalizer, byte-level BPE pre-tokenizer, special tokens and `[CLS] ... [SEP]` post-processor, and learns a new vocabulary on your data. For a RoBERTa tokenizer (`<s> ... </s>`), add `--model-type roberta`. For an original BERT WordPiece tokenizer (`[CLS] ... [SEP]`, `##` subwords), add `--model-type bert` (cased) or `--model-type bert-uncased`.

> **Note:** `bert-uncased` lowercases text **and strips accents/diacritics** (e.g. Yoruba tone marks `ẹ ọ́`). For multilingual data, use `bert` (cased).

To reuse any other tokenizer's pipeline, use `--base-tokenizer <hf-id-or-path>`.

The output directory (default `./tokenizer`) contains:

| file | what |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, ... | load with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config, which can be re-run with `--config` |
| `training_stats.json` | docs and repeats per subset, final vocab size, special-token ids, a sample tokenization |

### Configuration

Every option can come from an HF-style JSON config, and CLI flags override it:

```bash
pretrainer tokenizer train --print-config > my_tokenizer.json   # dump a full template
pretrainer tokenizer train -c my_tokenizer.json                 # run it
pretrainer tokenizer train -c my_tokenizer.json --vocab-size 50368 -o out/tok50k   # override
```

Precedence: **CLI flags > JSON config > built-in defaults** (plus the `model_type` preset for `base_tokenizer` and `model_max_length`).

`examples/afrimodernbert_tokenizer.json` reproduces the AfriModernBERT tokenizer: 16 African languages, at most 450k docs each, small languages upsampled by size tier, 65,024 vocab.

```bash
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

<details>
<summary>All config keys</summary>

| key | default | description |
|---|---|---|
| `model_type` | `modernbert` | preset: `modernbert` (ModernBERT-base, BPE, 8192 len), `roberta` (roberta-base, BPE, 512), `bert` (bert-base-cased, WordPiece, 512) or `bert-uncased` (bert-base-uncased, WordPiece, 512; lowercases and strips accents) |
| `base_tokenizer` | preset | tokenizer whose pipeline/specials are reused |
| `vocab_size` | `50368` | target vocab size; multiples of 64 are GPU-friendly |
| `min_frequency` | `2` | minimum pair frequency for a merge |
| `model_max_length` | preset | max length stored in the tokenizer |
| `new_special_tokens` | `[]` | extra special tokens |
| `batch_size` | `1000` | docs per batch fed to the trainer |
| `output_dir` | `tokenizer` | where to save |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | upload after training |
| `dataset.path` | `HuggingFaceFW/fineweb-2` | HF dataset id, or `text`/`json`/`parquet`/`csv` with `data_files` |
| `dataset.subsets` | `null` | dataset configs (languages) to mix |
| `dataset.data_files` | `null` | local/remote files for builder datasets |
| `dataset.split` / `dataset.text_column` | `train` / `text` | |
| `dataset.streaming` | `true` | stream instead of downloading |
| `dataset.max_docs_per_subset` | `null` | randomly sample at most N docs per subset |
| `dataset.repeat` | `{}` | explicit upsampling, e.g. `{"lug_Latn": 3}` (wins over tiers) |
| `dataset.upsample_tiers` | `[]` | `[[threshold, factor], ...]`: subsets with fewer than `threshold` docs are repeated `factor` times; first match wins |
| `dataset.shuffle_buffer_size` | `10000` | streaming shuffle buffer (used when capping) |
| `dataset.max_chars_per_doc` | `null` | truncate long docs |
| `dataset.num_proc` | `null` | processes for non-streaming downloads |
| `dataset.seed` | `42` | shuffle seed |

</details>

### Local data

```bash
pretrainer tokenizer train --dataset text --data-files "corpus/*.txt" --vocab-size 16384
pretrainer tokenizer train --dataset json --data-files data.jsonl --text-column content
```

### Publishing

Log in once with `huggingface-cli login`, or set `HF_TOKEN`. Then either:

```bash
pretrainer tokenizer train ... --push-to-hub --hub-repo-id you/my-tokenizer [--private]
pretrainer tokenizer push ./tokenizer you/my-tokenizer
```

## Development

```bash
pip install -e ".[dev]"
pytest                 # all tests (network tests download base tokenizers)
pytest -m "not network"
```
