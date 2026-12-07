# CLAUDE.md

`pretrainer` is a Typer CLI for pretraining ModernBERT / RoBERTa / BERT encoders from scratch.

Pipeline status:
1. Tokenizer training (`pretrainer tokenizer train`): done
2. Packed, tokenized data at several context lengths (128 / 512 / 1024 / ...): planned
3. Model init from a default or custom HF config: planned
4. MLM pretraining: planned

## Commands

```bash
pip install -e ".[dev]"
pytest                    # all tests
pytest -m "not network"   # skip tests that download base tokenizers
```

## Layout (`src/pretrainer/`)

- `cli/__init__.py`: root Typer app, logging setup (`-v` for debug)
- `cli/tokenizer.py`: `train` and `push` commands. Flags build a nested overrides dict, filtered by `_drop_none`, then `TokenizerTrainingConfig.update(overrides).resolved()`.
- `config.py`: dataclass configs on `BaseConfig` (`from_dict`, `from_json_file`, `to_json_file`, `update`), plus `deep_merge`
- `presets.py`: `PRESETS`, the per-`model_type` `base_tokenizer` / `model_max_length` defaults
- `data/corpus.py`: `Corpus`, which loads subsets (streamed by default), caps, shuffles, upsamples and collects per-subset stats
- `tokenizer/train.py`: `train_tokenizer`, which reuses a base fast tokenizer's pipeline through `train_new_from_iterator`
- `hub.py`: `push_folder_to_hub`

## Conventions

- Precedence is **CLI flags > JSON config > dataclass defaults**. `resolved()` fills `base_tokenizer` / `model_max_length` from the preset when they are null.
- Unknown config keys raise an error with a "did you mean" hint. Don't silently ignore keys.
- `repeat` and `data_files` are replaced whole, not deep-merged (`_ATOMIC_DICT_FIELDS`).
- Validation that needs no I/O goes in `__post_init__`. Validation that only matters when loading data goes in `DatasetConfig.check_ready()`.
- Keep heavy imports (`datasets`, `transformers`) inside functions so the CLI starts fast.
- A new option needs three things: a config field, a CLI flag that defaults to `None`, and an entry in the overrides dict in `cli/tokenizer.py`.
- Upsampling: each subset is iterated once to count docs, then replayed. Explicit `repeat` wins over `upsample_tiers`, and the first matching tier applies.
- BPE tokenizers get `clean_up_tokenization_spaces = False`, because cleanup corrupts decoding.
- `vocab_size` should be a multiple of 64 (a warning is logged otherwise).
- `bert-uncased` lowercases and strips diacritics (e.g. Yoruba tone marks). Prefer `bert` (cased) for multilingual data.

## Tokenizer output directory

| file | what |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, ... | loadable with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; can be re-run with `-c` |
| `training_stats.json` | docs/repeats per subset, final vocab size, special-token ids, sample tokenization |

## Config keys (`TokenizerTrainingConfig`)

| key | default | description |
|---|---|---|
| `model_type` | `modernbert` | `modernbert` (BPE, 8192), `roberta` (BPE, 512), `bert` (WordPiece cased, 512), `bert-uncased` |
| `base_tokenizer` | preset | tokenizer whose pipeline/specials are reused |
| `vocab_size` | `50368` | target vocab size |
| `min_frequency` | `2` | minimum pair frequency for a merge |
| `model_max_length` | preset | max length stored in the tokenizer |
| `new_special_tokens` | `[]` | extra special tokens |
| `batch_size` | `1000` | docs per batch fed to the trainer |
| `output_dir` | `tokenizer` | where to save |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | upload after training |
| `dataset.path` | `HuggingFaceFW/fineweb-2` | HF dataset id, or `text`/`json`/`parquet`/`csv` with `data_files` |
| `dataset.subsets` | `null` | dataset configs (languages) to mix; required for fineweb-2 |
| `dataset.data_files` | `null` | files for builder datasets |
| `dataset.split` / `dataset.text_column` | `train` / `text` | |
| `dataset.streaming` | `true` | stream instead of downloading |
| `dataset.max_docs_per_subset` | `null` | sample at most N docs per subset |
| `dataset.repeat` | `{}` | explicit upsampling, e.g. `{"lug_Latn": 3}` |
| `dataset.upsample_tiers` | `[]` | `[[threshold, factor], ...]`: fewer than `threshold` docs → repeat `factor`x |
| `dataset.shuffle_buffer_size` | `10000` | streaming shuffle buffer (used when capping) |
| `dataset.max_chars_per_doc` | `null` | truncate long docs |
| `dataset.num_proc` | `null` | processes for non-streaming downloads |
| `dataset.seed` | `42` | shuffle seed |

`examples/afrimodernbert_tokenizer.json` reproduces the AfriModernBERT tokenizer.

## Testing

- `tests/conftest.py` has a `jsonl_corpus` fixture: tiny local JSONL subsets, so no network is needed.
- Mark tests that need internet with `@pytest.mark.network`.
