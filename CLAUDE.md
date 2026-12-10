# CLAUDE.md

`pretrainer` is a Typer CLI for pretraining ModernBERT / RoBERTa / BERT encoders from scratch.

Pipeline status:
1. Tokenizer training (`pretrainer tokenizer train`): done
2. Packed, tokenized data at one or more context lengths (`pretrainer data prepare`): done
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
- `cli/_common.py`: shared CLI helpers (`_csv`, `_parse_repeat`, `_parse_tiers`, `_drop_none`), `Annotated` option types for the dataset/output flags, `dataset_overrides(...)`, `subset_table(...)`
- `cli/tokenizer.py`: `train` and `push` commands. Flags build a nested overrides dict, filtered by `_drop_none`, then `TokenizerTrainingConfig.update(overrides).resolved()`.
- `cli/data.py`: `prepare` command, same pattern with `DataPrepConfig`. The download `dataset.num_proc` is `--download-num-proc` here; `--num-proc` is for tokenize/pack.
- `config.py`: dataclass configs on `BaseConfig` (`from_dict`, `from_json_file`, `to_json_file`, `update`), plus `deep_merge`
- `presets.py`: `PRESETS`, the per-`model_type` `base_tokenizer` / `model_max_length` defaults
- `data/corpus.py`: `Corpus`, which loads subsets (streamed by default), caps, shuffles, upsamples and collects per-subset stats
- `data/pack.py`: `prepare_data`, which materializes the `Corpus` with `Dataset.from_generator` into a temp cache, tokenizes once, then packs (`pack_ids`) and saves one `DatasetDict` per chunk size
- `tokenizer/train.py`: `train_tokenizer`, which reuses a base fast tokenizer's pipeline through `train_new_from_iterator`
- `hub.py`: `push_folder_to_hub`

## Conventions

- Precedence is **CLI flags > JSON config > dataclass defaults**. `resolved()` fills `base_tokenizer` / `model_max_length` from the preset when they are null.
- Unknown config keys raise an error with a "did you mean" hint. Don't silently ignore keys.
- `repeat` and `data_files` are replaced whole, not deep-merged (`_ATOMIC_DICT_FIELDS`).
- Validation that needs no I/O goes in `__post_init__`. Validation that only matters when loading data goes in `DatasetConfig.check_ready()`.
- Keep heavy imports (`datasets`, `transformers`) inside functions so the CLI starts fast.
- A new option needs three things: a config field, a CLI flag that defaults to `None`, and an entry in the overrides dict in the command's `cli/*.py` (dataset flags: `cli/_common.py`). Then document it: add it to `docs/reference/config.md` and the relevant `docs/guide/*.md` page, and regenerate `docs/reference/cli.md` (see Docs).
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

## Data preparation (`DataPrepConfig`)

Packing: each doc is tokenized with the tokenizer's specials (`[CLS] … [SEP]` / `<s> … </s>`), docs are concatenated and cut into exact `chunk_size` blocks. No padding and no attention mask; the tail of each `map` batch (< `chunk_size` tokens) is dropped. Chunks are shuffled with `dataset.seed`, and validation is held out at the chunk level (with upsampling, repeated docs can land in both splits).

| key | default | description |
|---|---|---|
| `tokenizer` | `tokenizer` | trained tokenizer folder or Hub id |
| `chunk_sizes` | `[512]` | tokens per example; one dataset per size (`"128,512"` also accepted) |
| `add_special_tokens` | `true` | wrap each doc in the tokenizer's specials |
| `validation_size` | `0.0` | fraction of chunks held out, in `[0, 1)` |
| `dataset` | `DatasetConfig()` | same keys as the tokenizer config |
| `batch_size` | `1000` | docs per tokenize/pack batch |
| `num_proc` | `null` | processes for tokenize/pack |
| `output_dir` | `data` | |
| `cache_dir` | `null` | scratch dir for intermediate Arrow files (system temp by default; keep it short on Windows) |
| `push_to_hub` / `hub_repo_id` / `hub_private` | `false` / `null` / `false` | one Hub dataset repo, one config `chunk_<size>` per size |

Output directory:

| path | what |
|---|---|
| `chunk_<size>/` | `DatasetDict` (`train`, optionally `validation`) with an `input_ids` column (int32); `load_from_disk` |
| `pretrainer_data_config.json` | the resolved config; can be re-run with `-c` |
| `data_stats.json` | per-subset docs/repeats, total tokens, chunks and dropped tokens per size |

## Docs

MkDocs Material site in `docs/` (config: `mkdocs.yml`), deployed to https://rasyosef.github.io/afrimodernbert/ by `.github/workflows/docs.yml` on pushes to `main` (GitHub Pages source: GitHub Actions).

```bash
pip install -e ".[docs]"
mkdocs serve                  # live preview at http://127.0.0.1:8000
typer pretrainer.cli utils docs --name pretrainer --title "CLI reference" --output docs/reference/cli.md
mkdocs build --strict         # what CI runs; broken links fail the build
```

`docs/reference/cli.md` is generated (CI regenerates it before building); don't edit it by hand.

## Testing

- `tests/conftest.py` has a `jsonl_corpus` fixture (tiny local JSONL subsets) and a `local_tokenizer` fixture (offline word-level tokenizer with `[CLS] $A [SEP]`), so no network is needed.
- Mark tests that need internet with `@pytest.mark.network`.
