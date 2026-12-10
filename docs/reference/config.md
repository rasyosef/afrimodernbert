# Config keys

Every key can be set in a JSON config file (`-c`). Most also have a CLI flag. Precedence is **flags > config file > defaults**. See [Config files](../guide/config-files.md).

## `tokenizer train` (`TokenizerTrainingConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `model_type` | `--model-type` | `modernbert` | `modernbert`, `roberta`, `bert` or `bert-uncased` ([presets](../guide/tokenizers.md#model-types)) |
| `base_tokenizer` | `--base-tokenizer` | preset | tokenizer (Hub id or path) whose pipeline and special tokens are reused |
| `vocab_size` | `--vocab-size` | `50368` | target vocabulary size; use a multiple of 64 |
| `min_frequency` | `--min-frequency` | `2` | minimum pair frequency for a merge |
| `model_max_length` | `--model-max-length` | preset | max sequence length stored in the tokenizer |
| `new_special_tokens` | `--special-tokens` | `[]` | extra special tokens (comma-separated on the CLI) |
| `batch_size` | `--batch-size` | `1000` | documents per batch fed to the trainer |
| `dataset` | *see below* | | the [dataset section](#dataset-section) |
| `output_dir` | `-o`, `--output-dir` | `tokenizer` | where to save |
| `push_to_hub` | `--push-to-hub` | `false` | upload after training |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-tokenizer`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## `data prepare` (`DataPrepConfig`)

| Key | Flag | Default | Description |
|---|---|---|---|
| `tokenizer` | `--tokenizer` | `tokenizer` | trained tokenizer folder or Hub id |
| `chunk_sizes` | `--chunk-sizes` | `[512]` | tokens per example; one dataset per size (`"128,512"` is also accepted) |
| `add_special_tokens` | `--add-special-tokens` / `--no-add-special-tokens` | `true` | wrap each document in the tokenizer's special tokens |
| `validation_size` | `--validation-size` | `0.0` | fraction of chunks held out, in `[0, 1)` |
| `dataset` | *see below* | | the [dataset section](#dataset-section) |
| `batch_size` | `--batch-size` | `1000` | documents per tokenize/pack batch |
| `num_proc` | `--num-proc` | `null` | processes for tokenizing and packing |
| `output_dir` | `-o`, `--output-dir` | `data` | where to save |
| `cache_dir` | `--cache-dir` | `null` | scratch folder for intermediate Arrow files (system temp by default) |
| `push_to_hub` | `--push-to-hub` | `false` | upload; one Hub dataset repo with one config `chunk_<size>` per size |
| `hub_repo_id` | `--hub-repo-id` | `null` | e.g. `user/my-data`; required with `push_to_hub` |
| `hub_private` | `--private` / `--public` | `false` | visibility of a new repo |

## Dataset section

Both commands share the `dataset` section (`DatasetConfig`):

| Key | Flag | Default | Description |
|---|---|---|---|
| `dataset.path` | `--dataset` | `HuggingFaceFW/fineweb-2` | Hub dataset id, or `text` / `json` / `parquet` / `csv` with `data_files` |
| `dataset.subsets` | `--subsets`, `--languages` | `null` | dataset configs (languages) to mix; required for FineWeb-2 |
| `dataset.data_files` | `--data-files` (repeatable) | `null` | files or globs for builder datasets; replaced whole, not merged |
| `dataset.split` | `--split` | `train` | |
| `dataset.text_column` | `--text-column` | `text` | |
| `dataset.streaming` | `--streaming` / `--no-streaming` | `true` | stream instead of downloading |
| `dataset.max_docs_per_subset` | `--max-docs` | `null` | sample at most N documents per subset |
| `dataset.repeat` | `--repeat` | `{}` | explicit upsampling, e.g. `{"lug_Latn": 3}` (CLI: `lug_Latn=3`); replaced whole |
| `dataset.upsample_tiers` | `--upsample-tiers` | `[]` | `[[threshold, factor], ...]` (CLI: `50000:3,150000:2`) |
| `dataset.shuffle_buffer_size` | — | `10000` | streaming shuffle buffer, used when capping |
| `dataset.max_chars_per_doc` | `--max-chars-per-doc` | `null` | truncate long documents |
| `dataset.num_proc` | `--num-proc` (tokenizer) / `--download-num-proc` (data) | `null` | processes for non-streaming downloads |
| `dataset.seed` | `--seed` | `42` | shuffle seed |
