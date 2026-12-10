# Output files

## Tokenizer folder

Written by `pretrainer tokenizer train` to `output_dir` (default `tokenizer/`).

| File | What it is |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, … | the tokenizer; load it with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; re-run it with `-c` |
| `training_stats.json` | statistics about the training run (see below) |

### `training_stats.json`

```json
{
  "tokenizer_model": "BPE",
  "vocab_size": 32768,
  "vocab_size_padded_to_64": 32768,
  "special_tokens": {
    "cls_token": {"token": "[CLS]", "id": 1},
    "sep_token": {"token": "[SEP]", "id": 2},
    "...": "..."
  },
  "model_max_length": 8192,
  "total_docs": 300000,
  "subsets": [
    {"subset": "swh_Latn", "docs": 100000, "repeat": 1, "chars": 412345678}
  ],
  "training_seconds": 312.4,
  "sample": {"text": "…", "tokens": ["…"]}
}
```

The ids and numbers above are illustrative.

| Field | Meaning |
|---|---|
| `tokenizer_model` | backend algorithm: `BPE` or `WordPiece` |
| `vocab_size` | final vocabulary size, including special tokens |
| `vocab_size_padded_to_64` | the size rounded up to a multiple of 64, which is the embedding size to use |
| `special_tokens` | each special token and its id |
| `total_docs` | documents seen, counting repeats |
| `subsets[]` | for each subset: unique `docs`, `repeat` factor, and `chars` (including repeats) |
| `sample` | the first 300 characters of the corpus and their first 64 tokens |

## Data folder

Written by `pretrainer data prepare` to `output_dir` (default `data/`).

| Path | What it is |
|---|---|
| `chunk_<size>/` | a `DatasetDict` (`train`, plus `validation` if requested) with one column, `input_ids` (int32, length `size`); load it with `datasets.load_from_disk` |
| `pretrainer_data_config.json` | the resolved config; re-run it with `-c` |
| `data_stats.json` | statistics about the run (see below) |

### `data_stats.json`

```json
{
  "tokenizer": "./tokenizer",
  "vocab_size": 32768,
  "add_special_tokens": true,
  "total_docs": 300000,
  "total_tokens": 145678901,
  "subsets": [
    {"subset": "swh_Latn", "docs": 100000, "repeat": 1, "chars": 412345678}
  ],
  "chunk_sizes": {
    "512": {
      "chunks": {"train": 281682, "validation": 2845},
      "packed_tokens": 145678848,
      "dropped_tokens": 53,
      "path": "data/chunk_512"
    }
  },
  "seconds": 845.2
}
```

| Field | Meaning |
|---|---|
| `total_tokens` | tokens after tokenization, including special tokens, before packing |
| `chunk_sizes.<size>.chunks` | number of examples in each split |
| `chunk_sizes.<size>.packed_tokens` | tokens kept: total chunks × size |
| `chunk_sizes.<size>.dropped_tokens` | tokens lost to the tail of each batch |
