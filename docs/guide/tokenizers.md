# Training a tokenizer

```bash
pretrainer tokenizer train [OPTIONS]
```

pretrainer does not build a tokenizer from nothing. It takes a **base tokenizer**, such as ModernBERT's, and **retrains its vocabulary** on your corpus with `train_new_from_iterator`. The new tokenizer keeps everything about the base except the vocabulary: normalizer, pre-tokenizer, special tokens and post-processor. So it behaves exactly like the original model's tokenizer, only for your languages.

## Model types

`--model-type` picks a preset. A preset supplies the base tokenizer and the maximum sequence length:

| `--model-type` | Algorithm | Base tokenizer | `model_max_length` | Special tokens |
|---|---|---|---|---|
| `modernbert` *(default)* | byte-level BPE | `answerdotai/ModernBERT-base` | 8192 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |
| `roberta` | byte-level BPE | `FacebookAI/roberta-base` | 512 | `<s> … </s>`, `<mask>`, `<pad>` |
| `bert` | WordPiece, cased | `google-bert/bert-base-cased` | 512 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |
| `bert-uncased` | WordPiece, uncased | `google-bert/bert-base-uncased` | 512 | `[CLS] … [SEP]`, `[MASK]`, `[PAD]` |

```bash
pretrainer tokenizer train --model-type roberta --subsets swh_Latn --vocab-size 32000
```

!!! warning "`bert-uncased` strips diacritics"
    The uncased BERT normalizer lowercases text **and removes accents**, so Yoruba tone marks, for example, are lost. For multilingual or diacritic-heavy text, use `bert` (cased). pretrainer logs a warning when you pick `bert-uncased`.

### Custom base tokenizer

`--base-tokenizer` overrides the preset with any **fast** tokenizer, given as a Hub id or a local path. The tokenizer must ship a `tokenizer.json`.

```bash
pretrainer tokenizer train --base-tokenizer FacebookAI/xlm-roberta-base --subsets swh_Latn
```

`--model-max-length` overrides the preset's maximum length. The tokenizer stores this value, and models built from it will use it.

## Vocabulary size

`--vocab-size` sets the size of the vocabulary. The default is `50368`, which is ModernBERT's.

- Use a **multiple of 64**. Embedding matrices whose size is a multiple of 64 run faster on GPUs, and pretrainer logs a warning otherwise. `training_stats.json` records both the real size and `vocab_size_padded_to_64`.
- Rough guide: 32k is a common size for a few languages. Larger multilingual models use 50k to 65k. AfriModernBERT uses 65,024 for 16 languages.
- The final vocab can be slightly smaller than requested if the corpus is too small to learn that many merges.

`--min-frequency` (default `2`) is the minimum number of times a pair must occur before it can become a merge.

## Extra special tokens

```bash
pretrainer tokenizer train --subsets swh_Latn --special-tokens "<lang_swh>,<lang_amh>"
```

The new tokens are added on top of the base tokenizer's own special tokens.

## Data options

The tokenizer reads data the same way `data prepare` does: FineWeb-2 by default, or any Hub dataset or local files, with per-language caps and upsampling. See [Choosing your data](datasets.md).

!!! tip "How much data?"
    A tokenizer does not need the whole corpus. A few hundred thousand documents per language is usually plenty. Cap each language with `--max-docs`, and upsample the small ones so they are not drowned out.

`--batch-size` (default `1000`) is the number of documents passed to the trainer at once. Lower it if you run out of memory with very long documents, or use `--max-chars-per-doc`.

## Output

The tokenizer goes to `--output-dir` (default `./tokenizer`):

| File | What it is |
|---|---|
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, … | the tokenizer, loadable with `AutoTokenizer.from_pretrained(dir)` |
| `pretrainer_tokenizer_config.json` | the fully resolved config; re-run it with `-c` |
| `training_stats.json` | docs and repeats per subset, final vocab size, special-token ids, a sample tokenization |

See [Output files](../reference/outputs.md#training_statsjson) for the stats format.

!!! note "BPE decoding"
    For BPE tokenizers (`modernbert`, `roberta`), pretrainer sets `clean_up_tokenization_spaces = False`. The cleanup step removes spaces before punctuation, which corrupts byte-level BPE output, so with it off, `decode(encode(text)) == text`.

## Examples

=== "Small test run"

    ```bash
    pretrainer tokenizer train --subsets swh_Latn --vocab-size 8192 --max-docs 5000 -o out/tok-test
    ```

=== "Several languages, balanced"

    ```bash
    pretrainer tokenizer train \
        --subsets swh_Latn,amh_Ethi,hau_Latn,lug_Latn \
        --vocab-size 50368 --max-docs 300000 \
        --upsample-tiers 50000:3,150000:2
    ```

=== "Local files, RoBERTa"

    ```bash
    pretrainer tokenizer train --model-type roberta \
        --dataset text --data-files "corpus/*.txt" --vocab-size 32000
    ```

=== "Train and push"

    ```bash
    pretrainer tokenizer train --subsets swh_Latn --push-to-hub --hub-repo-id you/swahili-tokenizer
    ```

Every flag is listed in the [CLI reference](../reference/cli.md#pretrainer-tokenizer-train).
