# Choosing your data

`tokenizer train` and `data prepare` share the same dataset options, so you can train the tokenizer and prepare the pretraining data from exactly the same mix.

## FineWeb-2 (default)

By default, pretrainer streams [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), a large multilingual web corpus. It has one subset per language and script, and you must name at least one with `--subsets` (alias `--languages`):

```bash
pretrainer tokenizer train --subsets swh_Latn,amh_Ethi,hau_Latn,yor_Latn
```

If you leave out `--subsets`, pretrainer stops with an error that points you to the list of codes.

## Any Hub dataset

`--dataset` takes any Hub dataset id. `--subsets` picks its configs, if it has any. `--split` (default `train`) picks the split, and `--text-column` (default `text`) names the column that holds the text.

```bash
pretrainer tokenizer train --dataset wikimedia/wikipedia --subsets 20231101.sw,20231101.am
pretrainer data prepare --dataset some-org/corpus --split train --text-column content
```

## Local files

Use a builder name (`text`, `json`, `parquet` or `csv`) as `--dataset`, and pass files or globs with `--data-files`. You can repeat `--data-files`:

=== "Plain text"

    ```bash
    # one document per line
    pretrainer tokenizer train --dataset text --data-files "corpus/*.txt"
    ```

=== "JSON Lines"

    ```bash
    pretrainer tokenizer train --dataset json --data-files data.jsonl --text-column content
    ```

=== "Parquet"

    ```bash
    pretrainer data prepare --dataset parquet \
        --data-files shard-00.parquet --data-files shard-01.parquet
    ```

=== "Config file"

    ```json
    {
      "dataset": {
        "path": "json",
        "data_files": {"train": ["data/a.jsonl", "data/b.jsonl"]},
        "text_column": "content"
      }
    }
    ```

!!! tip "`data_files` formats"
    `data_files` accepts the same values as `datasets.load_dataset`: a single path or glob, a list, or a `{split: files}` mapping. In a config file it is replaced whole, not merged.

## Streaming vs. downloading

By default, `--streaming` is on: data is read on the fly, and nothing is cached on disk except what `data prepare` writes. Use `--no-streaming` to download the dataset first, which is faster when you reuse it. Add `--num-proc` (in `tokenizer train`) or `--download-num-proc` (in `data prepare`) to parallelize the download.

## Sampling

| Flag | Effect |
|---|---|
| `--max-docs N` | take at most N **random** documents from each subset |
| `--seed N` | the shuffle seed (default 42); the same seed gives the same sample |
| `--max-chars-per-doc N` | truncate every document to N characters |

When streaming, random sampling uses a shuffle buffer of 10,000 documents (`dataset.shuffle_buffer_size` in a config file). Empty documents are skipped.

## Upsampling low-resource languages

In a multilingual mix, large languages dominate. Upsampling **replays** the smaller subsets several times. A subset is first read once to count its documents, then replayed the same way, so the copies are identical.

### Exact factors: `--repeat`

```bash
pretrainer tokenizer train --subsets swh_Latn,lug_Latn,gaz_Latn --repeat lug_Latn=3,gaz_Latn=2
```

Every subset named in `--repeat` must also appear in `--subsets`.

### By size: `--upsample-tiers`

```bash
pretrainer tokenizer train --subsets swh_Latn,lug_Latn,gaz_Latn --max-docs 450000 \
    --upsample-tiers 50000:3,150000:2
```

Read `THRESHOLD:FACTOR` as "fewer than THRESHOLD documents → repeat FACTOR times". Tiers are checked **in order and the first match wins**, so list them from smallest to largest threshold. In the example above:

| Docs in the subset | Repeat |
|---|---|
| fewer than 50,000 | 3× |
| 50,000 – 149,999 | 2× |
| 150,000 or more | 1× |

You can write thresholds with underscores (`50_000:3`).

!!! note "Precedence"
    An explicit `--repeat` for a subset always wins over `--upsample-tiers`.

The summary table and the stats file show the final `docs` and `repeat` for each subset.
