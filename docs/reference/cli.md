# CLI reference

pretrainer: pretrain ModernBERT, RoBERTa or BERT encoders from scratch.

**Usage**:

```console
$ pretrainer [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `-v, --verbose`: Debug logging.
* `--version`: Show version and exit.
* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `tokenizer`: Train and publish tokenizers.
* `data`: Tokenize and pack pretraining data.

## `pretrainer tokenizer`

Train and publish tokenizers.

**Usage**:

```console
$ pretrainer tokenizer [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `train`: Train a new tokenizer on a (streamed)...
* `push`: Upload a trained tokenizer folder to the...

### `pretrainer tokenizer train`

Train a new tokenizer on a (streamed) dataset, fineweb-2 by default.

Example: pretrainer tokenizer train --subsets swh_Latn,amh_Ethi --vocab-size 32768 --max-docs 100000

**Usage**:

```console
$ pretrainer tokenizer train [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--model-type <str>`: Architecture preset: modernbert | roberta | bert | bert-uncased.
* `--base-tokenizer <str>`: Tokenizer (HF id or path) whose pipeline/specials to reuse. Default: from preset.
* `--vocab-size <int>`: Target vocabulary size.
* `--min-frequency <int>`: Minimum pair frequency for a merge.
* `--model-max-length <int>`: Max sequence length stored in the tokenizer. Default: from preset.
* `--special-tokens <str>`: Comma-separated extra special tokens to add.
* `--batch-size <int>`: Documents per batch fed to the trainer.
* `--dataset <str>`: HF dataset id, or text/json/parquet/csv with --data-files.
* `--subsets, --languages <str>`: Comma-separated dataset configs, e.g. swh_Latn,amh_Ethi.
* `--data-files <list[str]>`: Data file(s)/glob(s) for builder datasets. Repeatable.
* `--split <str>`: Dataset split.
* `--text-column <str>`: Column holding the text.
* `--max-docs <int>`: Max documents per subset (randomly sampled).
* `--repeat <str>`: Upsample subsets: lug_Latn=3,gaz_Latn=2.
* `--upsample-tiers <str>`: Upsample by size: 50000:3,150000:2 (fewer than 50k docs -&gt; 3x, ...).
* `--max-chars-per-doc <int>`: Truncate documents to this many characters.
* `--streaming / --no-streaming`: Stream data instead of downloading it.
* `--num-proc <int>`: Processes for non-streaming downloads.
* `--seed <int>`: Shuffle seed.
* `-o, --output-dir <str>`
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub repo, e.g. user/my-tokenizer.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.

### `pretrainer tokenizer push`

Upload a trained tokenizer folder to the Hugging Face Hub.

**Usage**:

```console
$ pretrainer tokenizer push [OPTIONS] {local_dir} {repo_id}
```

**Arguments**:

* `local_dir <dir>`: Saved tokenizer folder.  [required]
* `repo_id <str>`: Hub repo, e.g. user/my-tokenizer.  [required]

**Options**:

* `--private / --public`: Hub repo visibility.  [default: public]
* `--help`: Show this message and exit.

## `pretrainer data`

Tokenize and pack pretraining data.

**Usage**:

```console
$ pretrainer data [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `prepare`: Tokenize a (streamed) dataset and pack it...

### `pretrainer data prepare`

Tokenize a (streamed) dataset and pack it into fixed-length chunks, one dataset per size.

Example: pretrainer data prepare --tokenizer ./tokenizer --subsets swh_Latn,amh_Ethi --chunk-sizes 128,512

**Usage**:

```console
$ pretrainer data prepare [OPTIONS]
```

**Options**:

* `-c, --config <file>`: JSON config file. CLI flags override its values.
* `--tokenizer <str>`: Trained tokenizer: local folder or Hub id. Default: ./tokenizer.
* `--chunk-sizes <str>`: Comma-separated tokens per example, e.g. 128,512,1024. Default: 512.
* `--add-special-tokens / --no-add-special-tokens`: Wrap each document in the tokenizer&#x27;s specials ([CLS] ... [SEP]).
* `--validation-size <float>`: Fraction of chunks held out as a validation split.
* `--batch-size <int>`: Documents per tokenize/pack batch.
* `--num-proc <int>`: Processes for tokenizing and packing.
* `--dataset <str>`: HF dataset id, or text/json/parquet/csv with --data-files.
* `--subsets, --languages <str>`: Comma-separated dataset configs, e.g. swh_Latn,amh_Ethi.
* `--data-files <list[str]>`: Data file(s)/glob(s) for builder datasets. Repeatable.
* `--split <str>`: Dataset split.
* `--text-column <str>`: Column holding the text.
* `--max-docs <int>`: Max documents per subset (randomly sampled).
* `--repeat <str>`: Upsample subsets: lug_Latn=3,gaz_Latn=2.
* `--upsample-tiers <str>`: Upsample by size: 50000:3,150000:2 (fewer than 50k docs -&gt; 3x, ...).
* `--max-chars-per-doc <int>`: Truncate documents to this many characters.
* `--streaming / --no-streaming`: Stream data instead of downloading it.
* `--download-num-proc <int>`: Processes for non-streaming downloads.
* `--seed <int>`: Shuffle seed.
* `-o, --output-dir <str>`
* `--cache-dir <str>`: Scratch dir for intermediate files (deleted afterwards). Default: system temp.
* `--push-to-hub / --no-push-to-hub`: Upload the result to the HF Hub.
* `--hub-repo-id <str>`: Hub dataset repo, e.g. user/my-data. Each chunk size becomes a config.
* `--private / --public`: Hub repo visibility.
* `--print-config`: Print the resolved config as JSON and exit.
* `--help`: Show this message and exit.
