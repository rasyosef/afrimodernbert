# pretrainer

**pretrainer** is a command-line tool for pretraining **ModernBERT**, **RoBERTa** and **BERT** encoder models from scratch, on any language and any text corpus. It was built to train [AfriModernBERT](examples/afrimodernbert.md) on 16 African languages, and it works just as well with your own data.

Each step is one command. You can configure it with flags or a JSON file that you can reproduce later, and it works with the Hugging Face Hub at every stage.

## The pipeline

```mermaid
flowchart LR
    A[Raw text<br/>FineWeb-2 or your files] --> B["pretrainer tokenizer train"]
    B --> C[(Tokenizer)]
    C --> D["pretrainer data prepare"]
    A --> D
    D --> E[(Packed datasets<br/>chunk_128, chunk_512, ...)]
    E -.-> F["Model init + MLM pretraining<br/>(coming soon)"]
```

| Step | Command | Status |
|---|---|---|
| 1. Train a tokenizer | [`pretrainer tokenizer train`](guide/tokenizers.md) | :material-check: available |
| 2. Tokenize and pack the training data | [`pretrainer data prepare`](guide/data-preparation.md) | :material-check: available |
| 3. Initialize a model from a config | — | [planned](roadmap.md) |
| 4. MLM pretraining | — | [planned](roadmap.md) |

## Quick start in three commands

```bash
pip install git+https://github.com/rasyosef/afrimodernbert.git

pretrainer tokenizer train --subsets swh_Latn,amh_Ethi,hau_Latn --vocab-size 32768 --max-docs 100000

pretrainer data prepare --tokenizer ./tokenizer --subsets swh_Latn,amh_Ethi,hau_Latn \
    --chunk-sizes 128,512 --validation-size 0.01
```

You now have a tokenizer in `./tokenizer` and packed datasets in `./data/chunk_128` and `./data/chunk_512`, ready for pretraining. The [Quickstart](getting-started/quickstart.md) walks through each step.

## Features

- **Three architectures.** Presets for `modernbert` (BPE, 8192 tokens), `roberta` (BPE, 512) and `bert` / `bert-uncased` (WordPiece, 512). Each preset reuses the original model's tokenizer pipeline and special tokens.
- **Any data source.** Stream [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by language without downloading it, use any Hub dataset, or point at local `text` / `json` / `parquet` / `csv` files.
- **Balance a mix of languages.** Cap the number of documents per language and upsample low-resource languages by an exact factor or by size tiers.
- **Several context lengths from one pass.** Tokenize once and pack into several chunk sizes, such as 128, 512 and 1024.
- **Reproducible runs.** Every run saves its fully resolved config, and you can re-run it with `-c`.
- **Hub integration.** Push tokenizers and datasets to the Hugging Face Hub with one flag.

## Where to go next

<div class="grid cards" markdown>

- :material-download: **[Installation](getting-started/installation.md)**: install the CLI and log in to the Hub.
- :material-rocket-launch: **[Quickstart](getting-started/quickstart.md)**: go from raw text to packed pretraining data.
- :material-book-open-variant: **[User guide](guide/tokenizers.md)**: learn every option and the reasons behind the defaults.
- :material-console: **[CLI reference](reference/cli.md)**: look up every command and flag.

</div>
