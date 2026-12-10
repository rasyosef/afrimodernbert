# pretrainer

[![docs](https://github.com/rasyosef/afrimodernbert/actions/workflows/docs.yml/badge.svg)](https://rasyosef.github.io/afrimodernbert/)

Pretrain ModernBERT, RoBERTa or BERT encoders from scratch. Right now it trains tokenizers and prepares packed pretraining data; MLM pretraining is coming next.

**Documentation: <https://rasyosef.github.io/afrimodernbert/>** (quickstart, user guide, CLI and config reference).

## Install

Requires Python 3.10+.

```bash
pip install git+https://github.com/rasyosef/afrimodernbert.git
```

## Train a tokenizer

```bash
pretrainer tokenizer train --subsets swh_Latn,amh_Ethi,hau_Latn --vocab-size 32768 --max-docs 100000
```

By default this streams [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and starts from the ModernBERT tokenizer. Use `--model-type roberta | bert | bert-uncased` for the other architectures. The result goes to `./tokenizer`:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("tokenizer")
```

Local files work too:

```bash
pretrainer tokenizer train --dataset text --data-files "corpus/*.txt"
pretrainer tokenizer train --dataset json --data-files data.jsonl --text-column content
```

## Prepare pretraining data

Tokenize a corpus with your trained tokenizer and pack it into fixed-length chunks (512 tokens by default):

```bash
pretrainer data prepare --tokenizer ./tokenizer --subsets swh_Latn,amh_Ethi,hau_Latn     --chunk-sizes 128,512,1024 --validation-size 0.01
```

Documents are wrapped in the tokenizer's special tokens, concatenated and cut into exact blocks, with no padding. Each size goes to its own folder (`data/chunk_128`, `data/chunk_512`, ...):

```python
from datasets import load_from_disk
ds = load_from_disk("data/chunk_512")   # DatasetDict with train / validation
```

`--tokenizer` takes a local folder or a Hub id (e.g. `answerdotai/ModernBERT-base`, or a tokenizer you pushed with `pretrainer tokenizer push`), and `--dataset` takes any Hub dataset id. It takes the same dataset flags as `tokenizer train` (`--max-docs`, `--repeat`, `--upsample-tiers`, ...). Add `--push-to-hub --hub-repo-id you/my-data` to upload every size as a config of one dataset repo.

## Config files

```bash
pretrainer tokenizer train --print-config > my.json         # full template
pretrainer tokenizer train -c my.json --vocab-size 50368    # flags override the file
```

To reproduce the AfriModernBERT tokenizer (16 African languages, 65k vocab):

```bash
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

The same works for `pretrainer data prepare --print-config` / `-c`. Run `pretrainer tokenizer train --help` or `pretrainer data prepare --help` to see every option.

## Push to the Hugging Face Hub

```bash
huggingface-cli login
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
```
