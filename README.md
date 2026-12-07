# pretrainer

Pretrain ModernBERT, RoBERTa or BERT encoders from scratch. Right now it trains tokenizers; data packing and MLM pretraining are coming next.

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

## Config files

```bash
pretrainer tokenizer train --print-config > my.json         # full template
pretrainer tokenizer train -c my.json --vocab-size 50368    # flags override the file
```

To reproduce the AfriModernBERT tokenizer (16 African languages, 65k vocab):

```bash
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

Run `pretrainer tokenizer train --help` to see every option.

## Push to the Hugging Face Hub

```bash
huggingface-cli login
pretrainer tokenizer push ./tokenizer your-name/my-tokenizer
```
