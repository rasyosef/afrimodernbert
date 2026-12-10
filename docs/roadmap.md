# Roadmap

pretrainer covers the full encoder pretraining pipeline, one command per step.

| Step | Command | Status |
|---|---|---|
| Tokenizer training | `pretrainer tokenizer train` / `push` | :material-check: available |
| Packed pretraining data, at one or more context lengths | `pretrainer data prepare` | :material-check: available |
| Model initialization from a default or custom Hugging Face config | — | planned |
| Masked-language-model (MLM) pretraining | — | planned |

## Planned: model initialization

The plan is to create a randomly initialized ModernBERT, RoBERTa or BERT model whose vocabulary size, maximum length and special-token ids come from your trained tokenizer. You will start from the architecture's default config or supply your own Hugging Face config.

## Planned: MLM pretraining

The plan is to pretrain on the packed `chunk_<size>` datasets produced by `data prepare`, including schedules that move from short to long context lengths.

## Using your data today

Until these commands are available, the outputs are standard Hugging Face artifacts, so you can plug them into your own training script:

```python
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, DataCollatorForLanguageModeling, ModernBertConfig,
    ModernBertForMaskedLM, Trainer, TrainingArguments,
)

tok = AutoTokenizer.from_pretrained("tokenizer")
ds = load_from_disk("data/chunk_512")

config = ModernBertConfig(
    vocab_size=-(-len(tok) // 64) * 64,   # pad to a multiple of 64
    pad_token_id=tok.pad_token_id, cls_token_id=tok.cls_token_id,
    sep_token_id=tok.sep_token_id, bos_token_id=tok.cls_token_id, eos_token_id=tok.sep_token_id,
    max_position_embeddings=512,
)
model = ModernBertForMaskedLM(config)

collator = DataCollatorForLanguageModeling(tok, mlm_probability=0.3)
trainer = Trainer(
    model=model,
    args=TrainingArguments("out/model", per_device_train_batch_size=32, bf16=True),
    train_dataset=ds["train"], eval_dataset=ds.get("validation"),
    data_collator=collator,
)
trainer.train()
```

Follow progress or request features on [GitHub](https://github.com/rasyosef/afrimodernbert/issues).
