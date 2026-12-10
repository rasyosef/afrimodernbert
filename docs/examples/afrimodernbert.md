# AfriModernBERT tokenizer

[`examples/afrimodernbert_tokenizer.json`](https://github.com/rasyosef/afrimodernbert/blob/main/examples/afrimodernbert_tokenizer.json) reproduces the AfriModernBERT tokenizer: a 65,024-token ModernBERT BPE vocabulary trained on 16 African languages from FineWeb-2.

```bash
git clone https://github.com/rasyosef/afrimodernbert.git
cd afrimodernbert
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json
```

The tokenizer is written to `out/afrimodernbert-tokenizer`.

## The config

```json
--8<-- "examples/afrimodernbert_tokenizer.json"
```

## The choices it makes

**Languages.** 16 subsets in two scripts, Latin (`_Latn`) and Ge'ez (`_Ethi`):

| Code | Language | Code | Language |
|---|---|---|---|
| `amh_Ethi` | Amharic | `sna_Latn` | Shona |
| `gaz_Latn` | Oromo | `som_Latn` | Somali |
| `hau_Latn` | Hausa | `tir_Ethi` | Tigrinya |
| `ibo_Latn` | Igbo | `run_Latn` | Kirundi |
| `kin_Latn` | Kinyarwanda | `nya_Latn` | Chichewa |
| `swh_Latn` | Swahili | `sot_Latn` | Sesotho |
| `xho_Latn` | Xhosa | `lug_Latn` | Luganda |
| `yor_Latn` | Yoruba | `zul_Latn` | Zulu |

**Balancing.** `max_docs_per_subset: 450000` caps the large languages. `upsample_tiers: [[50000, 3], [150000, 2]]` repeats any language with fewer than 50k documents 3× and any with fewer than 150k 2×, so languages such as Luganda still get a fair share of the vocabulary. See [Upsampling](../guide/datasets.md#upsampling-low-resource-languages).

**Vocabulary.** `65024` is a multiple of 64 (1016 × 64), and is larger than ModernBERT's 50,368 to cover two scripts and many languages.

**Length.** `model_max_length: 4096` overrides the ModernBERT preset's 8192.

## Make it your own

Override any field from the command line:

```bash
# fewer languages, smaller vocab, quick test
pretrainer tokenizer train -c examples/afrimodernbert_tokenizer.json \
    --subsets amh_Ethi,swh_Latn,hau_Latn --vocab-size 32768 --max-docs 20000 -o out/tok-small
```

Then prepare pretraining data with the result:

```bash
pretrainer data prepare --tokenizer out/afrimodernbert-tokenizer \
    --subsets amh_Ethi,gaz_Latn,hau_Latn,ibo_Latn,kin_Latn,swh_Latn,xho_Latn,yor_Latn,zul_Latn,sna_Latn,som_Latn,tir_Ethi,run_Latn,nya_Latn,sot_Latn,lug_Latn \
    --upsample-tiers 50000:3,150000:2 \
    --chunk-sizes 512,1024 --validation-size 0.005 --num-proc 8
```
