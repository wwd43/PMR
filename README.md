# PMR: Prototype-Mediated Routing

Source code, configurations, and experiment entry points for PMR.

| Path | Contents |
|---|---|
| `code/pmr_v1`, `pmr_v2`, `pmr_v3` | Three PMR model variants and pretraining scripts |
| `code/baselines` | Baseline architectures, configurations, and shared data preparation |
| `code/mixlora` | MixLoRA fine-tuning and evaluation |
| `code/mixlora_pmr` | MixLoRA with PMR |
| `code/mixlora_pmr_noshort` | PMR without short-term state |
| `experiments` | Zero-shot evaluation, expert ablation, routing consistency, and blockwise fidelity |
| [Experimental settings](docs/experimental_settings.md) | Datasets, splits, and core settings |

## Setup and resources

Use Python 3.11+ and a CUDA GPU for model execution. Install each implementation's `requirements.txt` in its own environment and run it from its own directory. These implementations use the same Python package names. PMR pretraining uses a single GPU process.

Prepare the shared FineWeb-Edu/Cosmopedia-v2 token shards and tokenizer with the [data recipe](code/baselines/README.md). Native checkpoint evaluation requires `config.json`, `pytorch_model.bin`, and the matching tokenizer. Fine-tuning additionally requires the selected backbone, such as `meta-llama/Llama-3.1-8B` or `Qwen/Qwen2.5-7B`, and its tokenizer. Obtain access to gated backbones before running.

Model weights, token shards, generated results, and figures are not bundled. The scripts generate outputs when run. Serialized configuration keys and internal source identifiers retain their original spellings.

## Pretraining

From `code/pmr_v3`, after preparing the full 8B-token dataset, run:

```bash
python -m pip install -r requirements.txt
python -m scripts.train --config configs/model.json \
  --cache-dir /path/to/shared_8b --output-dir outputs/pretrain \
  --batch-size "$BATCH_SIZE" --seq-len 1024 --max-tokens 8000000000 \
  --lr 7e-4 --wd 0.1 --warmup-steps 2000 --schedule cosine --bf16-optim
```

Set `BATCH_SIZE` explicitly for the intended run. For PMR-V2, use the same entry point from `code/pmr_v2`. For PMR-V1, use `--config-json configs/model.json` and a 4B-token budget. Baselines run from `code/baselines` with `--config configs/baseline_v1.json`, `baseline_v2.json`, or `baseline_v3.json` and the corresponding token budget. Use the prepared shared data explicitly in every run.

## Fine-tuning and evaluation

From the chosen `code/mixlora*` directory:

```bash
python -m pip install -r requirements.txt
export BASE_MODEL=/path/to/backbone
python train.py --root . --task arc-c
python evaluate.py --root . --task arc-c
```

Task keys are `arc-c`, `arc-e`, `obqa`, and `piqa`. Training saves a separate adapter under `outputs/<task>/`; evaluation reloads it in a separate process. Use a fresh directory for each backbone/method/task run. Spider dataset information is documented in [experimental settings](docs/experimental_settings.md); a Spider generation and SQL-scoring pipeline is not included.

## Model evaluation and diagnostics

See [experiment commands](experiments/README.md) for native zero-shot evaluation and the three diagnostic pipelines. The release has been checked for Python syntax, configuration parsing, and the listed experiment CLI help. Full GPU training and evaluation have not been rerun for this assembled release.

## License

Original contributions to PMR are licensed under the [MIT License](LICENSE.md), unless a file or component specifies otherwise. Third-party components retain their existing licenses and copyright notices, including MIT and Apache-2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for component-specific terms.
