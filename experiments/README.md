# Evaluation and diagnostics

Run the following commands from the repository root in the environment for the selected native model. Install `experiments/requirements.txt` in addition to that model's requirements. Use a fresh output directory for each run; all data and metrics below are generated at runtime.

`CHECKPOINT` is a native checkpoint directory containing `config.json` and `pytorch_model.bin`. `TOKENIZER` is its matching tokenizer directory. `SHARDS` is the prepared FineWeb-Edu/Cosmopedia-v2 token-shard directory. Set these paths before running.

## Zero-shot evaluation

```bash
python -m pip install -r experiments/requirements.txt
python experiments/evaluate.py --variant pmr_v3 \
  --checkpoint "$CHECKPOINT" --tokenizer "$TOKENIZER" \
  --output outputs/zero_shot --batch-size 64
```

The default tasks are HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA, and LAMBADA. Other model choices are `pmr_v1`, `pmr_v2`, `baseline_v1`, `baseline_v2`, and `baseline_v3`. Each invocation loads one model; run different variants in separate processes.

## Expert ablation

```bash
python experiments/expert_ablation/run.py \
  --checkpoint "$CHECKPOINT" --tokenizer "$TOKENIZER" \
  --output outputs/expert_ablation --batch-size 64
```

Uses PMR-V3. Evaluates the full model, then zeroes one expert's output projection at a time and reevaluates. Surviving gate weights are not renormalized. Weights are restored between interventions; the checkpoint file is unchanged. Optional `--layers` and `--experts` select zero-based indices.

## Routing consistency

```bash
python experiments/evaluate.py --variant pmr_v3 \
  --checkpoint "$CHECKPOINT" --tokenizer "$TOKENIZER" \
  --tasks boolq lambada_openai hellaswag arc_challenge \
  --output outputs/routing_sources
python experiments/routing_consistency/prepare_inputs.py \
  --samples-dir outputs/routing_sources/samples \
  --tokenizer "$TOKENIZER/tokenizer.json" --out-dir outputs/routing
python experiments/routing_consistency/capture.py \
  --run-dir outputs/routing --checkpoint "$CHECKPOINT"
python experiments/routing_consistency/analyze.py \
  --source outputs/routing --out outputs/routing_analysis
```

Selects 32 text segments each from BoolQ passages, LAMBADA text, HellaSwag contexts, and ARC-Challenge questions. Captures PMR-V3 prototype assignments and expert probabilities, then compares Top-2 expert sets for token pairs within each segment. Selection depends on the dataset and tokenizer versions; keep them fixed for repeated runs. Analysis can also run on CPU after capture.

## Blockwise fidelity

```bash
python experiments/blockwise/prepare_inputs.py --shards "$SHARDS" \
  --output outputs/blockwise_inputs.jsonl
python experiments/blockwise/run.py --checkpoint "$CHECKPOINT" \
  --inputs outputs/blockwise_inputs.jsonl --output outputs/blockwise
```

Samples 128 windows from the prepared two-source token shards. Compares PMR-V3 blockwise routing with an independent tokenwise recurrence in FP32, reporting probability differences, Top-2 agreement, and perplexity. Fixed-input replay compares block lengths 1, 2, 4, 8, and 16 on 32 windows. These commands generate a new sample of windows; historical input windows are not bundled.
