# PMR: Prototype-Mediated Routing

## Experimental settings and datasets

## Pretraining

All baselines and PMR counterparts use the same prepared two-source dataset: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) and [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-v2) (`cosmopedia-v2`), both from the training split, with a nominal 89:11 token mixture.

| Setting | V1 | V2 | V3 |
|---|---:|---:|---:|
| Token budget | 4B | 8B | 8B |
| Experts / selected | 6 / 2 | 8 / 2 | 4 / 2 |
| PMR prototypes K | 12 | 16 | 8 |
| PMR projection dimension d_p | 128 | 15 | 7 |
| PMR block length | 128 | 128 | 16 |

Pretraining uses sequence length 1,024, AdamW, peak learning rate 7e-4, 2,000 warmup updates, cosine decay, and weight decay 0.1. Full architecture and router parameters are in each model's `configs/model.json`; baseline configurations are `baseline_v1.json`, `baseline_v2.json`, and `baseline_v3.json`. See the [data-preparation recipe](../code/baselines/README.md).

## Fine-tuning

Task configurations, datasets, splits, and prompts follow [MoE-PEFT](https://github.com/scu-covariant/MoE-PEFT/tree/50c774ad960a3eafab93139e2d62c4cf2fbb7152).

| Task | Dataset / configuration | Training split (items) | Evaluation split (items) |
|---|---|---|---|
| ARC-C | `allenai/ai2_arc` / `ARC-Challenge` | train (1,119) | test (1,172) |
| ARC-E | `allenai/ai2_arc` / `ARC-Easy` | train (2,251) | test (2,376) |
| OpenBookQA | `allenai/openbookqa` / `main` | train (4,957) | test (500) |
| PIQA | `piqa` | train (16,113) | validation (1,838) |

Core settings follow [MixLoRA, Appendix A.1, Table 3](https://arxiv.org/html/2404.15159v3): eight experts, Top-2 selection, LoRA rank 16, alpha 32, dropout 0.05, AdamW, learning rate 2e-4, and two epochs. Target modules are the q, k, v, o, gate, up, and down projections.

For the four tasks above, the included configurations use maximum sequence length 512 and effective batch 16. PMR uses K=16, d_p=15, and block length 16. Each task has a separate adapter; evaluation compares candidate-label logits. Method-specific settings are in the respective `code/mixlora*/configs/` directories.

## Routing consistency data

The V3 routing-consistency test uses 128 text segments: 32 each from BoolQ passages, LAMBADA text, HellaSwag contexts, and ARC-Challenge questions. The analysis compares token pairs within each segment.

## Spider

[Spider 1.0](https://yale-lily.github.io/spider/) is obtained from [xlangai/spider](https://huggingface.co/datasets/xlangai/spider). MixLoRA and MixLoRA+PMR share 6,300 examples sampled from the 7,000-example training pool with seed 42; the remaining 700 are reserved and unused for formal evaluation. This 90% training proportion follows [ASPEN, the early version of mLoRA](https://arxiv.org/abs/2312.02515v1).

The Spider runs use Llama-2-7B (non-Chat), a training cutoff of 512 tokens, and effective batch 16. PMR uses K=16, d_p=15, and block length 16.

Evaluation examples are drawn from the official Spider 1.0 development set (dev).
