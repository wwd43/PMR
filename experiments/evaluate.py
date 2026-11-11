"""Zero-shot evaluation of a native checkpoint with lm-evaluation-harness."""
import argparse
import json
from pathlib import Path
from common import add_model_arguments, load_native

TASKS = ('hellaswag', 'piqa', 'winogrande', 'arc_easy', 'arc_challenge', 'openbookqa', 'lambada_openai')


def run_harness(model, tokenizer_path, checkpoint, tasks, output, batch_size, device, seed=1234):
    import torch
    from transformers import AutoTokenizer
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import handle_non_serializable
    from harness_adapter import NativePMRForHarness
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    wrapper = NativePMRForHarness(model, tokenizer, str(checkpoint)).eval()
    lm = HFLM(pretrained=wrapper, tokenizer=tokenizer, backend='causal', device=device,
              batch_size=batch_size, mixed_precision_dtype=next(model.parameters()).dtype,
              max_length=2048, add_bos_token=True)
    with torch.inference_mode():
        result = evaluator.simple_evaluate(
            model=lm, tasks=list(tasks), num_fewshot=0, batch_size=batch_size,
            device=device, log_samples=True, apply_chat_template=False,
            random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed,
            fewshot_random_seed=seed, bootstrap_iters=0,
        )
    samples = result.pop('samples')
    (output / 'samples').mkdir()
    for task, rows in samples.items():
        with (output / 'samples' / (task + '.jsonl')).open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, default=handle_non_serializable) + '\n')
    (output / 'metrics.json').write_text(json.dumps(result, indent=2, default=handle_non_serializable) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    model = load_native(args.variant, args.checkpoint, args.device)
    run_harness(model, args.tokenizer, args.checkpoint, args.tasks, args.output,
                args.batch_size, args.device, args.seed)


if __name__ == '__main__':
    main()
