"""Evaluate the full model and single-expert output-zero interventions."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_native
from evaluate import TASKS, run_harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layers', nargs='+', type=int)
    parser.add_argument('--experts', nargs='+', type=int)
    args = parser.parse_args()
    import torch
    model = load_native('pmr_v3', args.checkpoint, args.device)
    layers = args.layers if args.layers is not None else range(model.config.num_hidden_layers)
    experts = args.experts if args.experts is not None else range(model.config.num_local_experts)
    if any(i < 0 or i >= model.config.num_hidden_layers for i in layers):
        parser.error('Invalid zero-based layer index')
    if any(i < 0 or i >= model.config.num_local_experts for i in experts):
        parser.error('Invalid zero-based expert index')
    run_harness(model, args.tokenizer, args.checkpoint, args.tasks, args.output / 'full',
                args.batch_size, args.device)
    for layer in layers:
        projection = model.layers[layer].moe.down_proj
        for expert in experts:
            # Zeroing this output projection sets only this expert's contribution
            # to zero. Selection and surviving gate weights are not renormalized.
            # The checkpoint on disk is never changed; restore before the next run.
            saved = projection[expert].detach().clone()
            try:
                with torch.no_grad():
                    projection[expert].zero_()
                run_harness(model, args.tokenizer, args.checkpoint, args.tasks,
                            args.output / f'layer_{layer:02d}_expert_{expert}',
                            args.batch_size, args.device)
            finally:
                with torch.no_grad():
                    projection[expert].copy_(saved)


if __name__ == '__main__':
    main()
