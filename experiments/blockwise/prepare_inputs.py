"""Sample non-overlapping windows from the prepared two-source token shards."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', type=int, default=128)
    parser.add_argument('--length', type=int, default=2048, help='Number of prediction positions')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.windows < 1 or args.length < 1:
        parser.error('windows and length must be positive')
    import numpy as np
    import torch
    paths = sorted(args.shards.glob('train_*.pt'))
    if not paths:
        raise FileNotFoundError('No train_*.pt token shards')
    width = args.length + 1
    counts = []
    for path in paths:
        tokens = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1:
            raise TypeError(f'Expected a one-dimensional token tensor: {path}')
        counts.append(len(tokens) // width)
    ends = np.cumsum(counts)
    if args.windows > int(ends[-1]):
        parser.error('Not enough complete windows in these shards')
    selected = np.random.default_rng(args.seed).choice(int(ends[-1]), args.windows, replace=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        for index in selected:
            shard = int(np.searchsorted(ends, index, side='right'))
            offset = (int(index) - (int(ends[shard - 1]) if shard else 0)) * width
            tokens = torch.load(paths[shard], map_location='cpu', weights_only=True, mmap=True)
            stream.write(json.dumps({'shard': paths[shard].name, 'offset': offset,
                                     'input_ids': tokens[offset:offset + width].tolist()}) + '\n')


if __name__ == '__main__':
    main()
