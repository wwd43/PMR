"""FP32 full-model fidelity and fixed-input block-length replay for PMR-V3."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import forward_native, load_native, save_json


class Capture:
    def __init__(self, routers, tokenwise):
        self.routers = routers
        self.tokenwise = tokenwise

    def __enter__(self):
        from reference import reference
        self.records, self.saved, self.handles = [], [], []
        for router in self.routers:
            record = {'z': [], 'q': [], 'pi': []}
            original = router._route_chunk
            self.saved.append((router, original))
            self.records.append(record)
            def route(z, valid, state, nu, rho, _r=router, _original=original, _record=record):
                if self.tokenwise:
                    q, states, responsibilities, _, _ = reference(_r, z, valid, state, nu)
                    end, nu_end = states[:, -1], responsibilities[:, -1]
                else:
                    q, end, nu_end = _original(z, valid, state, nu, rho)
                _record['z'].append(z.detach().cpu())
                _record['q'].append(q.detach().cpu())
                return q, end, nu_end
            def hook(module, arguments, output, _record=record):
                _record['pi'].append(output.probabilities.detach().cpu())
            router._route_chunk = route
            self.handles.append(router.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        for router, original in self.saved:
            router._route_chunk = original

    def arrays(self):
        import torch
        return {key: torch.stack([torch.cat(r[key], dim=1)[0] for r in self.records]).numpy()
                for key in ('z', 'q', 'pi')}


def forward(model, routers, tokens, tokenwise):
    import torch
    with Capture(routers, tokenwise) as capture:
        output = forward_native(model, tokens[:-1][None], torch.ones_like(tokens[:-1][None], dtype=torch.bool))
    logits = output['logits'][0].float()
    nll = torch.nn.functional.cross_entropy(logits, tokens[1:], reduction='none').double().cpu().numpy()
    result = capture.arrays()
    result['nll'] = nll
    return result


def stats(values):
    import numpy as np
    return {'mean': float(np.mean(values)), 'p95': float(np.quantile(values, .95)),
            'max': float(np.max(values))}


def discrepancies(left, right):
    import numpy as np
    import torch
    q_tv = .5 * np.abs(left['q'].astype('float64') - right['q']).sum(-1)
    pi_tv = .5 * np.abs(left['pi'].astype('float64') - right['pi']).sum(-1)
    top_left = torch.topk(torch.from_numpy(left['pi']), 2, dim=-1).indices.sort(-1).values
    top_right = torch.topk(torch.from_numpy(right['pi']), 2, dim=-1).indices.sort(-1).values
    exact = (top_left == top_right).all(-1).numpy()
    return q_tv, pi_tv, exact


def replay(router, z, length):
    import torch
    state = torch.zeros(1, router.projection_dim, router.num_prototypes, device=z.device)
    nu = torch.zeros(1, router.num_prototypes, device=z.device)
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    qs = []
    for start in range(0, z.shape[1], length):
        q, state, nu = router._route_chunk(z[:, start:start + length], valid[:, start:start + length],
                                          state, nu, nu.new_tensor(router.rho_beta))
        qs.append(q)
    q = torch.cat(qs, dim=1)
    return {'q': q[0].cpu().numpy(), 'pi': (q @ router.expert_kernel())[0].cpu().numpy()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--replay-windows', type=int, default=32)
    args = parser.parse_args()
    import numpy as np
    import torch
    from reference import reference
    if args.replay_windows < 0:
        parser.error('replay-windows must be nonnegative')
    rows = [json.loads(line) for line in args.inputs.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or any(len(row['input_ids']) < 2 for row in rows):
        parser.error('Inputs must contain at least two token IDs per window')
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_native('pmr_v3', args.checkpoint, args.device, precision='fp32')
    routers = tuple(model._cpt_routers())
    replay_ids = set(np.linspace(0, len(rows) - 1, min(args.replay_windows, len(rows)), dtype=int))
    all_q, all_pi, all_exact, nll_block, nll_token = [], [], [], [], []
    with torch.inference_mode(), (args.output / 'per_sequence.jsonl').open('w') as detail, \
            (args.output / 'fixed_input.jsonl').open('w') as fixed:
        for sequence, row in enumerate(rows):
            tokens = torch.tensor(row['input_ids'], dtype=torch.long, device=args.device)
            block = forward(model, routers, tokens, False)
            token = forward(model, routers, tokens, True)
            q_tv, pi_tv, exact = discrepancies(block, token)
            all_q.append(q_tv); all_pi.append(pi_tv); all_exact.append(exact)
            nll_block.append(block['nll']); nll_token.append(token['nll'])
            detail.write(json.dumps({'sequence': sequence, 'q_tv': stats(q_tv), 'pi_tv': stats(pi_tv),
                                     'top2_exact': float(exact.mean()), 'blockwise_nll': float(block['nll'].mean()),
                                     'tokenwise_nll': float(token['nll'].mean())}) + '\n')
            detail.flush()
            if sequence in replay_ids:
                for layer, router in enumerate(routers):
                    z = torch.from_numpy(block['z'][layer]).to(args.device)[None]
                    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=args.device)
                    q = reference(router, z, valid)[0]
                    target = {'q': q[0].cpu().numpy(), 'pi': (q @ router.expert_kernel())[0].cpu().numpy()}
                    for length in (1, 2, 4, 8, 16):
                        dq, dp, agreement = discrepancies(replay(router, z, length), target)
                        fixed.write(json.dumps({'sequence': sequence, 'layer': layer + 1, 'block_length': length,
                                                'q_tv': stats(dq), 'pi_tv': stats(dp),
                                                'top2_exact': float(agreement.mean())}) + '\n')
                fixed.flush()
            print(f'Completed window {sequence + 1}/{len(rows)}', flush=True)
    q_tv, pi_tv, exact = [np.concatenate(values, axis=1) for values in (all_q, all_pi, all_exact)]
    b, t = np.concatenate(nll_block), np.concatenate(nll_token)
    save_json(args.output / 'full_model.json', {
        'precision': 'FP32', 'windows': len(rows), 'prediction_tokens': len(b),
        'q_tv': stats(q_tv), 'pi_tv': stats(pi_tv), 'top2_exact': float(exact.mean()),
        'blockwise_nll': float(b.mean()), 'tokenwise_nll': float(t.mean()),
        'blockwise_perplexity': float(np.exp(b.mean())), 'tokenwise_perplexity': float(np.exp(t.mean())),
        'per_layer': [{'layer': i + 1, 'q_tv': stats(q_tv[i]), 'pi_tv': stats(pi_tv[i]),
                       'top2_exact': float(exact[i].mean())} for i in range(len(routers))],
    })


if __name__ == '__main__':
    main()
