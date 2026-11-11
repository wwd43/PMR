"""Saved-adapter evaluation with the repository's prompts and scoring."""
import argparse
import json
import os
from pathlib import Path

# Repository-supported deterministic operator path, selected before import.
os.environ['MOE_PEFT_EVALUATE_MODE'] = '1'
import torch
from moe_peft import LLMModel, Tokenizer
from moe_peft.evaluator import EvaluateConfig, evaluate
from moe_peft.executors import executor
from moe_peft.utils import setup_logging

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--task', choices=['arc-c', 'arc-e', 'obqa', 'piqa'], required=True)
args = p.parse_args()
root = Path(args.root).resolve()
config = json.loads((root / 'configs' / f'{args.task}.json').read_text())
assert torch.cuda.is_available()
executor.manual_seed(42)
executor.allow_tf32(False)
setup_logging('INFO')
model = LLMModel.from_pretrained(os.environ['BASE_MODEL'], device='cuda:0',
                                attn_impl='eager', load_dtype=torch.bfloat16)
tokenizer = Tokenizer(os.environ['BASE_MODEL'])
values = config['lora'][0]
model.load_adapter(str(root / 'outputs' / args.task / values['name']), values['name'])
# MoE-PEFT keeps adapter modules in ordinary dictionaries; model.eval() alone
# does not reach these dropout modules. Explicitly put the adapters in eval mode.
for layer in model.model_.layers_:
    attention, mlp = layer.state_dict()
    for linear in list(attention.values()) + list(mlp.values()):
        for lora in linear.loras_.values():
            lora.eval()
evaluate(model, tokenizer, EvaluateConfig.from_config(values),
         max_concurrent_jobs=1, retrying_steps=config['eval_rollback_retrying_steps'],
         max_seq_len=config['cutoff_len'], save_file=config['evaluate_result'])
