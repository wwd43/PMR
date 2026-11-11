"""Native MoE-PEFT training; evaluation runs from the saved adapter separately."""
import argparse
import json
import os
from pathlib import Path

import torch
from moe_peft import LLMModel, Tokenizer
from moe_peft.adapters import lora_config_factory
from moe_peft.executors import executor
from moe_peft.trainer import TrainConfig, train
from moe_peft.utils import setup_logging

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--task', choices=['arc-c', 'arc-e', 'obqa', 'piqa'], required=True)
args = p.parse_args()
root = Path(args.root).resolve()
config = json.loads((root / 'configs' / f'{args.task}.json').read_text())
assert executor.device_name() == 'cuda' and torch.cuda.is_available()
executor.manual_seed(42)
executor.allow_tf32(False)
setup_logging('INFO')
model = LLMModel.from_pretrained(os.environ['BASE_MODEL'], device='cuda:0',
                                attn_impl='eager', load_dtype=torch.bfloat16)
tokenizer = Tokenizer(os.environ['BASE_MODEL'])
values = config['lora'][0]
model.init_adapter(lora_config_factory(values))
training = TrainConfig.from_config(values)
# A separate process reloads the saved adapter for the only test evaluation.
training.evaluate_configs_ = []
train(model, tokenizer, [training], max_concurrent_jobs=1,
      strategy=config['train_strategy'], cutoff_len=config['cutoff_len'],
      save_step=config['save_step'], save_dir=str(root / 'outputs' / args.task))
