"""Shared native checkpoint loading for the published experiment entry points."""
from pathlib import Path
import importlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('pmr_v1', 'pmr_v2', 'pmr_v3', 'baseline_v1', 'baseline_v2', 'baseline_v3')


def add_model_arguments(parser):
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')


def load_native(variant, checkpoint, device, precision='bf16'):
    import torch
    source = ROOT / 'code' / ('baselines' if variant.startswith('baseline_') else variant)
    sys.path.insert(0, str(source))
    checkpoint = Path(checkpoint).resolve()
    if variant == 'pmr_v3':
        module = importlib.import_module('cpt_model')
        config = module.config_from_json_file(str(checkpoint / 'config.json'))
        model = module.model_for_config(config)
    else:
        config_cls = importlib.import_module('model.config').TinyMixtralConfig
        config = config_cls.from_dict(json.loads((checkpoint / 'config.json').read_text()))
        model_cls = importlib.import_module('model.modeling').TinyMixtralForCausalLM
        model = model_cls(config)
    weights = torch.load(checkpoint / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    stored_dtype = next(v.dtype for v in weights.values() if v.is_floating_point())
    model.to(dtype=stored_dtype)
    model.load_state_dict(weights, strict=True)
    del weights
    dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32}[precision]
    model.to(device=device, dtype=dtype).eval()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model


def forward_native(model, input_ids, attention_mask):
    output = model(input_ids, attention_mask=attention_mask)
    if 'cpt_transaction' in output:
        model.abort_cpt_transaction(output['cpt_transaction'])
    return output


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
