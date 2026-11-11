"""MixLoRA expert computation with the vendored PMR probability router."""
from __future__ import annotations
from dataclasses import dataclass, field
import torch
from transformers.activations import ACT2FN
from moe_peft.common import LoraConfig
from .mixlora.config import MixLoraConfig
from .mixlora.model import MixtralSparseMoe, _mixlora_compatible_forward
from cpt_reference.config import CPTConfig
from cpt_reference.router import CPTRouter, CPTLayerProposal


@dataclass
class CPTMixLoraConfig(MixLoraConfig):
    cpt_fields_: dict = field(default_factory=dict)

    @staticmethod
    def from_config(config):
        base = MixLoraConfig.from_config(dict(config, routing_strategy='mixlora'))
        result = CPTMixLoraConfig(**base.__dict__)
        result.routing_strategy_ = 'mixlora-cpt'
        result.router_loss_ = False
        result.router_aux_loss_coef_ = 0.0
        result.router_dyn_loss_coef_ = 0.0
        result.jitter_noise_ = 0.0
        fields = {k: v for k, v in config.items() if k.startswith('cpt_')}
        unknown = fields.keys() - CPTConfig.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f'Unsupported CPT fields: {sorted(unknown)}')
        result.cpt_fields_ = fields
        return result

    def check(self):
        LoraConfig.check(self)
        if self.routing_strategy_ != 'mixlora-cpt' or not 0 < self.top_k_ <= self.num_experts_:
            raise ValueError('Invalid CPT MixLoRA configuration')
        self.reference_config(4096, 32)
        return self

    def reference_config(self, hidden_size, num_layers):
        return CPTConfig(hidden_size=hidden_size, num_hidden_layers=num_layers,
                         num_attention_heads=1, num_key_value_heads=1,
                         head_dim=hidden_size, num_local_experts=self.num_experts_,
                         num_experts_per_tok=self.top_k_, **self.cpt_fields_)

    def export(self):
        config = super().export()
        config.update(self.cpt_fields_)
        config.update(peft_type='MIXLORA_CPT', routing_strategy='mixlora-cpt',
                      top_k=self.top_k_, router_loss=False, jitter_noise=0.0,
                      router_aux_loss_coef=0.0, router_dyn_loss_coef=0.0)
        return config


class CPTSparseMoe(MixtralSparseMoe):
    def __init__(self, in_features, device, config, layer_index, num_layers, state=None):
        self.adapter_name_ = config.adapter_name
        self.dtype_ = torch.float32
        self.act_ = ACT2FN[config.act_fn_] if isinstance(config.act_fn_, str) else config.act_fn_
        self.experts_ = config.num_experts_
        self.topk_ = config.top_k_
        self.jitter_noise_ = 0.0
        self.router_profile_ = False
        self.profiler_ = None
        self.cpt_router = CPTRouter(config.reference_config(in_features, num_layers), layer_index).to(device)
        if state is not None:
            self.cpt_router.load_state_dict(state, strict=True)
            self.cpt_router.validate_persistent_state(require_unit_anchors=True)
        self.pending_hits = None
        self.pending_tokens = None
        self.pending_version = None

    def _valid_mask(self, input_args, hidden_states):
        if input_args.batch_masks_ is None:
            return torch.ones(hidden_states.shape[:2], device=hidden_states.device, dtype=torch.bool)
        batches = [b for b in input_args.batch_configs_ if b.adapter_name_ == self.adapter_name_]
        if len(batches) != 1:
            raise ValueError('CPT requires one batch slice per adapter')
        b = batches[0]
        mask = torch.as_tensor(input_args.batch_masks_, device=hidden_states.device, dtype=torch.bool)
        mask = mask[b.batch_start_idx_:b.batch_end_idx_]
        if tuple(mask.shape) != tuple(hidden_states.shape[:2]):
            raise ValueError('CPT mask does not match the adapter batch')
        return mask

    def _record_selection(self, selected_experts, valid_mask, input_args):
        if input_args.inference_mode_:
            return
        # The first reentrant checkpoint pass runs under no_grad. Recompute
        # must not count its host assignments a second time.
        if input_args.gradient_checkpoint_ == 'recompute' and torch.is_grad_enabled():
            return
        with torch.no_grad():
            hits = torch.bincount(selected_experts[valid_mask.reshape(-1)].reshape(-1), minlength=self.experts_)
            tokens = valid_mask.sum(dtype=torch.int64)
            if self.pending_hits is None:
                self.pending_hits, self.pending_tokens = hits, tokens
                self.pending_version = self.cpt_router.state_version.clone()
            else:
                if not torch.equal(self.pending_version, self.cpt_router.state_version):
                    raise RuntimeError('CPT price changed during gradient accumulation')
                self.pending_hits += hits
                self.pending_tokens += tokens

    def proposal(self):
        if self.pending_hits is None:
            return None
        return CPTLayerProposal(self.cpt_router.layer_index, self.pending_hits,
                                self.pending_tokens, self.pending_version)

    def clear_pending(self):
        self.pending_hits = self.pending_tokens = self.pending_version = None

    def state_dict(self):
        return self.cpt_router.state_dict(keep_vars=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        ffn_layer: LLMFeedForward,
        input_args: LLMModelInput,
    ) -> Tuple:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        valid_mask = self._valid_mask(input_args, hidden_states)
        self.cpt_router.train(not input_args.inference_mode_)
        probabilities = self.cpt_router(hidden_states, valid_mask).probabilities

        if not input_args.inference_mode_ and self.jitter_noise_ > 0:
            # Multiply the token inputs by the uniform distribution - adding some noise
            hidden_states *= torch.empty_like(hidden_states).uniform_(
                1.0 - self.jitter_noise_, 1.0 + self.jitter_noise_
            )

        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.view(-1, hidden_dim).to(self.dtype_)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = None
        routing_weights = probabilities.reshape(-1, self.experts_)
        routing_weights, selected_experts = torch.topk(
            routing_weights, self.topk_, dim=-1
        )

        self._record_selection(selected_experts, valid_mask, input_args)
        self._profiling(batch_size, sequence_length, selected_experts)

        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(self.dtype_).tiny)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=self.dtype_,
            device=hidden_states.device,
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(
            selected_experts, num_classes=self.experts_
        ).permute(2, 1, 0)
        expert_mask = expert_mask * valid_mask.reshape(1, 1, -1)

        # Perform the computation on each expert
        if input_args.efficient_operator_ and hasattr(ffn_layer, "_mixlora_forward"):
            expert_states = ffn_layer._mixlora_forward(
                self.adapter_name_, self.act_, expert_mask, hidden_states, input_dtype
            )
        else:
            expert_states = _mixlora_compatible_forward(
                ffn_layer,
                self.adapter_name_,
                self.act_,
                expert_mask,
                hidden_states,
                input_dtype,
            )

        # Unpack
        for expert_idx in range(self.experts_):
            idx, top_x = torch.where(expert_mask[expert_idx])

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_hidden_states = (
                expert_states[expert_idx] * routing_weights[top_x, idx, None]
            )

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(self.dtype_)
            )

        final_hidden_states = final_hidden_states.reshape(
            batch_size, sequence_length, hidden_dim
        ).to(input_dtype)

        return final_hidden_states, router_logits


def cpt_parameter_groups(groups, parameters):
    anchors = {id(p) for name, p in parameters.items() if name.endswith('.cpt_router.anchors')}
    result = []
    for group in groups:
        regular = [p for p in group['params'] if id(p) not in anchors]
        constrained = [p for p in group['params'] if id(p) in anchors]
        if regular:
            result.append(dict(group, params=regular))
        if constrained:
            result.append(dict(group, params=constrained, weight_decay=0.0))
    return result


def bind_cpt_optimizer(model, config):
    blocks = [layer.mlp_.moes_.get(config.adapter_name) for layer in model.model_.layers_]
    blocks = [block for block in blocks if isinstance(block, CPTSparseMoe)]
    if not blocks:
        return

    def before_step(optimizer, args, kwargs):
        if torch.distributed.is_initialized():
            raise RuntimeError('CPT transactions require single-process training')
        proposals = [block.proposal() for block in blocks]
        if all(p is None for p in proposals):
            return
        if any(p is None for p in proposals):
            raise RuntimeError('Incomplete all-layer CPT transaction')
        versions = {int(p.state_version) for p in proposals}
        if len(versions) != 1:
            raise RuntimeError('CPT layer versions disagree')
        for block, proposal in zip(blocks, proposals):
            block.cpt_router.validate_proposal(proposal)

    def after_step(optimizer, args, kwargs):
        if all(block.proposal() is None for block in blocks):
            return
        snapshots = [block.cpt_router.commit_snapshot() for block in blocks]
        try:
            candidates = [block.cpt_router.prepare_commit(block.proposal(),
                          int(block.cpt_router.optimizer_step) + 1) for block in blocks]
            for block, candidate in zip(blocks, candidates):
                block.cpt_router.apply_commit(*candidate)
        except BaseException:
            for block, snapshot in zip(blocks, snapshots):
                block.cpt_router.restore_commit_snapshot(snapshot)
            raise
        finally:
            for block in blocks:
                block.clear_pending()

    config.optimizer_.register_step_pre_hook(before_step)
    config.optimizer_.register_step_post_hook(after_step)
