"""Expose the native language model through the HFLM forward interface."""
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutput


class NativePMRForHarness(PreTrainedModel):
    config_class = PretrainedConfig
    main_input_name = 'input_ids'

    def __init__(self, native_model, tokenizer, checkpoint_name):
        native_config = native_model.config
        config = PretrainedConfig(
            vocab_size=native_config.vocab_size,
            hidden_size=native_config.hidden_size,
            max_position_embeddings=native_config.max_position_embeddings,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            is_encoder_decoder=False,
            tie_word_embeddings=native_config.tie_word_embeddings,
            use_cache=False, name_or_path=checkpoint_name,
        )
        super().__init__(config)
        self.native_model = native_model

    def get_input_embeddings(self):
        return self.native_model.embed_tokens

    def get_output_embeddings(self):
        return self.native_model.lm_head

    def tie_weights(self):
        if self.native_model.config.tie_word_embeddings:
            if self.native_model.lm_head.weight is not self.native_model.embed_tokens.weight:
                raise RuntimeError('Checkpoint declares tied embeddings but the loaded weights are not tied')

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=None, **kwargs):
        if kwargs:
            raise TypeError('Unsupported forward arguments: ' + ', '.join(sorted(kwargs)))
        if return_dict is False:
            raise ValueError('Harness evaluation requires return_dict=True')
        output = self.native_model(input_ids=input_ids, attention_mask=attention_mask,
                                   labels=labels, return_dict=True)
        if 'cpt_transaction' in output:
            self.native_model.abort_cpt_transaction(output['cpt_transaction'])
        return CausalLMOutput(loss=output['loss'], logits=output['logits'])
