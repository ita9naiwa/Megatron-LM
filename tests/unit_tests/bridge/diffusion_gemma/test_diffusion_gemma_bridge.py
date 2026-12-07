# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_bridge.py
# Source license: Apache-2.0.

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.diffusion_gemma.diffusion_gemma_bridge import (
    DiffusionGemmaBridge,
    _normalized_diffusion_config,
    _TiedReplicatedMapping,
)
from megatron.bridge.models.diffusion_gemma.diffusion_gemma_builder import (
    DiffusionGemmaModelBuilder,
)
from megatron.bridge.models.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
    DiffusionGemmaTransformerConfig,
)
from megatron.bridge.models.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge
from megatron.bridge.models.gemma_vl.gemma4_vl_config import Gemma4VLTransformerConfig

pytestmark = pytest.mark.unit


def _config():
    text = SimpleNamespace(
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        num_global_key_value_heads=2,
        hidden_size_per_layer_input=0,
    )
    return SimpleNamespace(model_type="diffusion_gemma", text_config=text, audio_config=None)


LAYER_TYPES = (["sliding_attention"] * 5 + ["full_attention"]) * 5


def _checkpoint_keys():
    """Tensor schema from google/diffusiongemma-26B-A4B-it revision 0f28bc4."""
    keys = {
        "model.decoder.embed_tokens.weight",
        "model.decoder.norm.weight",
        "model.decoder.self_conditioning.down_proj.weight",
        "model.decoder.self_conditioning.gate_proj.weight",
        "model.decoder.self_conditioning.pre_norm.weight",
        "model.decoder.self_conditioning.up_proj.weight",
        "model.encoder.embed_vision.embedding_projection.weight",
        "model.encoder.vision_tower.patch_embedder.input_proj.weight",
        "model.encoder.vision_tower.patch_embedder.position_embedding_table",
        "model.encoder.vision_tower.std_bias",
        "model.encoder.vision_tower.std_scale",
    }
    decoder_suffixes = [
        "experts.down_proj",
        "experts.gate_up_proj",
        "input_layernorm.weight",
        "layer_scalar",
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "post_attention_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "post_feedforward_layernorm_2.weight",
        "pre_feedforward_layernorm.weight",
        "pre_feedforward_layernorm_2.weight",
        "router.per_expert_scale",
        "router.proj.weight",
        "router.scale",
        "self_attn.k_norm.weight",
        "self_attn.k_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.q_proj.weight",
    ]
    for layer, layer_type in enumerate(LAYER_TYPES):
        keys.update(f"model.decoder.layers.{layer}.{suffix}" for suffix in decoder_suffixes)
        keys.add(f"model.encoder.language_model.layers.{layer}.layer_scalar")
        if layer_type == "sliding_attention":
            keys.add(f"model.decoder.layers.{layer}.self_attn.v_proj.weight")

    vision_suffixes = [
        "input_layernorm.weight",
        "mlp.down_proj.linear.weight",
        "mlp.gate_proj.linear.weight",
        "mlp.up_proj.linear.weight",
        "post_attention_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "self_attn.k_norm.weight",
        "self_attn.k_proj.linear.weight",
        "self_attn.o_proj.linear.weight",
        "self_attn.q_norm.weight",
        "self_attn.q_proj.linear.weight",
        "self_attn.v_proj.linear.weight",
    ]
    for layer in range(27):
        keys.update(
            f"model.encoder.vision_tower.encoder.layers.{layer}.{suffix}"
            for suffix in vision_suffixes
        )
    return keys


def test_normalized_config_makes_implicit_architecture_explicit_without_mutating_source():
    source = _config()
    normalized = _normalized_diffusion_config(source)
    assert normalized.text_config.enable_moe_block is True
    assert normalized.text_config.attention_k_eq_v is True
    assert not hasattr(source.text_config, "enable_moe_block")


def test_registry_uses_decoder_text_weights_and_encoder_vision_weights():
    bridge = DiffusionGemmaBridge()
    bridge.hf_config = _config()
    registry = bridge.mapping_registry()
    assert registry.megatron_to_hf_lookup(
        "language_model.embedding.word_embeddings.weight"
    ).hf_param == ("model.decoder.embed_tokens.weight")
    assert registry.megatron_to_hf_lookup(
        "vision_tower.patch_embedder.input_proj.weight"
    ).hf_param == ("model.encoder.vision_tower.patch_embedder.input_proj.weight")
    assert registry.megatron_to_hf_lookup("self_conditioning.gate_proj.weight").hf_param == (
        "model.decoder.self_conditioning.gate_proj.weight"
    )
    scalar = registry.megatron_to_hf_lookup("language_model.decoder.layers.3.layer_scalar")
    assert scalar.hf_param == {
        "decoder": "model.decoder.layers.3.layer_scalar",
        "encoder": "model.encoder.language_model.layers.3.layer_scalar",
    }


def test_every_pinned_checkpoint_tensor_has_a_mapping():
    bridge = DiffusionGemmaBridge()
    bridge.hf_config = _config()
    registry = bridge.mapping_registry()
    keys = _checkpoint_keys()
    assert len(keys) == 1047
    assert [key for key in sorted(keys) if registry.hf_to_megatron_lookup(key) is None] == []


def test_tied_mapping_rejects_mismatched_copies():
    mapping = _TiedReplicatedMapping("x", decoder="decoder.x", encoder="encoder.x")
    with pytest.raises(ValueError, match="tied tensors differ"):
        mapping.hf_to_megatron(
            {"decoder": torch.ones(1), "encoder": torch.zeros(1)}, torch.nn.Linear(1, 1)
        )


def test_normalized_config_infers_global_kv_heads_from_first_full_attention_layer():
    source = _config()
    del source.text_config.num_global_key_value_heads
    source.text_config.layer_types = ["sliding_attention", "full_attention", "full_attention"]
    source.text_config.per_layer_config = [
        SimpleNamespace(num_key_value_heads=8),
        SimpleNamespace(num_key_value_heads=3),
        SimpleNamespace(num_key_value_heads=1),
    ]
    assert _normalized_diffusion_config(source).text_config.num_global_key_value_heads == 3
    assert not hasattr(source.text_config, "num_global_key_value_heads")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda config: setattr(config, "model_type", "gemma4"),
            "Expected model_type='diffusion_gemma'",
        ),
        (
            lambda config: setattr(config.text_config, "num_experts", None),
            "missing required fields",
        ),
        (
            lambda config: delattr(config.text_config, "num_global_key_value_heads"),
            "num_global_key_value_heads",
        ),
        (
            lambda config: setattr(config.text_config, "hidden_size_per_layer_input", 2),
            "per-layer embeddings",
        ),
        (lambda config: setattr(config, "audio_config", object()), "audio inputs"),
    ],
)
def test_normalized_config_rejects_unsupported_or_incomplete_checkpoints(mutate, message):
    config = _config()
    mutate(config)
    with pytest.raises(ValueError, match=message):
        _normalized_diffusion_config(config)


def test_tied_mapping_imports_once_exports_both_copies_and_resolves_wildcards(monkeypatch):
    monkeypatch.setattr(_TiedReplicatedMapping, "tp_size", property(lambda self: 1))
    mapping = _TiedReplicatedMapping(
        "language_model.decoder.layers.*.layer_scalar",
        decoder="model.decoder.layers.*.layer_scalar",
        encoder="model.encoder.language_model.layers.*.layer_scalar",
    )
    resolved = mapping.resolve(("4",))
    assert isinstance(resolved, _TiedReplicatedMapping)
    assert resolved.megatron_param == "language_model.decoder.layers.4.layer_scalar"
    assert resolved.hf_param == {
        "decoder": "model.decoder.layers.4.layer_scalar",
        "encoder": "model.encoder.language_model.layers.4.layer_scalar",
    }

    weight = torch.tensor([1.5])
    assert torch.equal(
        resolved.hf_to_megatron(
            {"decoder": weight, "encoder": weight.clone()}, torch.nn.Linear(1, 1)
        ),
        weight,
    )
    broadcast_keys = []
    resolved.broadcast_from_pp_rank = (
        lambda tensor, cache_key: broadcast_keys.append(cache_key) or tensor
    )
    resolved.maybe_dequantize = lambda tensor: tensor * 2
    exported = resolved.megatron_to_hf(weight, None)
    assert broadcast_keys == [str(resolved.hf_param)]
    assert exported.keys() == {resolved.hf_param["decoder"], resolved.hf_param["encoder"]}
    assert all(torch.equal(value, weight * 2) for value in exported.values())
    resolved.broadcast_from_pp_rank = lambda tensor, cache_key: None
    assert resolved.megatron_to_hf(weight, None) == {}


def test_bridge_text_config_and_dense_registry_contracts(monkeypatch):
    bridge = DiffusionGemmaBridge()
    assert bridge._text_config() is None
    gemma_text = SimpleNamespace(marker=True)
    bridge.hf_config = SimpleNamespace(model_type="gemma4", text_config=gemma_text)
    assert bridge._text_config() is gemma_text
    bridge.hf_config = _config()
    assert bridge._text_config().enable_moe_block is True
    assert bridge._conversion_mode() == "vl"
    assert bridge._hf_layer_prefix() == "model.decoder."

    monkeypatch.setattr(bridge, "_is_dense_config", lambda: True)
    with pytest.raises(ValueError, match="only the 26B-A4B MoE"):
        bridge.mapping_registry()


def test_export_config_restores_diffusion_gemma_schema(monkeypatch):
    def parent_config(cls, provider):
        return {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "audio_config": {"unused": True},
            "audio_token_id": 1,
            "video_token_id": 2,
            "text_config": {
                "architectures": ["Gemma4ForCausalLM"],
                "enable_moe_block": True,
                "attention_k_eq_v": True,
                "model_type": "gemma4_text",
                "hidden_size": 8,
            },
        }

    monkeypatch.setattr(Gemma4VLBridge, "megatron_to_hf_config", classmethod(parent_config))
    provider = SimpleNamespace(canvas_length=128)
    config = DiffusionGemmaBridge.megatron_to_hf_config(provider)

    assert config == {
        "architectures": ["DiffusionGemmaForBlockDiffusion"],
        "canvas_length": 128,
        "model_type": "diffusion_gemma",
        "text_config": {"model_type": "diffusion_gemma_text", "hidden_size": 8},
    }


def _hf_config():
    pytest.importorskip("transformers.models.diffusion_gemma")
    from transformers.models.diffusion_gemma import DiffusionGemmaConfig

    return DiffusionGemmaConfig(
        canvas_length=128,
        text_config={
            "vocab_size": 1000,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_global_key_value_heads": 1,
            "sliding_window": 32,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            "use_bidirectional_attention": "vision",
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 16,
            "final_logit_softcapping": 30.0,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
    )


def test_hf_config_maps_to_the_diffusion_gemma_builder_config():
    hf_config = _hf_config()
    model_config = DiffusionGemmaBridge().hf_config_to_model_config(hf_config)

    assert type(model_config) is DiffusionGemmaModelConfig
    assert type(model_config.transformer) is DiffusionGemmaTransformerConfig
    assert model_config.get_builder_cls() is DiffusionGemmaModelBuilder
    assert model_config.canvas_length == 128
    transformer = model_config.transformer
    assert transformer.num_moe_experts == 4 and transformer.moe_router_topk == 2
    assert transformer.attention_k_eq_v is True
    assert transformer.window_size == 32
    assert transformer.moe_router_dtype == "fp32"
    assert transformer.moe_aux_loss_coeff == 0.0
    assert transformer.audio_config is None
    assert transformer.vision_config is not None and transformer.text_config is not None
    # The source config is left as the caller passed it.
    assert not hasattr(hf_config.text_config, "enable_moe_block") or not getattr(
        hf_config.text_config, "enable_moe_block"
    )


def test_transformer_config_defaults_match_hf_diffusion_gemma():
    defaults = {
        field: DiffusionGemmaTransformerConfig.__dataclass_fields__[field].default
        for field in (
            "global_image_bidirectional_attention",
            "final_logit_softcapping_in_fp32",
            "per_layer_type_attention_mask",
        )
    }
    assert defaults == {
        "global_image_bidirectional_attention": True,
        "final_logit_softcapping_in_fp32": True,
        "per_layer_type_attention_mask": True,
    }


def _bare_transformer_config(monkeypatch, **parallelism):
    finalized = []
    monkeypatch.setattr(Gemma4VLTransformerConfig, "finalize", lambda self: finalized.append(self))
    config = DiffusionGemmaTransformerConfig.__new__(DiffusionGemmaTransformerConfig)
    config.pipeline_model_parallel_size = parallelism.get("pipeline_model_parallel_size", 1)
    config.context_parallel_size = parallelism.get("context_parallel_size", 1)
    return config, finalized


@pytest.mark.parametrize(
    "parallelism", [{"pipeline_model_parallel_size": 2}, {"context_parallel_size": 2}]
)
def test_transformer_config_rejects_pipeline_and_context_parallelism(monkeypatch, parallelism):
    config, finalized = _bare_transformer_config(monkeypatch, **parallelism)
    with pytest.raises(ValueError, match="neither pipeline nor context parallelism"):
        config.finalize()
    assert finalized == []


def test_transformer_config_otherwise_runs_the_gemma4_validation(monkeypatch):
    # Full recompute is accepted: the single-pass forward replays identically under recompute.
    config, finalized = _bare_transformer_config(monkeypatch)
    config.finalize()
    assert finalized == [config]


def test_builder_builds_diffusion_gemma_and_applies_the_self_conditioning_freeze(monkeypatch):
    from megatron.bridge.models.diffusion_gemma import diffusion_gemma_builder as builder_module

    calls = []

    class _Model:
        def __init__(self):
            self.freeze_calls = []

        def freeze(self, **kwargs):
            self.freeze_calls.append(kwargs)

    def build(model_config, build_language_model, pg_collection, *args, model_class):
        calls.append((model_config, pg_collection, args, model_class))
        return _Model()

    monkeypatch.setattr(builder_module, "_build_gemma4_vl_model", build)
    model_config = DiffusionGemmaModelConfig.__new__(DiffusionGemmaModelConfig)
    builder = DiffusionGemmaModelBuilder.__new__(DiffusionGemmaModelBuilder)
    builder._model_config = model_config
    model_config.transformer = SimpleNamespace(audio_config=object())
    with pytest.raises(ValueError, match="does not support audio"):
        builder.build_model("pg", pre_process=True)

    model_config.transformer = SimpleNamespace(audio_config=None)
    model_config.freeze_self_conditioning = False
    model = builder.build_model("pg", pre_process=True, post_process=False, vp_stage=None)
    assert calls[-1][1:] == ("pg", (True, False, None), builder_module.DiffusionGemmaModel)
    assert model.freeze_calls == []

    model_config.freeze_self_conditioning = True
    model = builder.build_model("pg")
    assert model.freeze_calls == [
        {
            "freeze_language_model": False,
            "freeze_vision_model": False,
            "freeze_vision_projection": False,
            "freeze_self_conditioning": True,
        }
    ]

    builder._model_config = object()
    with pytest.raises(TypeError, match="Expected DiffusionGemmaModelConfig"):
        builder.build_model("pg")
