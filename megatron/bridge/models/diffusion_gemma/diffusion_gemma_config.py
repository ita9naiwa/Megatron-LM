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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/models/diffusion_gemma/diffusion_gemma_provider.py
# Source license: Apache-2.0.

"""Builder-backed model config for DiffusionGemma block-diffusion checkpoints."""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.gemma_vl.gemma4_vl_config import (
    Gemma4VLModelConfig,
    Gemma4VLTransformerConfig,
)
from megatron.bridge.models.transformer_config import TransformerConfig


@dataclass
class DiffusionGemmaTransformerConfig(Gemma4VLTransformerConfig):
    """Gemma 4 vision-language MoE decoder fields plus the ones DiffusionGemma's layers read."""

    global_image_bidirectional_attention: bool = True
    """Image tokens attend to each other in global layers too, not only in sliding ones."""

    final_logit_softcapping_in_fp32: bool = True
    """Softcap float32 logits, as HF DiffusionGemma does."""

    per_layer_type_attention_mask: bool = True
    """Core attention takes a ``[B, 2, S, S]`` mask as one complete mask per layer type (sliding,
    then full), applied as given. ``DiffusionGemmaModel.forward`` passes one."""

    def finalize(self) -> None:
        """Reject parallelism the single-pass forward does not implement, then validate."""
        if self.pipeline_model_parallel_size > 1 or self.context_parallel_size > 1:
            raise ValueError(
                "DiffusionGemma supports neither pipeline nor context parallelism: its forward "
                "runs the whole layer stack over one [prompt | canvas] sequence."
            )
        super().finalize()


@dataclass(kw_only=True)
class DiffusionGemmaModelConfig(Gemma4VLModelConfig):
    """Builder config for DiffusionGemma (``DiffusionGemmaForBlockDiffusion``)."""

    builder: ClassVar[str] = (
        "megatron.bridge.models.diffusion_gemma.diffusion_gemma_builder.DiffusionGemmaModelBuilder"
    )
    transformer_config_class: ClassVar[type[TransformerConfig]] = DiffusionGemmaTransformerConfig

    canvas_length: int = 256
    freeze_self_conditioning: bool = False


__all__ = ["DiffusionGemmaModelConfig", "DiffusionGemmaTransformerConfig"]
