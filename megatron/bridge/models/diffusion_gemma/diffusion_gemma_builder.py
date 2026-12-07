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

"""Model builder for DiffusionGemma."""

from functools import partial

from megatron.bridge.models.diffusion_gemma.diffusion_gemma_config import DiffusionGemmaModelConfig
from megatron.bridge.models.diffusion_gemma.modeling_diffusion_gemma.model import (
    DiffusionGemmaModel,
)
from megatron.bridge.models.gemma.gemma4_builder import Gemma4ModelBuilder
from megatron.bridge.models.gemma_vl.gemma4_vl_builder import (
    Gemma4VLModelBuilder,
    _build_gemma4_vl_model,
)
from megatron.core.process_groups_config import ProcessGroupCollection


class DiffusionGemmaModelBuilder(Gemma4VLModelBuilder):
    """Build ``DiffusionGemmaModel``: the Gemma 4 vision-language MoE model plus self-conditioning."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> DiffusionGemmaModel:
        """Build a DiffusionGemma model.

        Args:
            pg_collection: Process groups used for distributed construction.
            pre_process: Whether to build the embeddings, the vision encoder and self-conditioning.
            post_process: Whether to build the language-model output layer.
            vp_stage: Virtual pipeline stage.

        Returns:
            A DiffusionGemma model.

        Raises:
            TypeError: If the builder was given another model config.
            ValueError: If ``vision_config`` or ``text_config`` is unset, or an audio config is set.
        """
        model_config = self._model_config
        if not isinstance(model_config, DiffusionGemmaModelConfig):
            raise TypeError(
                f"Expected DiffusionGemmaModelConfig, got {type(model_config).__name__}."
            )
        if model_config.audio_config is not None:
            raise ValueError("DiffusionGemma does not support audio inputs")
        model = _build_gemma4_vl_model(
            model_config,
            partial(Gemma4ModelBuilder.build_model, self, pg_collection),
            pg_collection,
            pre_process,
            post_process,
            vp_stage,
            model_class=DiffusionGemmaModel,
        )
        if model_config.freeze_self_conditioning:
            model.freeze(
                freeze_language_model=False,
                freeze_vision_model=False,
                freeze_vision_projection=False,
                freeze_self_conditioning=True,
            )
        return model


__all__ = ["DiffusionGemmaModelBuilder"]
