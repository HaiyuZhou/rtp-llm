"""Inkling2 / Inkling2 Mini multimodal mixin registration for RTP-LLM."""

from __future__ import annotations

from typing import Any, List

import torch
from PIL import Image

from rtp_llm.models_py.modules.inkling2.vision import Inkling2VisionEncoder
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalMixin,
    BaseVitWeights,
)
from rtp_llm.multimodal.multimodal_mixins.inkling2.inkling2_processor import (
    Inkling2ImageProcessor,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    ImageEmbeddingInterface,
)


class Inkling2VitWeights(BaseVitWeights):
    def _set_weight_prefix(self) -> None:
        self._ckpt_prefix = "model.visual."
        self._ft_prefix = "self.mm_part.encoder."

    def _get_vit_params(self, vit_part, with_prefix: bool = False) -> None:
        for vit_name, vit in vit_part.items():
            if isinstance(vit, torch.nn.Module):
                prefix = (vit_name + ".") if (len(vit_part) >= 2 or with_prefix) else ""
                for name, _ in vit.named_parameters():
                    if ".self_attn.qkv_proj." in name:
                        for proj in ("q_proj", "k_proj", "v_proj"):
                            self.weight_names.append(
                                prefix
                                + name.replace(
                                    ".self_attn.qkv_proj.", f".self_attn.{proj}."
                                )
                            )
                    else:
                        self.weight_names.append(prefix + name)
            elif isinstance(vit, torch.nn.Parameter):
                self.weight_names.append(vit_name)
            else:
                raise Exception("Unknown vit part type")


class Inkling2VisionEmbedding(ImageEmbeddingInterface, torch.nn.Module):
    def __init__(self, vision_config: dict[str, Any], text_hidden_size: int) -> None:
        torch.nn.Module.__init__(self)
        self.encoder = Inkling2VisionEncoder(vision_config, text_hidden_size)
        side = self.encoder.patch_size * self.encoder.merge_size
        self.processor = Inkling2ImageProcessor(patch_size=side)

    @property
    def _device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @torch.inference_mode()
    def image_embedding(self, images: List[Image.Image]) -> torch.Tensor:
        if not images:
            return torch.empty(
                (0, self.encoder.text_hidden_size),
                dtype=torch.bfloat16,
                device=self._device,
            )
        batch = self.processor.preprocess(images)
        pixels = batch["vision_pixels"].to(device=self._device, non_blocking=True)
        grid_thw = batch["vision_grid_thw"]
        return self.encoder(pixels, grid_thw)


class Inkling2MultiModalMixin(BaseMultiModalMixin):
    @classmethod
    def _get_mm_module(cls, mm_related_params, vit_config):
        del vit_config
        vision_cfg = mm_related_params.config["vision_config"]
        text_hidden = int(mm_related_params.config["text_hidden_size"])
        return Inkling2VisionEmbedding(vision_cfg, text_hidden)

    def _init_multimodal(self) -> None:
        self.mm_part = self._get_mm_module(self.mm_related_params, self.vit_config)
        self.mm_related_params.vit_weights = Inkling2VitWeights(
            {"visual": self.mm_part.encoder}
        )

    def load_mm_weight(self, ctype, device) -> None:
        del ctype
        if not self.weights:
            raise RuntimeError(
                f"No Inkling2 vision weights loaded from {self.ckpt_path!r}"
            )
        self.mm_part.encoder.to(device=device)
        self.mm_part.encoder.load_weights(self.weights.items())
        self.mm_part.encoder.eval().requires_grad_(False)
        self.weights.clear()


register_multimodal_mixin(["inkling2", "inkling2_loop"], Inkling2MultiModalMixin)
