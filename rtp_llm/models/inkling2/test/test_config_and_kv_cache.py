"""Unit tests for Inkling2 / Inkling2Loop / Inkling2DSpark config and KV/conv cache specs."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
import unittest

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import _model_type_to_module
from rtp_llm.models.inkling2.config import (
    Inkling2DSparkConfig,
    Inkling2QuantInfo,
    Inkling2TextConfig,
    validate_inkling2_config_json,
)
from rtp_llm.models.inkling2.dspark import (
    DSPARK_KV_FULL_TAG,
    DSPARK_KV_LOCAL_TAG,
    Inkling2DSpark,
    build_inkling2_dspark_kv_cache_spec_descs,
)
from rtp_llm.models.inkling2.inkling2 import Inkling2, Inkling2Loop
from rtp_llm.models.inkling2.kv_cache import (
    build_inkling2_kv_cache_spec_descs,
    conv_cache_row_elems,
    conv_cache_tag,
    kv_cache_tag,
)


def _sample_inkling2_loop_json() -> dict:
    return {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "vocab_size": 152064,
            "unpadded_vocab_size": 152000,
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "local_layer_ids": [i for i in range(24) if i % 4 != 3],
            "sliding_window_size": 1024,
            "sconv_kernel_size": 4,
            "rms_norm_eps": 1e-6,
            "model_max_length": 131072,
            "log_scaling_n_floor": 1024,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "final_logit_softcapping": 30.0,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": True,
            },
        },
        "vision_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 23,
            "num_attention_heads": 16,
            "layer_norm_eps": 1e-5,
            "mlp_ratio": 4.0,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "posemb_grid_size": 16,
            "projection_hidden_dim": 4096,
            "projector_bias": True,
        },
        "mtp_config": {
            "num_hidden_layers": 3,
            "hidden_size": 2304,
            "intermediate_size": 6144,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 131072,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "sliding_window_size": 1024,
            "local_layer_ids": [0, 1],
            "target_layer_ids": [0, 11, 23, 35, 48],
            "block_size": 8,
            "mask_token_id": 151999,
            "markov_rank": 128,
            "markov_head_type": "rnn_hidden",
        },
    }


class TestInkling2ConfigAndKVCache(unittest.TestCase):
    def test_factory_registration(self):
        for model_type in ("inkling2", "inkling2_loop", "inkling2_dspark"):
            self.assertIn(model_type, _model_type_to_module)

    def test_text_config_and_loop_visits(self):
        raw = _sample_inkling2_loop_json()
        cfg = Inkling2TextConfig.from_dict(raw["text_config"])
        self.assertTrue(cfg.is_looped)
        self.assertEqual(cfg.loop_core_layers, range(6, 18))
        self.assertEqual(cfg.num_loop_passes, 3)
        self.assertEqual(cfg.num_layer_visits, 48)
        self.assertEqual(cfg.layer_visit_ids(0), [0])
        self.assertEqual(cfg.layer_visit_ids(6), [6, 18, 30])
        self.assertEqual(cfg.layer_visit_ids(18), [42])
        self.assertEqual(cfg.layer_visit_ids(23), [47])

    def test_varloop_override_and_validation(self):
        raw = _sample_inkling2_loop_json()
        tc = dict(raw["text_config"], loop_num_passes=2, loop_share_cache=True)
        cfg = Inkling2TextConfig.from_dict(tc)
        self.assertEqual(cfg.num_loop_passes, 2)
        self.assertEqual(cfg.num_layer_visits, 36)
        self.assertTrue(cfg.loop_share_cache)

        # Non-varloop checkpoint must reject loop_num_passes override
        tc_fixed = dict(raw["text_config"], loop_num_passes=2)
        tc_fixed["loop_config"] = dict(raw["text_config"]["loop_config"], is_varloop=False)
        with self.assertRaises(ValueError):
            Inkling2TextConfig.from_dict(tc_fixed)

        # Non-looped model parses cleanly without loop_config
        tc_plain = dict(raw["text_config"], loop_config=None)
        cfg_plain = Inkling2TextConfig.from_dict(tc_plain)
        self.assertFalse(cfg_plain.is_looped)
        self.assertEqual(cfg_plain.num_layer_visits, 24)

        # Mismatched model_type vs loop_config must fail validation
        raw_bad = dict(raw, model_type="inkling2")
        with self.assertRaises(ValueError):
            validate_inkling2_config_json(raw_bad)

    def test_quant_info_mixed_nvfp4_mxfp8(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            qcfg = {
                "model": {
                    "parameter_groups": [
                        {
                            "compute_dtype": "nvfp4",
                            "tensors": [
                                "model.llm.layers.0.mlp.experts.w13_weight",
                                "model.llm.layers.0.mlp.experts.w2_weight",
                            ],
                        },
                        {
                            "compute_dtype": "mxfp8",
                            "tensors": [
                                "model.llm.layers.20.mlp.experts.w13_weight",
                                "model.llm.layers.20.mlp.experts.w2_weight",
                            ],
                        },
                        {
                            "compute_dtype": "bfloat16",
                            "tensors": [
                                "model.llm.layers.21.mlp.experts.w13_weight",
                            ],
                        },
                    ]
                }
            }
            with open(os.path.join(tmpdir, "hf_quant_config.json"), "w") as f:
                json.dump(qcfg, f)
            qinfo = Inkling2QuantInfo.from_checkpoint(tmpdir)
            self.assertIsNotNone(qinfo)
            self.assertEqual(qinfo.layer_expert_format(0), "nvfp4")
            self.assertEqual(qinfo.layer_expert_format(20), "mxfp8")
            self.assertEqual(qinfo.layer_expert_format(21), "bfloat16")

    def test_create_config_from_json_and_kv_cache_specs(self):
        raw = _sample_inkling2_loop_json()
        validate_inkling2_config_json(raw)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Inkling2Loop._create_config_from_json(tmpdir, raw)
        self.assertIsInstance(cfg, ModelConfig)
        self.assertEqual(cfg.num_layers, 24)
        self.assertEqual(cfg.hidden_size, 2304)
        self.assertEqual(cfg.vocab_size, 152000)
        self.assertIsNotNone(cfg.inkling2_text_config)
        self.assertIsNotNone(cfg.inkling2_vision_config)

        # Standard per-pass KV + conv cache specs (3 passes)
        per_layer_specs = build_inkling2_kv_cache_spec_descs(cfg.inkling2_text_config)
        self.assertEqual(len(per_layer_specs), 24)

        # Prelude layer 0 (local): kv_local_p0 + conv_p0
        self.assertEqual(
            [s.tag for s in per_layer_specs[0]],
            [kv_cache_tag(True, 0), conv_cache_tag(0)],
        )
        # Core layer 6 (local): 3 kv_local + 3 conv
        self.assertEqual(
            [s.tag for s in per_layer_specs[6]],
            [
                kv_cache_tag(True, 0),
                kv_cache_tag(True, 1),
                kv_cache_tag(True, 2),
                conv_cache_tag(0),
                conv_cache_tag(1),
                conv_cache_tag(2),
            ],
        )
        # Core layer 7 (full): 3 kv_full + 3 conv
        self.assertEqual(
            [s.tag for s in per_layer_specs[7]],
            [
                kv_cache_tag(False, 0),
                kv_cache_tag(False, 1),
                kv_cache_tag(False, 2),
                conv_cache_tag(0),
                conv_cache_tag(1),
                conv_cache_tag(2),
            ],
        )
        # Verify conv row width is TP-invariant
        conv_spec = next(s for s in per_layer_specs[0] if s.tag == conv_cache_tag(0))
        expected_elems = conv_cache_row_elems(cfg.inkling2_text_config)
        self.assertEqual(expected_elems, 2 * (8 * 128) + 2 * 2304)
        self.assertEqual(conv_spec.entry_elems, expected_elems)

        # Verify pickle roundtrip (required by RTP-LLM worker IPC)
        rt = pickle.loads(pickle.dumps(per_layer_specs))
        self.assertEqual(
            [[s.tag for s in layer] for layer in rt],
            [[s.tag for s in layer] for layer in per_layer_specs],
        )

        # Verify loop_share_cache shares KV (pass 0 only) while keeping per-pass conv
        tc_shared = dict(raw["text_config"], loop_share_cache=True)
        cfg_shared = Inkling2TextConfig.from_dict(tc_shared)
        specs_shared = build_inkling2_kv_cache_spec_descs(cfg_shared)
        self.assertEqual(
            [s.tag for s in specs_shared[6]],
            [
                kv_cache_tag(True, 0),
                conv_cache_tag(0),
                conv_cache_tag(1),
                conv_cache_tag(2),
            ],
        )

    def test_dspark_config_and_kv_cache_specs(self):
        raw = _sample_inkling2_loop_json()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(raw, f)
            dspark_model_cfg = Inkling2DSpark._create_config(tmpdir)
        self.assertEqual(dspark_model_cfg.num_layers, 3)
        dcfg: Inkling2DSparkConfig = dspark_model_cfg.inkling2_dspark_config
        self.assertEqual(dcfg.dspark_block_size, 7)
        self.assertEqual(dcfg.draft_block_size, 8)
        per_layer = build_inkling2_dspark_kv_cache_spec_descs(dcfg)
        self.assertEqual(len(per_layer), 3)
        self.assertEqual([s.tag for s in per_layer[0]], [DSPARK_KV_LOCAL_TAG])
        self.assertEqual([s.tag for s in per_layer[1]], [DSPARK_KV_LOCAL_TAG])
        self.assertEqual([s.tag for s in per_layer[2]], [DSPARK_KV_FULL_TAG])


if __name__ == "__main__":
    unittest.main()
