"""GPU tests for Inkling2 vision encoder, image processor, and DSpark draft model."""

from __future__ import annotations

import importlib.util
import os
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.config import Inkling2DSparkConfig, Inkling2VisionConfig
from rtp_llm.models.inkling2.dspark import (
    DSPARK_KV_FULL_TAG,
    DSPARK_KV_LOCAL_TAG,
    Inkling2DSparkW,
)
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.models_py.model_desc.inkling2_dspark import (
    Inkling2DSparkModel,
    Inkling2MarkovHead,
)
from rtp_llm.models_py.modules.inkling2.ops.dspark import (
    add_softcap,
    markov_gate,
    mix_rmsnorm,
    silu_and_mul,
)
from rtp_llm.models_py.modules.inkling2.vision import Inkling2VisionEncoder
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.model_weight import W


def _load_inkling2_processor_module():
    """Load inkling2_processor directly (avoids protobuf dependency in multimodal_util)."""
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )
    path = os.path.join(
        repo_root,
        "rtp_llm",
        "multimodal",
        "multimodal_mixins",
        "inkling2",
        "inkling2_processor.py",
    )
    spec = importlib.util.spec_from_file_location("inkling2_processor_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockLayerCache:
    def __init__(self, tensor: torch.Tensor, page_size: int) -> None:
        self.kv_cache_base = tensor
        self.seq_size_per_block = page_size


class _MockKVCache:
    def __init__(self, caches: dict[tuple[int, str], _MockLayerCache]) -> None:
        self._caches = caches

    def get_layer_cache(self, layer_id: int, tag: str = "") -> _MockLayerCache:
        return self._caches[(layer_id, tag)]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2VisionAndDSpark(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.device = torch.device("cuda")

    def test_image_processor_padding_and_rgba(self):
        proc_mod = _load_inkling2_processor_module()
        proc = proc_mod.Inkling2ImageProcessor(patch_size=40)
        # RGB image: 50x30 -> cell_size=40 -> 1 row x 2 cols = 2 patches of (40, 40, 3)
        arr = np.full((30, 50, 3), 255, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        out = proc.preprocess([img])
        px = out["vision_pixels"]
        grid = out["vision_grid_thw"]
        self.assertEqual(px.shape, (2, 40, 40, 3))
        self.assertEqual(grid.tolist(), [[1, 1, 2]])
        # First cell [0..30, 0..40) is 255, [30..40, :] is padded with -1
        self.assertTrue(torch.allclose(px[0, :30, :40], torch.full((30, 40, 3), 255.0, dtype=torch.bfloat16)))
        self.assertTrue(torch.allclose(px[0, 30:, :], torch.full((10, 40, 3), -1.0, dtype=torch.bfloat16)))
        # Second cell [0..30, 0..10) is 255, [:, 10:] is -1
        self.assertTrue(torch.allclose(px[1, :30, :10], torch.full((30, 10, 3), 255.0, dtype=torch.bfloat16)))
        self.assertTrue(torch.allclose(px[1, :30, 10:], torch.full((30, 30, 3), -1.0, dtype=torch.bfloat16)))

        # RGBA image with alpha=0 composites onto 8px checkerboard (values 153 and 204)
        rgba = np.zeros((40, 40, 4), dtype=np.uint8)
        img_rgba = Image.fromarray(rgba, mode="RGBA")
        out_rgba = proc.preprocess([img_rgba])
        px_rgba = out_rgba["vision_pixels"]
        self.assertEqual(px_rgba.shape, (1, 40, 40, 3))
        self.assertEqual(float(px_rgba.min()), 153.0)
        self.assertEqual(float(px_rgba.max()), 204.0)

    def test_vision_encoder_weight_loading_and_forward(self):
        vcfg = Inkling2VisionConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            layer_norm_eps=1e-5,
            mlp_ratio=4.0,
            native_patch_size=8,
            adapter_merge_size=2,
            posemb_grid_size=4,
            projection_hidden_dim=256,
            projector_bias=True,
        )
        text_hidden = 192
        encoder = Inkling2VisionEncoder(vcfg.to_dict(), text_hidden_size=text_hidden).to(
            device=self.device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            for name, p in encoder.named_parameters():
                if "ln" in name and "weight" in name:
                    p.fill_(1.0)
                    p.add_(torch.randn_like(p) * 0.05)
                elif "gamma" in name:
                    p.fill_(0.1)
                else:
                    p.normal_(0.0, 0.05)

        # Verify split q_proj / k_proj / v_proj weight loading matches exact fused weights
        sd = encoder.state_dict()
        split_weights = []
        for k, v in sd.items():
            if k.endswith(".self_attn.qkv.weight"):
                prefix = k[: -len(".self_attn.qkv.weight")]
                q, kk, vv = v.chunk(3, dim=0)
                split_weights.append((f"{prefix}.self_attn.q_proj.weight", q.clone()))
                split_weights.append((f"{prefix}.self_attn.k_proj.weight", kk.clone()))
                split_weights.append((f"{prefix}.self_attn.v_proj.weight", vv.clone()))
            elif k.endswith(".self_attn.qkv.bias"):
                prefix = k[: -len(".self_attn.qkv.bias")]
                q, kk, vv = v.chunk(3, dim=0)
                split_weights.append((f"{prefix}.self_attn.q_proj.bias", q.clone()))
                split_weights.append((f"{prefix}.self_attn.k_proj.bias", kk.clone()))
                split_weights.append((f"{prefix}.self_attn.v_proj.bias", vv.clone()))
            else:
                split_weights.append((k, v.clone()))

        encoder2 = Inkling2VisionEncoder(vcfg.to_dict(), text_hidden_size=text_hidden).to(
            device=self.device, dtype=torch.bfloat16
        )
        encoder2.load_weights(split_weights)

        # Two images: grid (2, 3) = 6 merged patches and grid (1, 2) = 2 merged patches -> 8 total
        # side = native_patch_size * adapter_merge_size = 16
        pixels = torch.randint(
            0, 256, (8, 16, 16, 3), device=self.device
        ).to(torch.bfloat16)
        pixels[0, 12:, :, :] = -1.0  # test padding sentinel handling
        grid_thw = torch.tensor([[1, 2, 3], [1, 1, 2]], dtype=torch.int64)

        out1 = encoder(pixels, grid_thw)
        out2 = encoder2(pixels, grid_thw)
        self.assertEqual(out1.shape, (8, text_hidden))
        self.assertTrue(torch.isfinite(out1).all())
        torch.testing.assert_close(out1, out2, atol=1e-4, rtol=1e-4)

    def test_dspark_ops_and_markov_head(self):
        T, K, D = 7, 4, 128
        eps = 1e-6
        targets = torch.randn(T, K, D, device=self.device, dtype=torch.bfloat16)
        alpha = torch.softmax(torch.randn(K, device=self.device, dtype=torch.float32), dim=-1)
        nw = torch.randn(D, device=self.device, dtype=torch.bfloat16)
        y = mix_rmsnorm(targets, alpha, nw, eps)
        mixed = (targets.float() * alpha[None, :, None]).sum(dim=1)
        ref = (
            mixed
            * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
            * nw.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)

        gu = torch.randn(T, 256, device=self.device, dtype=torch.bfloat16)
        sm = silu_and_mul(gu)
        g, u = gu.chunk(2, dim=-1)
        torch.testing.assert_close(
            sm, (F.silu(g.float()) * u.float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2
        )

        a = torch.randn(T, 256, device=self.device, dtype=torch.bfloat16) * 5.0
        b = torch.randn(T, 256, device=self.device, dtype=torch.bfloat16) * 5.0
        sc = add_softcap(a, b, 30.0)
        sc_ref = (30.0 * torch.tanh((a.float() + b.float()) / 30.0)).to(torch.bfloat16)
        torch.testing.assert_close(sc, sc_ref, atol=2e-2, rtol=2e-2)

        B, R = 4, 64
        raw = torch.randn(B, 3 * R, device=self.device, dtype=torch.float32)
        state = torch.randn(B, R, device=self.device, dtype=torch.bfloat16)
        ns, lat = markov_gate(raw, state)
        g_raw, c_raw, o_raw = raw.to(torch.bfloat16).float().chunk(3, dim=-1)
        g_sig = torch.sigmoid(g_raw).to(torch.bfloat16).float()
        c_th = torch.tanh(c_raw).to(torch.bfloat16).float()
        ref_ns = (g_sig * state.float() + (1.0 - g_sig) * c_th).to(torch.bfloat16)
        ref_lat = torch.tanh(o_raw).to(torch.bfloat16)
        torch.testing.assert_close(ns, ref_ns, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lat, ref_lat, atol=2e-2, rtol=2e-2)

        vocab = 256
        dcfg = Inkling2DSparkConfig(
            num_hidden_layers=2,
            hidden_size=D,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=vocab,
            padded_vocab_size=vocab,
            max_position_embeddings=512,
            rope_theta=10000.0,
            rms_norm_eps=eps,
            sliding_window_size=64,
            local_layer_ids=[0],
            target_layer_ids=[0, 2],
            block_size=4,
            mask_token_id=vocab - 1,
            markov_rank=R,
            final_logit_softcapping=30.0,
        )
        gw = {
            Inkling2DSparkW.markov_w1: torch.randn(vocab, R, device=self.device, dtype=torch.bfloat16) * 0.1,
            Inkling2DSparkW.markov_rnn_proj_w: torch.randn(3 * R, 2 * R + 2 * D, device=self.device, dtype=torch.bfloat16) * 0.1,
            Inkling2DSparkW.markov_rnn_proj_b: torch.randn(3 * R, device=self.device, dtype=torch.bfloat16) * 0.1,
            Inkling2DSparkW.markov_hidden_out_w: torch.randn(D, R, device=self.device, dtype=torch.bfloat16) * 0.1,
            Inkling2DSparkW.markov_hidden_out_b: torch.randn(D, device=self.device, dtype=torch.bfloat16) * 0.1,
            Inkling2DSparkW.markov_dflare_norm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
        }
        lm_head = torch.randn(vocab, D, device=self.device, dtype=torch.bfloat16) * 0.1
        mhead = Inkling2MarkovHead(dcfg, gw)
        mhead.fold(lm_head)

        hidden = torch.randn(B, 3, D, device=self.device, dtype=torch.bfloat16)
        f_rnn = torch.randn(B, D, device=self.device, dtype=torch.bfloat16)
        ctx = mhead.context(hidden.reshape(B * 3, D), f_rnn)
        prev_toks = torch.randint(0, vocab, (B,), device=self.device, dtype=torch.int32)
        st = torch.zeros(B, R, device=self.device, dtype=torch.bfloat16)
        ns2, bias = mhead.step(st, prev_toks, ctx[0])

        prev_emb = F.embedding(prev_toks.long(), gw[Inkling2DSparkW.markov_w1])
        full_in = torch.cat([st.float(), prev_emb.float(), hidden[:, 0].float(), f_rnn.float()], dim=-1)
        raw_ref = F.linear(
            full_in,
            gw[Inkling2DSparkW.markov_rnn_proj_w].float(),
            gw[Inkling2DSparkW.markov_rnn_proj_b].float(),
        )
        ns_ref, lat_ref = markov_gate(raw_ref, st)
        h_delta = F.linear(
            lat_ref.float(),
            gw[Inkling2DSparkW.markov_hidden_out_w].float(),
            gw[Inkling2DSparkW.markov_hidden_out_b].float(),
        )
        bias_ref = F.linear(h_delta, lm_head.float()).to(torch.bfloat16)
        torch.testing.assert_close(ns2, ns_ref, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(bias, bias_ref, atol=3e-2, rtol=2e-2)

    def test_dspark_model_commit_and_propose_via_mixin(self):
        D, inter, H, H_kv, HD = 128, 256, 4, 2, 32
        vocab = 256
        block = 4
        page_size = 16
        dcfg = Inkling2DSparkConfig(
            num_hidden_layers=2,
            hidden_size=D,
            intermediate_size=inter,
            num_attention_heads=H,
            num_key_value_heads=H_kv,
            head_dim=HD,
            vocab_size=vocab,
            padded_vocab_size=vocab,
            max_position_embeddings=512,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            sliding_window_size=32,
            local_layer_ids=[0],
            target_layer_ids=[0, 1, 2],
            block_size=block,
            mask_token_id=vocab - 1,
            markov_rank=32,
            final_logit_softcapping=30.0,
        )
        mcfg = ModelConfig()
        mcfg.num_layers = 2
        mcfg.hidden_size = D
        mcfg.vocab_size = vocab
        mcfg.max_seq_len = 512
        mcfg.inkling2_dspark_config = dcfg
        pcfg = ParallelismConfig()

        def randw(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16) * 0.1

        global_w = {
            W.embedding: randw(vocab, D),
            W.lm_head: randw(vocab, D),
            Inkling2W.embed_norm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
            Inkling2DSparkW.final_norm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
            Inkling2DSparkW.mask_embed: randw(D),
            Inkling2DSparkW.fuse_weight: torch.randn(3, 3, device=self.device, dtype=torch.float32),
            Inkling2DSparkW.markov_w1: randw(vocab, 32),
            Inkling2DSparkW.markov_rnn_proj_w: randw(96, 64 + 2 * D),
            Inkling2DSparkW.markov_rnn_proj_b: randw(96),
            Inkling2DSparkW.markov_hidden_out_w: randw(D, 32),
            Inkling2DSparkW.markov_hidden_out_b: randw(D),
            Inkling2DSparkW.markov_dflare_norm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
        }
        layer_ws = []
        for _ in range(2):
            layer_ws.append(
                {
                    Inkling2DSparkW.input_layernorm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.post_attention_layernorm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.dflare_norm: torch.ones(D, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.q_proj: randw(H * HD, D),
                    Inkling2DSparkW.k_proj: randw(H_kv * HD, D),
                    Inkling2DSparkW.v_proj: randw(H_kv * HD, D),
                    Inkling2DSparkW.o_proj: randw(D, H * HD),
                    Inkling2DSparkW.k_proj_ctx: randw(H_kv * HD, D),
                    Inkling2DSparkW.v_proj_ctx: randw(H_kv * HD, D),
                    Inkling2DSparkW.q_norm: torch.ones(HD, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.k_norm: torch.ones(HD, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.k_norm_ctx: torch.ones(HD, device=self.device, dtype=torch.bfloat16),
                    Inkling2DSparkW.gate_proj: randw(inter, D),
                    Inkling2DSparkW.up_proj: randw(inter, D),
                    Inkling2DSparkW.down_proj: randw(D, inter),
                }
            )
        mw = ModelWeights(2, self.device, torch.bfloat16)
        mw.global_weights = global_w
        mw.weights = layer_ws

        model = Inkling2DSparkModel(mcfg, pcfg, mw, max_generate_batch_size=8)

        kv0 = torch.zeros(8, 2, H_kv, page_size, HD, device=self.device, dtype=torch.bfloat16)
        kv1 = torch.zeros(8, 2, H_kv, page_size, HD, device=self.device, dtype=torch.bfloat16)
        model.kv_cache = _MockKVCache(
            {
                (0, DSPARK_KV_LOCAL_TAG): _MockLayerCache(kv0, page_size),
                (1, DSPARK_KV_FULL_TAG): _MockLayerCache(kv1, page_size),
            }
        )

        bt = torch.tensor([[0, 1], [2, 3]], device=self.device, dtype=torch.int32)
        commit_attn = SimpleNamespace(
            input_lengths=torch.tensor([5, 7], dtype=torch.int32),
            input_lengths_device=torch.tensor([5, 7], dtype=torch.int32, device=self.device),
            prefix_lengths=torch.tensor([0, 0], dtype=torch.int32),
            prefix_lengths_device=torch.tensor([0, 0], dtype=torch.int32, device=self.device),
            kv_cache_block_id_device=bt,
        )
        features = torch.randn(12, 3 * D, device=self.device, dtype=torch.bfloat16)
        commit_inputs = SimpleNamespace(
            input_ids=torch.randint(0, vocab, (12,), dtype=torch.int32, device=self.device),
            input_hiddens=features,
            attention_inputs=commit_attn,
        )
        commit_out = model.forward_commit(commit_inputs)
        self.assertEqual(commit_out.hidden_states.shape, (12, 3 * D))
        self.assertGreater(float(kv0[0].abs().sum()), 0.0)
        self.assertGreater(float(kv1[2].abs().sum()), 0.0)

        propose_attn = SimpleNamespace(
            prefix_lengths=torch.tensor([5, 7], dtype=torch.int32),
            prefix_lengths_device=torch.tensor([5, 7], dtype=torch.int32, device=self.device),
            kv_cache_block_id_device=bt,
        )
        anchor_ids = torch.tensor(
            [11, 0, 0, 0, 27, 0, 0, 0], dtype=torch.int32, device=self.device
        )
        propose_inputs = SimpleNamespace(
            input_ids=anchor_ids,
            input_hiddens=None,
            attention_inputs=propose_attn,
        )
        prop_out = model.forward_propose(propose_inputs)
        self.assertEqual(prop_out.hidden_states.shape, (2 * block, D))
        self.assertTrue(torch.isfinite(prop_out.hidden_states).all())

        pos_direct = torch.cat(
            [
                torch.arange(5, 5 + block, dtype=torch.int32, device=self.device),
                torch.arange(7, 7 + block, dtype=torch.int32, device=self.device),
            ]
        )
        direct_out = model.propose_block_hidden(
            input_ids=anchor_ids,
            positions=pos_direct,
            committed_lengths=torch.tensor([5, 7], dtype=torch.int32, device=self.device),
            attention_inputs=propose_attn,
        )
        torch.testing.assert_close(prop_out.hidden_states, direct_out, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
