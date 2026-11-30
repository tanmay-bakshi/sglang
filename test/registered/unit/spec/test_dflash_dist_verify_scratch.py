"""Regression tests for distributed DFLASH top-k target verification scratch reuse.

Ensures cached `compact_draft_zeros` does not accumulate stale in-place mutations
written by `tree_speculative_sampling_target_only` (`speculative_sampling.cuh:92`)
across consecutive verify calls, verifies exact conditional CDF parity, and checks
sentinel slot fallback mapping in `_dist_verify_pack_decision_kernel`.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available()


@unittest.skipUnless(_HAS_CUDA, "CUDA required for Triton dist-verify kernels")
class TestDFlashDistVerifyScratch(CustomTestCase):
    def setUp(self):
        from sglang.srt.speculative import dflash_dist_verify as dv

        dv._DIST_VERIFY_SCRATCH.clear()
        self.device = torch.device("cuda:0")

    def test_repeated_rejections_do_not_poison_compact_draft_zeros(self):
        from sglang.srt.speculative import dflash_dist_verify as dv
        from sglang.srt.speculative.dflash_utils import (
            compute_dflash_sampling_correct_drafts_and_bonus,
        )

        L, V = 16, 4096
        configs = [
            (1, 64, 0.95, False),
            (1, 64, 1.0, False),
            (4, 64, 0.95, False),
            (4, 64, 0.95, True),
            (16, 64, 0.95, False),
            (2, 128, 0.95, False),
            (2, 32, 0.95, False),
        ]

        for bs, K, top_p, per_req_topk in configs:
            dv._DIST_VERIFY_SCRATCH.clear()
            torch.manual_seed(100 + bs + K)
            top_ks = torch.full((bs,), K, dtype=torch.int32, device=self.device)
            if per_req_topk and bs >= 2:
                top_ks[0] = max(4, K // 2)
            sampling_info = SimpleNamespace(
                temperatures=torch.ones((bs, 1), dtype=torch.float32, device=self.device),
                top_ks=top_ks,
                top_ps=torch.full((bs,), top_p, dtype=torch.float32, device=self.device),
                need_top_p_sampling=(top_p < 1.0),
                need_min_p_sampling=False,
                min_ps=torch.zeros((bs,), dtype=torch.float32, device=self.device),
            )

            peak_vals = torch.tensor(
                [18.0, 16.5, 15.2, 14.0], dtype=torch.bfloat16, device=self.device
            ).expand(bs * L, 4)
            for s in range(60):
                logits = (
                    torch.randn((bs * L, V), dtype=torch.bfloat16, device=self.device) * 1.5
                )
                top_ids = torch.randint(0, V, (bs * L, 4), device=self.device)
                logits.scatter_(1, top_ids, peak_vals)
                top_ids_3d = top_ids.view(bs, L, 4)
                cands = torch.zeros((bs, L), dtype=torch.int64, device=self.device)
                cands[:, 1:] = top_ids_3d[:, :-1, 0]
                for b in range(bs):
                    cands[b, 1] = top_ids_3d[b, 0, (s + b) % 3]

                u_chain = torch.rand((bs, L), dtype=torch.float32, device=self.device)
                u_final = torch.rand((bs,), dtype=torch.float32, device=self.device)

                dec = dv.dist_topk_sampling_verify_to_decision(
                    local_logits=logits,
                    candidates=cands,
                    sampling_info=sampling_info,
                    org_vocab_start=0,
                    tp_group=None,
                    final_logit_softcapping=30.0,
                    max_top_k=K,
                    uniform_top_k_value=None if per_req_topk else K,
                    uniform_samples=u_chain,
                    uniform_samples_for_final_sampling=u_final,
                )

                # Only the current step's rejected slot per batch item may be non-zero.
                cdz = dv._get_dist_verify_scratch(self.device, 1, bs, L, K)[4]
                nnz = int((cdz != 0).sum().item())
                self.assertLessEqual(
                    nnz,
                    bs,
                    f"Stale compact_draft_zeros entries leaked (bs={bs}, K={K}, nnz={nnz})",
                )

                soft_logits = 30.0 * torch.tanh(logits.float() / 30.0)
                ref_al, _ = compute_dflash_sampling_correct_drafts_and_bonus(
                    next_token_logits=soft_logits,
                    candidates=cands,
                    sampling_info=sampling_info,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                    uniform_samples=u_chain,
                    uniform_samples_for_final_sampling=u_final,
                    max_top_k=K,
                    uniform_top_k_value=None if per_req_topk else K,
                )

                als = dec[0].tolist()
                bonuses = dec[1].tolist()
                for b in range(bs):
                    self.assertEqual(als[b], int(ref_al[b].item()))
                    al = als[b]
                    bonus = bonuses[b]
                    req_k = int(top_ks[b].item())
                    row_logits = 30.0 * torch.tanh(logits[b * L + al].float() / 30.0)
                    vals, idx = torch.topk(row_logits, req_k, largest=True, sorted=True)
                    probs = torch.softmax(vals, dim=-1)
                    if top_p < 1.0:
                        csum_excl = torch.cumsum(probs, dim=-1) - probs
                        keep = (csum_excl < top_p) | (
                            torch.arange(req_k, device=self.device) == 0
                        )
                        pivot = probs[keep].min()
                        probs = torch.where(
                            probs >= pivot, probs, torch.zeros_like(probs)
                        )
                        probs = probs / probs.sum()
                    pos = (idx == bonus).nonzero(as_tuple=False)
                    self.assertGreater(pos.numel(), 0)
                    true_p = float(probs[int(pos[0, 0].item())].item())
                    if al < L - 1:
                        self.assertGreater(
                            true_p,
                            0.0,
                            f"Sampled zero-probability bonus token (bs={bs}, K={K}, step={s})",
                        )

    def test_conditional_cdf_grid_parity(self):
        from sglang.srt.speculative import dflash_dist_verify as dv

        L, V, K = 16, 4096, 64
        sampling_info = SimpleNamespace(
            temperatures=torch.ones((1, 1), dtype=torch.float32, device=self.device),
            top_ks=torch.full((1,), K, dtype=torch.int32, device=self.device),
            top_ps=torch.full((1,), 0.95, dtype=torch.float32, device=self.device),
            need_top_p_sampling=True,
            need_min_p_sampling=False,
            min_ps=torch.zeros((1,), dtype=torch.float32, device=self.device),
        )
        logits = torch.full((L, V), -10.0, dtype=torch.bfloat16, device=self.device)
        logits[:, 10] = 2.0
        logits[:, 20] = 1.49
        logits[:, 30] = 1.08
        cands = torch.zeros((1, L), dtype=torch.int64, device=self.device)
        cands[0, 1] = 10
        u_chain = torch.full((1, L), 0.9999, dtype=torch.float32, device=self.device)

        n_grid = 1000
        counts = {}
        for i in range(n_grid):
            u_final = torch.tensor(
                [(i + 0.5) / n_grid], dtype=torch.float32, device=self.device
            )
            dec = dv.dist_topk_sampling_verify_to_decision(
                local_logits=logits,
                candidates=cands,
                sampling_info=sampling_info,
                org_vocab_start=0,
                tp_group=None,
                final_logit_softcapping=30.0,
                max_top_k=K,
                uniform_top_k_value=K,
                uniform_samples=u_chain,
                uniform_samples_for_final_sampling=u_final,
            )
            bon = int(dec[1, 0].item())
            counts[bon] = counts.get(bon, 0) + 1

        compact_probs = dv._get_dist_verify_scratch(self.device, 1, 1, L, K)[3]
        p = compact_probs[0, 0, :3].tolist()
        expected_20 = p[1] / (p[1] + p[2])
        self.assertEqual(set(counts.keys()), {20, 30})
        self.assertAlmostEqual(counts[20] / n_grid, expected_20, delta=0.002)

    def test_pack_decision_kernel_maps_sentinel_slot_to_rank_zero(self):
        import triton
        from sglang.srt.speculative.dflash_dist_verify import (
            _dist_verify_pack_decision_kernel,
        )

        bs, L, K = 3, 16, 64
        accept_token_num = torch.tensor([0, 2, 1], dtype=torch.int32, device=self.device)
        accept_index = torch.arange(bs * L, dtype=torch.int32, device=self.device).view(
            bs, L
        )
        predicts = torch.zeros((bs * L,), dtype=torch.int32, device=self.device)
        # b=0 -> sentinel slot K (out-of-range, must map to rank 0)
        predicts[accept_index[0, 0]] = K
        # b=1 -> valid slot 5
        predicts[accept_index[1, 2]] = 5
        # b=2 -> negative slot (out-of-range, must map to rank 0)
        predicts[accept_index[2, 1]] = -1

        topk_ids = torch.arange(
            bs * L * K, dtype=torch.int64, device=self.device
        ).view(bs, L, K)
        decision_buf = torch.empty((2, bs), dtype=torch.int64, device=self.device)
        _dist_verify_pack_decision_kernel[(1,)](
            accept_token_num,
            accept_index,
            predicts,
            topk_ids,
            decision_buf,
            bs,
            K=K,
            L=L,
            BLOCK_B=max(32, triton.next_power_of_2(bs)),
            num_warps=2,
        )
        self.assertEqual(
            decision_buf[1, 0].item(), topk_ids[0, 0, 0].item()
        )
        self.assertEqual(
            decision_buf[1, 1].item(), topk_ids[1, 2, 5].item()
        )
        self.assertEqual(
            decision_buf[1, 2].item(), topk_ids[2, 1, 0].item()
        )


if __name__ == "__main__":
    unittest.main()
