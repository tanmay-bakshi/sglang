import unittest
from array import array
from collections import defaultdict
from typing import Any, ClassVar
from unittest import mock

import torch

from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    InsertParams,
    LoadBackResult,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host import mha as mha_pool_host
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    UnifiedTreeNode,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.common import Range
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestUnifiedHiCachePrefixExtension(CustomTestCase):
    """Verify mixed-residency metadata ownership and transfer scheduling.

    Hardware copy primitives are mocked. Native GPU qualification owns payload-byte
    and DMA correctness; these tests keep the production tree, allocator, controller
    queues/events, facade, and scheduler admission path active.
    """

    PAGE_SIZE: ClassVar[int] = 64
    SLIDING_WINDOW_SIZE: ClassVar[int] = 128
    KV_SIZE: ClassVar[int] = 1024
    NUM_LAYERS: ClassVar[int] = 24
    FULL_LAYER_IDS: ClassVar[tuple[int, ...]] = (3, 7, 11, 15, 19, 23)
    server_args: Any
    backup_transfer: mock.MagicMock
    load_transfer: mock.MagicMock

    def setUp(self) -> None:
        """Publish a scoped runtime configuration and disable pinned test buffers."""

        super().setUp()
        runtime_override = get_context().override_server_args(
            page_size=self.PAGE_SIZE,
            hicache_io_backend="direct",
            hicache_write_policy="write_through",
        )
        self.server_args = runtime_override.install()
        self.addCleanup(runtime_override.restore)

        original_factory = hybrid_pool_assembler.get_mha_host_pool_cls

        def unpinned_host_pool_factory(device_pool: Any) -> Any:
            """Return the production host-pool class with pinning disabled."""

            host_pool_class = original_factory(device_pool)

            def build_host_pool(*args: Any, **kwargs: Any) -> Any:
                """Construct a CPU-only host pool for the focused fixture."""

                kwargs["pin_memory"] = False
                return host_pool_class(*args, **kwargs)

            return build_host_pool

        host_pool_patch = mock.patch.object(
            hybrid_pool_assembler,
            "get_mha_host_pool_cls",
            side_effect=unpinned_host_pool_factory,
        )
        host_pool_patch.start()
        self.addCleanup(host_pool_patch.stop)

        backup_transfer_patch = mock.patch.object(
            mha_pool_host,
            "transfer_kv_all_layer_direct_lf_pf",
            create=True,
        )
        self.backup_transfer = backup_transfer_patch.start()
        self.addCleanup(backup_transfer_patch.stop)

        load_transfer_patch = mock.patch.object(
            mha_pool_host,
            "transfer_kv_per_layer_direct_pf_lf",
            create=True,
        )
        self.load_transfer = load_transfer_patch.start()
        self.addCleanup(load_transfer_patch.stop)

    def _build_cache(
        self,
    ) -> tuple[
        UnifiedRadixCache,
        SWATokenToKVPoolAllocator,
        ReqToTokenPool,
    ]:
        """Build the real unified Full+SWA tree and HiCache facade on CPU.

        :returns: Cache, device-slot allocator, and request pool.
        """

        device = "cpu"
        non_full_layer_ids = tuple(
            layer_id
            for layer_id in range(self.NUM_LAYERS)
            if layer_id not in self.FULL_LAYER_IDS
        )
        req_to_token_pool = ReqToTokenPool(
            size=8,
            max_context_len=self.KV_SIZE,
            device=device,
            enable_memory_saver=False,
        )
        kv_pool = SWAKVPool(
            size=self.KV_SIZE,
            size_swa=self.KV_SIZE,
            page_size=self.PAGE_SIZE,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=non_full_layer_ids,
            full_attention_layer_ids=self.FULL_LAYER_IDS,
            device=device,
        )
        allocator = SWATokenToKVPoolAllocator(
            size=self.KV_SIZE,
            size_swa=self.KV_SIZE,
            page_size=self.PAGE_SIZE,
            dtype=torch.bfloat16,
            device=device,
            kvcache=kv_pool,
            need_sort=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=self.PAGE_SIZE,
            sliding_window_size=self.SLIDING_WINDOW_SIZE,
            tree_components=(ComponentType.FULL, ComponentType.SWA),
        )
        cache = UnifiedRadixCache(params=params)
        cache.cache_init_params = params
        cache.init_hicache(self.server_args, params)
        cache.write_through_threshold = 1 << 30
        cache.load_back_threshold = 0
        self.addCleanup(cache.release_host_resources)
        return cache, allocator, req_to_token_pool

    def _alloc(
        self,
        allocator: SWATokenToKVPoolAllocator,
        num_tokens: int,
    ) -> torch.Tensor:
        """Allocate aligned Full and SWA slots and publish their mapping.

        :param allocator: Hybrid Full+SWA allocator.
        :param num_tokens: Number of logical token slots requested.
        :returns: Full-KV indices for the logical tokens.
        """

        aligned_tokens = (
            (num_tokens + self.PAGE_SIZE - 1) // self.PAGE_SIZE * self.PAGE_SIZE
        )
        full_indices = allocator.full_attn_allocator.alloc(aligned_tokens)
        swa_indices = allocator.swa_attn_allocator.alloc(aligned_tokens)
        if full_indices is None or swa_indices is None:
            self.fail(f"failed to allocate {aligned_tokens} cache slots")
        allocator.full_to_swa_index_mapping[full_indices] = swa_indices
        return full_indices[:num_tokens]

    def _insert(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        tokens: list[int],
    ) -> None:
        """Insert one page-aligned token sequence into the real tree.

        :param cache: Unified radix cache under test.
        :param allocator: Hybrid Full+SWA allocator.
        :param tokens: Complete prefix token sequence.
        """

        key = RadixKey(array("q", tokens))
        indices = self._alloc(allocator, len(tokens))
        cache.insert(InsertParams(key=key, value=indices[: len(key)]))

    def _build_chain(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
    ) -> tuple[list[UnifiedTreeNode], list[int]]:
        """Build a three-page prefix chain and return it in root order.

        :param cache: Unified radix cache under test.
        :param allocator: Hybrid Full+SWA allocator.
        :returns: Non-root nodes and the complete cached token sequence.
        """

        tokens: list[int] = []
        for page_index in range(3):
            page_start = (page_index + 1) * 10_000
            tokens.extend(range(page_start, page_start + self.PAGE_SIZE))
            self._insert(cache, allocator, tokens)

        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        chain: list[UnifiedTreeNode] = []
        node = cache.resolve_node_handle(match.last_device_node)
        while node is not cache.root_node:
            chain.append(node)
            node = node.parent
        chain.reverse()
        self.assertGreaterEqual(len(chain), 3)
        return chain, tokens

    def _backup_node(
        self,
        cache: UnifiedRadixCache,
        node: UnifiedTreeNode,
    ) -> None:
        """Back up the path through ``node`` using the production controller.

        :param cache: Unified radix cache under test.
        :param node: Deepest node whose path must be host-resident.
        """

        path: list[UnifiedTreeNode] = []
        cursor = node
        while cursor is not cache.root_node:
            path.append(cursor)
            cursor = cursor.parent
        for ancestor in reversed(path):
            if ancestor.backuped:
                continue
            action = cache.tree_core._build_backup_kv_action(
                ancestor,
                write_back=True,
            )
            written = cache._execute_and_commit_kv_backup(action, write_back=True)
            self.assertGreater(written, 0)
        cache.writing_check(write_back=True)
        self.assertTrue(node.backuped)

    def _evict_swa_only(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        node: UnifiedTreeNode,
    ) -> None:
        """Make one backed-up SWA span host-only while retaining Full KV.

        :param cache: Unified radix cache under test.
        :param allocator: Hybrid allocator that owns the SWA slots.
        :param node: Node whose SWA device value is removed.
        """

        component_data = node.component_data[ComponentType.SWA]
        self.assertIsNotNone(component_data.value)
        self.assertIsNotNone(component_data.host_value)
        old_value = component_data.value.clone()
        full_value = node.component_data[ComponentType.FULL].value
        self.assertIsNotNone(full_value)
        swa_available_before = allocator.swa_available_size()
        device_frees: dict[ComponentType, list[torch.Tensor]] = defaultdict(list)
        host_frees: dict[ComponentType, list[torch.Tensor]] = defaultdict(list)
        freed, host_freed = cache.tree_core._evict_component_and_detach_lru(
            node,
            cache.components[ComponentType.SWA],
            device_frees=device_frees,
            host_frees=host_frees,
        )
        cache._free_values(device_frees, host_frees)

        self.assertEqual(freed, old_value.numel())
        self.assertEqual(host_freed, 0)
        self.assertIsNone(component_data.value)
        self.assertEqual(
            allocator.swa_available_size(),
            swa_available_before + old_value.numel(),
        )
        self.assertTrue(
            torch.equal(
                allocator.full_to_swa_index_mapping[full_value],
                torch.zeros_like(full_value),
            )
        )

    def _make_request(
        self,
        cache: UnifiedRadixCache,
        req_to_token_pool: ReqToTokenPool,
        tokens: list[int],
        rid: str,
    ) -> Req:
        """Match a real request against the cache and publish match metadata.

        :param cache: Unified radix cache under test.
        :param req_to_token_pool: Request-slot pool used by the cache.
        :param tokens: Complete prompt, including one uncached tail page.
        :param rid: Request identifier.
        :returns: Matched request ready for scheduler admission.
        """

        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=0),
        )
        req_to_token_pool.alloc([req])
        req.kv = ReqKvInfo(kv_allocated_len=0, swa_evicted_seqlen=0)
        req.init_next_round_input(tree_cache=cache, cow_mamba=False)
        return req

    def _admit(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        req: Req,
    ) -> tuple[PrefillAdder, LoadBackResult]:
        """Admit a request and capture the real facade's load-back result.

        :param cache: Unified radix cache under test.
        :param allocator: Hybrid Full+SWA allocator.
        :param req: Matched request to admit.
        :returns: Scheduler adder and the load-back result it consumed.
        """

        adder = PrefillAdder(
            page_size=self.PAGE_SIZE,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=10_000,
            rem_chunk_tokens=None,
        )
        load_results: list[LoadBackResult] = []
        init_load_back = cache.init_load_back

        def record_load_back(params: Any) -> LoadBackResult:
            """Record the facade result without replacing its implementation.

            :param params: Production load-back parameters.
            :returns: Result returned by the real facade.
            """

            result = init_load_back(params)
            load_results.append(result)
            return result

        with mock.patch.object(cache, "init_load_back", side_effect=record_load_back):
            result = adder.add_one_req(
                req,
                has_chunked_req=False,
                truncation_align_size=None,
            )

        self.assertIs(result, AddReqResult.CONTINUE)
        self.assertEqual(len(load_results), 1)
        return adder, load_results[0]

    def _finish_load_and_release_request(
        self,
        cache: UnifiedRadixCache,
        req: Req,
    ) -> None:
        """Complete queued copies and release the scheduler's request lock.

        :param cache: Unified radix cache under test.
        :param req: Admitted request that owns the restored-node lock.
        """

        producer_index = cache.ready_to_load_host_cache()
        self.assertNotEqual(producer_index, -1)
        for ack in list(cache.cache_controller.ack_load_queue):
            ack.finish_event.synchronize()
        cache.loading_check()
        self.assertTrue(self.backup_transfer.called)
        self.assertTrue(self.load_transfer.called)
        cache.dec_lock_ref(
            req.last_node,
            DecLockRefParams(swa_uuid_for_lock=req.swa_uuid_for_lock),
        )
        cache.sanity_check()

    def _uncached_tail(self, cached_tokens: list[int]) -> list[int]:
        """Append one page of tokens absent from the cache.

        :param cached_tokens: Cached prompt prefix.
        :returns: Full prompt with one uncached page.
        """

        tail_start = cached_tokens[-1] + 10_000
        return cached_tokens + list(range(tail_start, tail_start + self.PAGE_SIZE))

    def test_swa_only_restore_extends_scheduler_prefix_at_page_size_64(self) -> None:
        """An SWA-only transfer plan must expose resident Full KV to admission."""

        cache, allocator, req_to_token_pool = self._build_cache()
        chain, cached_tokens = self._build_chain(cache, allocator)
        leaf = chain[-1]
        self._backup_node(cache, leaf)
        leaf_full = leaf.component_data[ComponentType.FULL].value.clone()
        self._evict_swa_only(cache, allocator, leaf)

        req = self._make_request(
            cache,
            req_to_token_pool,
            self._uncached_tail(cached_tokens),
            rid="swa-only-prefix-extension",
        )
        prefix_before = req.prefix_indices.clone()
        self.assertEqual(len(prefix_before), len(cached_tokens) - len(leaf.key))
        self.assertEqual(req.host_hit_length, len(leaf.key))
        self.assertEqual(req.swa_host_hit_length, len(leaf.key))

        adder, load_result = self._admit(cache, allocator, req)
        expected_prefix = torch.cat([prefix_before, leaf_full])

        self.assertTrue(torch.equal(load_result.prefix_extension_indices, leaf_full))
        self.assertEqual(load_result.full_tokens, 0)
        self.assertEqual(load_result.swa_tokens, len(leaf.key))
        self.assertTrue(torch.equal(req.prefix_indices, expected_prefix))
        self.assertEqual(req.cache_protected_len, len(cached_tokens))
        self.assertEqual(
            req.extend_range,
            Range(len(cached_tokens), len(req.full_untruncated_fill_ids)),
        )
        self.assertEqual(adder.log_hit_tokens, len(cached_tokens))
        self.assertEqual(adder.log_input_tokens, self.PAGE_SIZE)
        self._finish_load_and_release_request(cache, req)

    def test_mixed_restore_preserves_order_and_physical_counts_at_page_size_64(
        self,
    ) -> None:
        """Resident middle Full KV must precede the scheduled Full load suffix."""

        cache, allocator, req_to_token_pool = self._build_cache()
        chain, cached_tokens = self._build_chain(cache, allocator)
        middle = chain[-2]
        leaf = chain[-1]
        self._backup_node(cache, leaf)
        middle_full = middle.component_data[ComponentType.FULL].value.clone()
        self._evict_swa_only(cache, allocator, middle)
        eviction = cache.evict(EvictParams(num_tokens=len(leaf.key)))
        self.assertGreaterEqual(eviction.num_tokens_evicted, len(leaf.key))
        self.assertTrue(leaf.evicted)
        self.assertIsNotNone(middle.component_data[ComponentType.FULL].value)

        req = self._make_request(
            cache,
            req_to_token_pool,
            self._uncached_tail(cached_tokens),
            rid="mixed-prefix-extension",
        )
        prefix_before = req.prefix_indices.clone()
        expected_initial_prefix = (
            len(cached_tokens) - len(middle.key) - len(leaf.key)
        )
        self.assertEqual(len(prefix_before), expected_initial_prefix)
        self.assertEqual(
            req.host_hit_length,
            len(middle.key) + len(leaf.key),
        )
        expected_swa_transfer = len(middle.key) + len(leaf.key)
        self.assertEqual(req.swa_host_hit_length, expected_swa_transfer)

        adder, load_result = self._admit(cache, allocator, req)
        loaded_leaf_full = leaf.component_data[ComponentType.FULL].value
        self.assertIsNotNone(loaded_leaf_full)
        expected_extension = torch.cat([middle_full, loaded_leaf_full])
        expected_prefix = torch.cat([prefix_before, expected_extension])

        self.assertTrue(
            torch.equal(load_result.prefix_extension_indices, expected_extension)
        )
        self.assertEqual(load_result.full_tokens, len(leaf.key))
        self.assertEqual(load_result.swa_tokens, expected_swa_transfer)
        self.assertEqual(
            load_result.prefix_extension_indices.numel(),
            load_result.full_tokens + middle_full.numel(),
        )
        self.assertTrue(torch.equal(req.prefix_indices, expected_prefix))
        self.assertEqual(req.cache_protected_len, len(cached_tokens))
        self.assertEqual(
            req.extend_range,
            Range(len(cached_tokens), len(req.full_untruncated_fill_ids)),
        )
        self.assertEqual(adder.log_hit_tokens, len(cached_tokens))
        self.assertEqual(adder.log_input_tokens, self.PAGE_SIZE)
        self._finish_load_and_release_request(cache, req)


if __name__ == "__main__":
    unittest.main()
