"""Regression tests for ordering HiCache loads behind in-flight forwards."""

import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import ClassVar
from unittest import mock

import torch

from sglang.srt.managers import cache_controller as manager_cache_controller
from sglang.srt.managers.cache_controller import CacheOperation as ManagerCacheOperation
from sglang.srt.managers.cache_controller import HiCacheController, LayerDoneCounter
from sglang.srt.mem_cache.hybrid_cache import hybrid_cache_controller
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    CacheOperation as HybridCacheOperation,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LAYER_NUM = 3
POOL_SIZE = 8
RESTORED_VALUE = 7.0
STALE_VALUE = -1.0

CONTROLLER_CASES: tuple[
    tuple[type[HiCacheController], type[ManagerCacheOperation]], ...
] = (
    (HiCacheController, ManagerCacheOperation),
    (HybridCacheController, HybridCacheOperation),
)


class _FakeStream:
    """Device stream stand-in that holds its work until drained.

    Work runs in the order it was queued. ``wait_stream`` places everything the
    other stream holds at that moment ahead of whatever this stream is given
    next, which is the ordering a device stream provides.
    """

    _work: list[Callable[[], None]]
    _done: int

    def __init__(self) -> None:
        self._work = []
        self._done = 0

    def queued(self) -> int:
        """Count the work queued on this stream so far.

        :returns: Number of queued items, drained ones included.
        """
        return len(self._work)

    def enqueue(self, work: Callable[[], None]) -> None:
        """Queue work behind everything this stream already holds.

        :param work: Callable to run when the stream reaches it.
        """
        self._work.append(work)

    def wait_stream(self, stream: "_FakeStream") -> None:
        """Order this stream's later work behind the other stream's queued work.

        :param stream: Stream whose queued work must run first.
        """
        barrier: int = stream.queued()
        self.enqueue(lambda: stream.drain(barrier))

    def drain(self, end: int | None = None) -> None:
        """Run queued work in order.

        :param end: Queue position to stop before, or everything queued when
            omitted.
        """
        stop: int = self.queued() if end is None else end
        while self._done < stop:
            work: Callable[[], None] = self._work[self._done]
            self._done += 1
            work()


class _FakeEvent:
    """Inert device event.

    The scheduler-stream ordering that events carry is outside what this file
    exercises, so every event counts as already reached.
    """

    def __init__(self, enable_timing: bool = False) -> None:
        """Accept the device event's constructor arguments.

        :param enable_timing: Ignored.
        """

    def record(self) -> None:
        """Accept a record request."""

    def wait(self, stream: _FakeStream) -> None:
        """Accept a wait request.

        :param stream: Ignored.
        """

    def query(self) -> bool:
        """Report the event as reached.

        :returns: Always true.
        """
        return True


class _FakeDeviceModule:
    """Device module stand-in that tracks the stream new work is queued on."""

    Event: ClassVar[type[_FakeEvent]] = _FakeEvent

    current: _FakeStream | None

    def __init__(self) -> None:
        self.current = None

    @contextmanager
    def stream(self, stream: _FakeStream) -> Iterator[None]:
        """Make a stream current for the duration of the block.

        :param stream: Stream that work issued inside the block is queued on.
        :yields: Nothing.
        """
        previous: _FakeStream | None = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous


class _FakeHostPool:
    """Host tier whose per-layer loads are queued on the current stream."""

    _device_module: _FakeDeviceModule
    _kv: torch.Tensor

    def __init__(self, device_module: _FakeDeviceModule) -> None:
        """
        :param device_module: Module that tracks the current stream.
        """
        self._device_module = device_module
        self._kv = torch.full((LAYER_NUM, POOL_SIZE), RESTORED_VALUE)

    def load_to_device_per_layer(
        self,
        device_pool: torch.Tensor,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        layer_id: int,
        io_backend: str,
        pool_transfers: list[object] | None = None,
    ) -> None:
        """Queue one layer's copy from the host tier on the current stream.

        :param device_pool: Device pool to copy into.
        :param host_indices: Host slots to copy from.
        :param device_indices: Device slots to copy into.
        :param layer_id: Layer to copy.
        :param io_backend: Ignored.
        :param pool_transfers: Ignored.
        """
        stream: _FakeStream | None = self._device_module.current
        assert stream is not None

        def copy() -> None:
            device_pool[layer_id, device_indices] = self._kv[layer_id, host_indices]

        stream.enqueue(copy)


class TestHiCacheLoadForwardOrdering(CustomTestCase):
    """Loads from the host tier against a forward that is still running."""

    def setUp(self) -> None:
        self.device_module = _FakeDeviceModule()
        manager_cache_controller._timing_events_supported.cache_clear()
        self.addCleanup(manager_cache_controller._timing_events_supported.cache_clear)
        for module in (manager_cache_controller, hybrid_cache_controller):
            patcher = mock.patch.object(module, "device_module", self.device_module)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _controller_with_queued_load(
        self,
        controller_cls: type[HiCacheController],
        operation_cls: type[ManagerCacheOperation],
        device_pool: torch.Tensor,
        device_indices: torch.Tensor,
    ) -> HiCacheController:
        """Build a controller holding one queued load and no forward stream.

        :param controller_cls: Controller class to build.
        :param operation_cls: Cache operation class that controller queues.
        :param device_pool: Device pool the load copies into.
        :param device_indices: Device slots the load was given.
        :returns: The controller, with fake streams and a fake host tier.
        """
        controller = controller_cls.__new__(controller_cls)
        controller.device = "cpu"
        controller.io_backend = "kernel"
        controller.layer_num = LAYER_NUM
        controller.layer_done_counter = LayerDoneCounter(LAYER_NUM)
        controller.mem_pool_host = _FakeHostPool(self.device_module)
        controller.mem_pool_device = device_pool
        controller.has_draft = False
        controller.load_stream = _FakeStream()
        controller.forward_stream = None
        controller.ack_load_queue = []
        controller.load_queue = [
            operation_cls(
                host_indices=torch.arange(len(device_indices)),
                device_indices=device_indices,
                node_id=1,
            )
        ]
        return controller

    def test_load_survives_stale_write_from_in_flight_forward(self) -> None:
        """A load keeps slots that an in-flight forward still writes.

        A request that finishes while a forward containing it is in flight has
        its over-allocated slots released at once, and that forward still
        writes them. A load from the host tier can be handed those slots right
        away. If its copy lands before the forward's write, the restored page
        keeps the forward's stale data and every request that reuses the page
        generates from it.
        """
        for controller_cls, operation_cls in CONTROLLER_CASES:
            with self.subTest(controller=controller_cls.__name__):
                device_pool = torch.zeros((LAYER_NUM, POOL_SIZE))
                released_slots = torch.tensor([4, 5])
                controller = self._controller_with_queued_load(
                    controller_cls, operation_cls, device_pool, released_slots
                )
                forward_stream = _FakeStream()
                controller.register_forward_stream(forward_stream)

                def write_stale_block() -> None:
                    device_pool[:, released_slots] = STALE_VALUE

                forward_stream.enqueue(write_stale_block)
                controller.start_loading()

                # The load stream runs as early as its ordering allows, which is
                # the interleaving that loses the restored data when the load
                # is not ordered behind the forward.
                controller.load_stream.drain()
                forward_stream.drain()

                self.assertEqual(
                    device_pool[:, released_slots].tolist(),
                    [[RESTORED_VALUE] * len(released_slots)] * LAYER_NUM,
                )

    def test_load_without_registered_forward_stream_is_refused(self) -> None:
        """A controller that was never given a forward stream copies nothing.

        Loading without the ordering would bring the lost restore back with no
        visible error, so the load is refused instead.
        """
        for controller_cls, operation_cls in CONTROLLER_CASES:
            with self.subTest(controller=controller_cls.__name__):
                device_pool = torch.zeros((LAYER_NUM, POOL_SIZE))
                controller = self._controller_with_queued_load(
                    controller_cls, operation_cls, device_pool, torch.tensor([4, 5])
                )

                with self.assertRaises(RuntimeError):
                    controller.start_loading()

                self.assertEqual(controller.load_stream.queued(), 0)


if __name__ == "__main__":
    unittest.main()
