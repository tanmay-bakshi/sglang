"""Unit tests for generic runtime-attached idle GPU lease coordination."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.managers.idle_gpu_lease import (
    IdleGpuLeaseController,
    validate_socket_path,
)
from sglang.srt.managers.io_struct import (
    AttachIdleLeaseReqInput,
    AttachIdleLeaseReqOutput,
    DetachIdleLeaseReqInput,
    DetachIdleLeaseReqOutput,
    GenerateReqInput,
    GetIdleLeaseStatusReqInput,
    GetIdleLeaseStatusReqOutput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler_components.idle_sleeper import IdleSleeper
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _MockLeasePeer:
    """In-process AF_UNIX JSON-line peer for deterministic unit testing."""

    def __init__(self, socket_path: str, handler=None) -> None:
        self.socket_path = socket_path
        self.handler = handler
        self.commands: list[dict] = []
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(socket_path)
        self._srv.listen(4)
        self._srv.settimeout(0.1)
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._conns.append(conn)
            threading.Thread(
                target=self._handle_conn, args=(conn,), daemon=True
            ).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        permitted = False
        active = 0
        try:
            rfile = conn.makefile("rb")
            for raw in rfile:
                if self._stop.is_set():
                    break
                req = json.loads(raw.decode("utf-8"))
                self.commands.append(req)
                if self.handler is not None:
                    action = self.handler(req, permitted, active)
                    if action == "CLOSE":
                        conn.close()
                        return
                    if action == "RAW_GARBAGE":
                        conn.sendall(b"{not-json\n")
                        continue
                    if isinstance(action, dict):
                        conn.sendall((json.dumps(action) + "\n").encode("utf-8"))
                        continue

                cmd = req.get("cmd")
                if cmd == "register":
                    permitted = False
                    active = 0
                elif cmd == "idle":
                    permitted = True
                    active = 1
                elif cmd == "busy":
                    permitted = False
                    active = 0
                reply = {
                    "ok": True,
                    "state": {"permitted": permitted, "active": active},
                }
                conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        for c in self._conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


class _RecordingDevice:
    def __init__(self, events: list[tuple[str, int]]) -> None:
        self.events = events

    def synchronize(self, gpu_id: int) -> None:
        self.events.append(("sync", gpu_id))


class TestIdleGpuLeaseController(CustomTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.allowed_dir = os.path.join(self.tmp_dir.name, "allowed")
        self.outside_dir = os.path.join(self.tmp_dir.name, "outside")
        os.makedirs(self.allowed_dir)
        os.makedirs(self.outside_dir)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_attach_idle_busy_detach_reattach_lifecycle(self):
        sock_path = os.path.join(self.allowed_dir, "peer.sock")
        events: list[tuple[str, int]] = []
        device = _RecordingDevice(events)

        def _handler(req, permitted, active):
            events.append((f"cmd:{req['cmd']}", 0))
            return None

        peer = _MockLeasePeer(sock_path, handler=_handler)
        try:
            ctrl = IdleGpuLeaseController(
                rank=1,
                gpu_id=3,
                allowed_socket_dir=self.allowed_dir,
                default_busy_timeout_ms=500,
            )
            ok, _ = ctrl.attach(socket_path=sock_path, device_module=device)
            self.assertTrue(ok)
            self.assertTrue(ctrl.is_attached)
            self.assertFalse(ctrl.is_yielded)
            self.assertFalse(ctrl.is_faulted)

            # Release on idle must synchronize device BEFORE sending 'idle'.
            self.assertTrue(ctrl.release_on_idle(device_module=device))
            self.assertTrue(ctrl.is_yielded)
            self.assertEqual(
                events,
                [("cmd:register", 0), ("sync", 3), ("cmd:idle", 0)],
            )

            # Re-releasing while already yielded is a no-op.
            self.assertTrue(ctrl.release_on_idle(device_module=device))
            self.assertEqual(len(events), 3)

            # Acquire before inference work drains peer and records latency.
            self.assertTrue(ctrl.acquire_before_work(device_module=device))
            self.assertFalse(ctrl.is_yielded)
            st = ctrl.status()
            self.assertEqual(st.drain_count, 1)
            self.assertGreaterEqual(st.last_drain_ms, 0.0)
            self.assertEqual(st.fault_count, 0)
            self.assertEqual(st.peer_pid, os.getpid())

            # Detach drains cleanly if yielded and is idempotent.
            self.assertTrue(ctrl.release_on_idle(device_module=device))
            ok, _ = ctrl.detach(device_module=device)
            self.assertTrue(ok)
            self.assertFalse(ctrl.is_attached)
            self.assertFalse(ctrl.is_yielded)
            self.assertEqual(ctrl.status().drain_count, 2)

            ok2, _ = ctrl.detach(device_module=device)
            self.assertTrue(ok2)

            # Re-attach succeeds without restarting scheduler.
            ok3, _ = ctrl.attach(socket_path=sock_path, device_module=device)
            self.assertTrue(ok3)
            self.assertTrue(ctrl.is_attached)
            ctrl.close()
        finally:
            peer.close()

    def test_socket_path_security_rejects_outside_and_symlink_escape(self):
        outside_sock = os.path.join(self.outside_dir, "escape.sock")
        peer = _MockLeasePeer(outside_sock)
        try:
            symlink_path = os.path.join(self.allowed_dir, "link.sock")
            os.symlink(outside_sock, symlink_path)
            regular_file = os.path.join(self.allowed_dir, "not_a_socket")
            with open(regular_file, "w", encoding="utf-8") as f:
                f.write("plain")

            with self.assertRaises(ValueError):
                validate_socket_path(
                    socket_path=outside_sock, allowed_dir=self.allowed_dir
                )
            with self.assertRaises(ValueError):
                validate_socket_path(
                    socket_path=symlink_path, allowed_dir=self.allowed_dir
                )
            with self.assertRaises(ValueError):
                validate_socket_path(
                    socket_path=regular_file, allowed_dir=self.allowed_dir
                )

            ctrl = IdleGpuLeaseController(
                rank=0, gpu_id=0, allowed_socket_dir=self.allowed_dir
            )
            ok, msg = ctrl.attach(socket_path=symlink_path)
            self.assertFalse(ok)
            self.assertIn("outside allowed directory", msg)
            self.assertFalse(ctrl.is_attached)
        finally:
            peer.close()

    def test_rejects_peer_registering_in_active_or_permitted_state(self):
        sock_path = os.path.join(self.allowed_dir, "bad_reg.sock")
        peer = _MockLeasePeer(
            sock_path,
            handler=lambda req, p, a: {
                "ok": True,
                "state": {"permitted": True, "active": 1},
            },
        )
        try:
            ctrl = IdleGpuLeaseController(
                rank=0, gpu_id=0, allowed_socket_dir=self.allowed_dir
            )
            ok, msg = ctrl.attach(socket_path=sock_path)
            self.assertFalse(ok)
            self.assertIn("busy state", msg)
            self.assertFalse(ctrl.is_attached)
        finally:
            peer.close()

    def test_peer_eof_on_busy_self_disables_gracefully(self):
        sock_path = os.path.join(self.allowed_dir, "eof.sock")
        events: list[tuple[str, int]] = []
        device = _RecordingDevice(events)

        def _handler(req, p, a):
            if req["cmd"] == "busy":
                return "CLOSE"
            return None

        peer = _MockLeasePeer(sock_path, handler=_handler)
        try:
            ctrl = IdleGpuLeaseController(
                rank=0, gpu_id=2, allowed_socket_dir=self.allowed_dir
            )
            ok, _ = ctrl.attach(socket_path=sock_path, device_module=device)
            self.assertTrue(ok)
            self.assertTrue(ctrl.release_on_idle(device_module=device))

            # Must not raise on EOF; must self-disable and synchronize device.
            self.assertFalse(ctrl.acquire_before_work(device_module=device))
            self.assertFalse(ctrl.is_attached)
            self.assertFalse(ctrl.is_yielded)
            self.assertTrue(ctrl.is_faulted)
            self.assertEqual(ctrl.status().fault_count, 1)
            self.assertEqual(events.count(("sync", 2)), 2)

            # Subsequent inference acquisition is a clean no-op.
            self.assertTrue(ctrl.acquire_before_work(device_module=device))
        finally:
            peer.close()

    def test_peer_error_or_nonzero_active_self_disables_gracefully(self):
        for name, bad_reply in [
            ("err", {"ok": False, "error": "backend OOM"}),
            ("active", {"ok": True, "state": {"permitted": False, "active": 2}}),
            ("garbage", "RAW_GARBAGE"),
        ]:
            sock_path = os.path.join(self.allowed_dir, f"{name}.sock")
            events: list[tuple[str, int]] = []
            device = _RecordingDevice(events)

            def _make_handler(reply):
                return lambda req, p, a: reply if req["cmd"] == "busy" else None

            peer = _MockLeasePeer(sock_path, handler=_make_handler(bad_reply))
            try:
                ctrl = IdleGpuLeaseController(
                    rank=0, gpu_id=1, allowed_socket_dir=self.allowed_dir
                )
                ok, _ = ctrl.attach(socket_path=sock_path, device_module=device)
                self.assertTrue(ok)
                self.assertTrue(ctrl.release_on_idle(device_module=device))
                self.assertFalse(ctrl.acquire_before_work(device_module=device))
                self.assertFalse(ctrl.is_attached)
                self.assertTrue(ctrl.is_faulted)
                self.assertEqual(ctrl.status().fault_count, 1)
                self.assertEqual(events.count(("sync", 1)), 2)
            finally:
                peer.close()

    def test_hung_peer_times_out_gets_sigkilled_and_inference_continues(self):
        sock_path = os.path.join(self.allowed_dir, "hung.sock")
        child_script = (
            "import json, socket, sys, time\n"
            "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "srv.bind(sys.argv[1])\n"
            "srv.listen(1)\n"
            "print('READY', flush=True)\n"
            "conn, _ = srv.accept()\n"
            "rfile = conn.makefile('rb')\n"
            "for raw in rfile:\n"
            "    req = json.loads(raw.decode('utf-8'))\n"
            "    cmd = req.get('cmd')\n"
            "    if cmd == 'register':\n"
            "        conn.sendall(b'{\"ok\":true,\"state\":{\"permitted\":false,\"active\":0}}\\n')\n"
            "    elif cmd == 'idle':\n"
            "        conn.sendall(b'{\"ok\":true,\"state\":{\"permitted\":true,\"active\":1}}\\n')\n"
            "    elif cmd == 'busy':\n"
            "        time.sleep(30)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child_script, sock_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready = proc.stdout.readline().strip()
            self.assertEqual(ready, "READY")

            events: list[tuple[str, int]] = []
            device = _RecordingDevice(events)
            ctrl = IdleGpuLeaseController(
                rank=0, gpu_id=0, allowed_socket_dir=self.allowed_dir
            )
            ok, msg = ctrl.attach(
                socket_path=sock_path,
                busy_timeout_ms=100,
                kill_on_timeout=True,
                peer_exit_wait_ms=500,
                device_module=device,
            )
            self.assertTrue(ok, msg)
            self.assertEqual(ctrl.status().peer_pid, proc.pid)
            self.assertTrue(ctrl.release_on_idle(device_module=device))

            t0 = time.monotonic()
            acquired = ctrl.acquire_before_work(device_module=device)
            elapsed_s = time.monotonic() - t0

            self.assertFalse(acquired)
            self.assertLess(elapsed_s, 2.0)
            self.assertFalse(ctrl.is_attached)
            self.assertTrue(ctrl.is_faulted)
            self.assertEqual(ctrl.status().fault_count, 1)
            self.assertEqual(events.count(("sync", 0)), 2)

            rc = proc.wait(timeout=2.0)
            self.assertEqual(rc, -signal.SIGKILL)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)


class TestIdleLeaseSchedulerAndTokenizerHooks(CustomTestCase):
    def test_idle_sleeper_skips_empty_cache_while_yielded(self):
        yielded = [True]
        sleeper = IdleSleeper(sockets=[], skip_empty_cache=lambda: yielded[0])
        sleeper.poller = Mock()
        sleeper.empty_cache_interval = 1.0
        sleeper.last_empty_time = 0.0

        with (
            patch(
                "sglang.srt.managers.scheduler_components.idle_sleeper.real_time",
                return_value=10.0,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.idle_sleeper.current_platform"
            ) as mock_platform,
        ):
            sleeper.maybe_sleep()
            mock_platform.empty_cache.assert_not_called()

            yielded[0] = False
            sleeper.maybe_sleep()
            mock_platform.empty_cache.assert_called_once()

    def test_request_receiver_invokes_hook_only_for_nonempty_reqs(self):
        hook = Mock()
        ps = SimpleNamespace(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0, tp_size=1)
        receiver = SchedulerRequestReceiver(
            recv_from_tokenizer=Mock(),
            recv_from_rpc=Mock(),
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            ps=ps,
            tp_group=None,
            tp_cpu_group=None,
            attn_tp_group=None,
            attn_tp_cpu_group=None,
            attn_cp_group=None,
            attn_cp_cpu_group=None,
            world_group=None,
            server_args=SimpleNamespace(enable_dp_attention=False, language_only=False),
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=-1,
            stream_output=Mock(),
            get_last_batch=lambda: None,
            on_reqs_received=hook,
        )

        with patch.object(SchedulerRequestReceiver, "_pull_raw_reqs", return_value=[]):
            self.assertEqual(receiver.recv_requests(), [])
            hook.assert_not_called()

        sentinel = object()
        with (
            patch.object(
                SchedulerRequestReceiver, "_pull_raw_reqs", return_value=[sentinel]
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.unwrap_shm_features"
            ),
        ):
            self.assertEqual(receiver.recv_requests(), [sentinel])
            hook.assert_called_once_with([sentinel])

    def test_scheduler_handlers_rollback_and_fault_propagation(self):
        from sglang.srt.managers.scheduler import Scheduler

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        sock_path = os.path.join(tmp_dir.name, "sched.sock")
        peer = _MockLeasePeer(sock_path)
        self.addCleanup(peer.close)

        sched = object.__new__(Scheduler)
        sched.server_args = SimpleNamespace(
            enable_idle_gpu_lease=True,
            idle_lease_socket_dir=tmp_dir.name,
            idle_lease_busy_timeout_ms=500,
            enable_dp_attention=False,
            enable_dp_attention_local_control_broadcast=False,
            is_ep_scale_joiner=False,
        )
        sched.ps = SimpleNamespace(tp_rank=0, gpu_id=0, tp_size=1, attn_tp_size=1)
        sched.tp_cpu_group = None
        sched.attn_tp_cpu_group = None
        sched.device_module = _RecordingDevice([])
        sched.init_idle_gpu_lease()

        # Simulate TP=2 partial attach failure (rank 0 ok, rank 1 failed) -> rolls back rank 0!
        with patch.object(
            sched,
            "_gather_idle_lease_control_objects",
            side_effect=[
                [
                    (True, "ok", {"rank": 0, "attached": True}),
                    (False, "rank 1 connect refused", {"rank": 1, "attached": False}),
                ],
                [
                    {"rank": 0, "attached": False},
                    {"rank": 1, "attached": False},
                ],
            ],
        ):
            out = sched.attach_idle_lease(AttachIdleLeaseReqInput(socket_path=sock_path))
            self.assertFalse(out.success)
            self.assertIn("rank 1 connect refused", out.message)
            self.assertFalse(sched._idle_lease_cluster_attached)
            self.assertFalse(sched.idle_gpu_lease.is_attached)

        # Clean single-rank attach -> idle -> status (does NOT acquire) -> work req (acquires) -> detach.
        out_ok = sched.attach_idle_lease(AttachIdleLeaseReqInput(socket_path=sock_path))
        self.assertTrue(out_ok.success)
        self.assertTrue(sched._idle_lease_cluster_attached)

        self.assertTrue(sched.idle_gpu_lease.release_on_idle(device_module=sched.device_module))
        self.assertTrue(sched._is_idle_lease_yielded())

        # Read-only status request leaves yielded lease undisturbed.
        sched._on_reqs_received_idle_lease([GetIdleLeaseStatusReqInput()])
        self.assertTrue(sched._is_idle_lease_yielded())

        # Inference request reclaims the GPU immediately.
        sched._on_reqs_received_idle_lease([object()])
        self.assertFalse(sched._is_idle_lease_yielded())

        # Cross-rank fault propagation detaches rank 0 when sibling rank faults.
        with patch.object(
            sched, "_gather_idle_lease_control_objects", return_value=[False, True]
        ):
            sched._on_reqs_received_idle_lease([object()])
            self.assertFalse(sched._idle_lease_cluster_attached)
            self.assertFalse(sched.idle_gpu_lease.is_attached)
            self.assertTrue(sched.idle_gpu_lease.is_faulted)

        det = sched.detach_idle_lease(DetachIdleLeaseReqInput())
        self.assertTrue(det.success)

    def test_tokenizer_manager_aborts_before_popping_rid_on_cancel(self):
        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {}
        tm.server_args = SimpleNamespace(tokenizer_worker_num=1, language_only=False)
        tm.enable_metrics = False
        dispatched_reqs = []
        tm._dispatch_to_scheduler = dispatched_reqs.append
        tm.auto_create_handle_loop = Mock()
        tm._set_default_priority = Mock()
        tm._validate_routed_dp_rank = Mock()
        tm.request_logger = SimpleNamespace(log_received_request=Mock())
        tm.tokenizer = None
        tm.is_pause = False
        tm.is_pause_cond = asyncio.Condition()
        tm.enable_trace = False
        tm.disaggregation_mode = SimpleNamespace(value="null")

        class _NullReaderLock:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        tm.model_update_lock = SimpleNamespace(reader_lock=_NullReaderLock())
        tm._validate_and_resolve_lora = AsyncMock()
        tm._tokenize_one_request = AsyncMock(
            return_value=SimpleNamespace(input_ids=[1, 2, 3])
        )
        tm._send_one_request = Mock()

        async def _cancelled_wait(obj, request):
            raise asyncio.CancelledError()
            yield  # pragma: no cover

        tm._wait_one_response = _cancelled_wait

        obj = GenerateReqInput(text="hello", rid="rid_cancel_1")

        async def _drive():
            async for _ in tm.generate_request(obj):
                pass

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(_drive())

        # AbortReq must have been sent BEFORE rid_to_state popped the rid.
        self.assertEqual(len(dispatched_reqs), 1)
        self.assertEqual(dispatched_reqs[0].rid, "rid_cancel_1")
        self.assertNotIn("rid_cancel_1", tm.rid_to_state)

    def test_io_structs_roundtrip_over_msgpack(self):
        structs = [
            AttachIdleLeaseReqInput(
                socket_path="/run/sglang-idle-lease/peer.sock",
                busy_timeout_ms=250,
                kill_on_timeout=True,
                peer_exit_wait_ms=150,
            ),
            AttachIdleLeaseReqOutput(
                success=True,
                message="ok",
                ranks=[{"rank": 0, "attached": True}],
            ),
            DetachIdleLeaseReqInput(),
            DetachIdleLeaseReqOutput(success=True, message="detached", ranks=[]),
            GetIdleLeaseStatusReqInput(),
            GetIdleLeaseStatusReqOutput(
                enabled=True,
                attached=False,
                ranks=[{"rank": 0, "attached": False}],
            ),
        ]
        for obj in structs:
            decoded = msgpack_decode(msgpack_encode(obj))
            self.assertEqual(decoded, obj)

    def test_server_args_cli_and_validation(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        ns = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--enable-idle-gpu-lease",
                "--idle-lease-socket-dir",
                "/tmp/leases",
                "--idle-lease-busy-timeout-ms",
                "300",
            ]
        )
        args = ServerArgs.from_cli_args(ns)
        self.assertTrue(args.enable_idle_gpu_lease)
        self.assertEqual(args.idle_lease_socket_dir, "/tmp/leases")
        self.assertEqual(args.idle_lease_busy_timeout_ms, 300)

        with self.assertRaises(ValueError):
            ServerArgs(model_path="dummy", idle_lease_busy_timeout_ms=0)

    def test_scheduler_init_idle_gpu_lease_uses_parallel_state_gpu_id(self):
        from sglang.srt.managers.scheduler import Scheduler

        dummy = SimpleNamespace(
            ps=SimpleNamespace(tp_rank=1, gpu_id=3),
            server_args=SimpleNamespace(
                enable_idle_gpu_lease=True,
                idle_lease_socket_dir="/tmp/leases",
                idle_lease_busy_timeout_ms=250,
            ),
        )
        # Ensure Scheduler.init_idle_gpu_lease reads self.ps.gpu_id (not self.gpu_id).
        Scheduler.init_idle_gpu_lease(dummy)
        self.assertIsNotNone(dummy.idle_gpu_lease)
        self.assertEqual(dummy.idle_gpu_lease.rank, 1)
        self.assertEqual(dummy.idle_gpu_lease.gpu_id, 3)
        self.assertEqual(dummy.idle_gpu_lease.allowed_socket_dir, "/tmp/leases")
        self.assertEqual(dummy.idle_gpu_lease.default_busy_timeout_ms, 250)


if __name__ == "__main__":
    unittest.main()
