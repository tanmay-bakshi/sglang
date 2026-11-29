"""Generic runtime-attached idle GPU lease controller for SGLang schedulers.

This module implements an opt-in, process-isolated coordination boundary that
allows an external local peer to borrow an idle GPU between inference bursts
without SGLang holding any compile-time or deploy-time knowledge of that peer.

Wire protocol (v1, newline-delimited JSON over a local AF_UNIX stream socket):

- ``{"cmd": "register", "rank": <int>}``
    Initial handshake on runtime attach. The peer must start the rank in the
    busy state (``permitted: false, active: 0``) so live inference is never
    interrupted while attaching.
- ``{"cmd": "idle"}``
    Sent after the scheduler confirms it is fully idle and has synchronized
    all pending device work on ``gpu_id``. Grants the peer permission to run
    external GPU work until the next ``busy`` command.
- ``{"cmd": "busy"}``
    Sent before resuming inference work. The peer must synchronously drain
    external GPU work on this rank's device and reply with
    ``{"ok": true, "state": {"permitted": false, "active": 0}}`` within
    ``busy_timeout_ms``.
- ``{"cmd": "status"}``
    Read-only query for peer diagnostics.

Fault isolation:
Any peer failure (EOF, malformed reply, non-zero ``active`` after ``busy``,
protocol error, or ``busy`` timeout) never kills SGLang inference. On timeout,
if ``kill_on_timeout`` is enabled and the kernel-verified peer UID matches the
current process UID, the controller terminates the hung peer with ``SIGKILL``
and briefly waits for process exit, then synchronizes ``gpu_id``, detaches the
lease cleanly, records fault counters, and returns control to the scheduler.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import signal
import socket
import stat
import struct
import sys
import time
from typing import Any, Dict, Optional, Tuple

import msgspec

logger = logging.getLogger(__name__)

DEFAULT_IDLE_LEASE_SOCKET_DIR = "/run/sglang-idle-lease"
_MIN_HANDSHAKE_TIMEOUT_MS = 500
_LOCAL_PEERPID_DARWIN = 0x002
_MAX_REPLY_BYTES = 65536


class IdleLeaseAttachment(msgspec.Struct, frozen=True):
    """Validated runtime attachment configuration for an idle GPU lease peer."""

    socket_path: str
    busy_timeout_ms: int = 500
    kill_on_timeout: bool = True
    peer_exit_wait_ms: int = 200


class IdleLeaseRankStatus(msgspec.Struct, frozen=True):
    """Per-rank snapshot returned by /idle_lease/status and attach/detach."""

    rank: int
    gpu_id: int
    enabled: bool
    attached: bool
    yielded: bool
    faulted: bool
    socket_path: Optional[str]
    peer_pid: Optional[int]
    drain_count: int
    last_drain_ms: float
    max_drain_ms: float
    fault_count: int
    last_fault: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "gpu_id": self.gpu_id,
            "enabled": self.enabled,
            "attached": self.attached,
            "yielded": self.yielded,
            "faulted": self.faulted,
            "socket_path": self.socket_path,
            "peer_pid": self.peer_pid,
            "drain_count": self.drain_count,
            "last_drain_ms": round(self.last_drain_ms, 3),
            "max_drain_ms": round(self.max_drain_ms, 3),
            "fault_count": self.fault_count,
            "last_fault": self.last_fault,
        }


def validate_socket_path(*, socket_path: str, allowed_dir: str) -> str:
    """Resolve symlinks and ensure *socket_path* is a Unix socket inside *allowed_dir*."""
    if not socket_path or not socket_path.strip():
        raise ValueError("socket_path must be a non-empty path")
    if not allowed_dir or not allowed_dir.strip():
        raise ValueError("allowed_dir must be a non-empty directory path")

    real_dir = os.path.realpath(allowed_dir)
    if not os.path.isdir(real_dir):
        raise ValueError(
            f"Allowed idle-lease socket directory does not exist: {allowed_dir}"
        )

    real_sock = os.path.realpath(socket_path)
    try:
        common = os.path.commonpath([real_dir, real_sock])
    except ValueError as exc:
        raise ValueError(
            f"socket_path {socket_path!r} is outside allowed directory {allowed_dir!r}"
        ) from exc

    if common != real_dir or real_sock == real_dir:
        raise ValueError(
            f"socket_path {socket_path!r} resolves outside allowed directory {allowed_dir!r}"
        )

    try:
        st = os.stat(real_sock)
    except OSError as exc:
        raise ValueError(
            f"socket_path {socket_path!r} is not accessible: {exc}"
        ) from exc

    if not stat.S_ISSOCK(st.st_mode):
        raise ValueError(f"socket_path {socket_path!r} is not a Unix domain socket")

    return real_sock


def _get_peer_cred(sock: socket.socket) -> Tuple[Optional[int], Optional[int]]:
    """Return kernel-verified (pid, uid) for an AF_UNIX peer when supported."""
    if hasattr(socket, "SO_PEERCRED"):
        try:
            raw = sock.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
            )
            pid, uid, _gid = struct.unpack("3i", raw)
            return (pid if pid > 0 else None, uid)
        except OSError:
            return (None, None)

    if sys.platform == "darwin":
        try:
            raw = sock.getsockopt(0, _LOCAL_PEERPID_DARWIN, struct.calcsize("i"))
            (pid,) = struct.unpack("i", raw)
            return (pid if pid > 0 else None, os.getuid())
        except OSError:
            return (None, None)

    return (None, None)


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno != errno.ESRCH


def _terminate_hung_peer(
    *,
    peer_pid: Optional[int],
    peer_uid: Optional[int],
    wait_ms: int,
) -> bool:
    """Best-effort SIGKILL of a same-UID hung peer, waiting briefly for exit."""
    if peer_pid is None or peer_pid <= 1 or peer_pid == os.getpid():
        return False
    if peer_uid is not None and peer_uid != os.getuid():
        logger.warning(
            "Skipping SIGKILL for idle-lease peer pid=%s with mismatched uid=%s",
            peer_pid,
            peer_uid,
        )
        return False

    try:
        os.kill(peer_pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError as exc:
        logger.error("Failed to SIGKILL hung idle-lease peer pid=%s: %s", peer_pid, exc)
        return False

    deadline = time.monotonic() + max(0, wait_ms) / 1000.0
    while time.monotonic() < deadline:
        if not _pid_is_alive(peer_pid):
            return True
        time.sleep(0.005)
    return not _pid_is_alive(peer_pid)


def _safe_device_synchronize(*, device_module: Any, gpu_id: int) -> None:
    if device_module is None:
        return
    try:
        device_module.synchronize(gpu_id)
    except Exception as exc:
        logger.error(
            "Device synchronize on gpu_id=%s failed during idle-lease transition: %s",
            gpu_id,
            exc,
        )


def _extract_peer_state(reply: Any) -> Dict[str, Any]:
    if not isinstance(reply, dict):
        raise ValueError(f"Peer reply must be a JSON object, got {type(reply).__name__}")
    if reply.get("ok") is not True:
        err = reply.get("error") or "peer returned ok=false"
        raise RuntimeError(f"Peer rejected command: {err}")
    state = reply.get("state")
    if state is None:
        return {}
    if not isinstance(state, dict):
        raise ValueError(f"Peer reply state must be an object, got {type(state).__name__}")
    return state


class IdleGpuLeaseController:
    """Per-rank client for yielding an idle GPU to an external local peer."""

    def __init__(
        self,
        *,
        rank: int,
        gpu_id: int,
        allowed_socket_dir: Optional[str] = None,
        default_busy_timeout_ms: int = 500,
    ) -> None:
        self.rank = rank
        self.gpu_id = gpu_id
        self.allowed_socket_dir = allowed_socket_dir or DEFAULT_IDLE_LEASE_SOCKET_DIR
        self.default_busy_timeout_ms = max(1, int(default_busy_timeout_ms))

        self._sock: Optional[socket.socket] = None
        self._rfile: Optional[Any] = None
        self._attachment: Optional[IdleLeaseAttachment] = None
        self._peer_pid: Optional[int] = None
        self._peer_uid: Optional[int] = None
        self._yielded: bool = False
        self._faulted: bool = False

        self._drain_count: int = 0
        self._last_drain_ms: float = 0.0
        self._max_drain_ms: float = 0.0
        self._fault_count: int = 0
        self._last_fault: Optional[str] = None

    @property
    def is_attached(self) -> bool:
        return self._attachment is not None and self._sock is not None

    @property
    def is_yielded(self) -> bool:
        return self._yielded

    @property
    def is_faulted(self) -> bool:
        return self._faulted

    def attach(
        self,
        *,
        socket_path: str,
        busy_timeout_ms: Optional[int] = None,
        kill_on_timeout: bool = True,
        peer_exit_wait_ms: int = 200,
        device_module: Any = None,
    ) -> Tuple[bool, str]:
        """Connect to a local Unix socket peer and register this rank in busy state."""
        eff_timeout_ms = (
            self.default_busy_timeout_ms
            if busy_timeout_ms is None
            else int(busy_timeout_ms)
        )
        if eff_timeout_ms <= 0:
            return (False, "busy_timeout_ms must be positive")
        if peer_exit_wait_ms < 0:
            return (False, "peer_exit_wait_ms must be non-negative")

        try:
            real_sock = validate_socket_path(
                socket_path=socket_path,
                allowed_dir=self.allowed_socket_dir,
            )
        except ValueError as exc:
            return (False, str(exc))

        if self.is_attached:
            self.detach(device_module=device_module)

        sock: Optional[socket.socket] = None
        rfile: Optional[Any] = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            handshake_s = max(eff_timeout_ms, _MIN_HANDSHAKE_TIMEOUT_MS) / 1000.0
            sock.settimeout(handshake_s)
            sock.connect(real_sock)
            peer_pid, peer_uid = _get_peer_cred(sock)
            rfile = sock.makefile("rb")

            reply = self._rpc_on(
                sock=sock,
                rfile=rfile,
                payload={"cmd": "register", "rank": self.rank},
                timeout_s=handshake_s,
            )
            state = _extract_peer_state(reply)
            if state.get("permitted", False) or state.get("active", 0) != 0:
                raise RuntimeError(
                    f"Peer must register in busy state (active=0, permitted=false), got {state!r}"
                )
        except Exception as exc:
            self._close_handles(sock=sock, rfile=rfile)
            return (False, f"Failed to attach idle GPU lease on rank {self.rank}: {exc}")

        self._sock = sock
        self._rfile = rfile
        self._attachment = IdleLeaseAttachment(
            socket_path=real_sock,
            busy_timeout_ms=eff_timeout_ms,
            kill_on_timeout=bool(kill_on_timeout),
            peer_exit_wait_ms=int(peer_exit_wait_ms),
        )
        self._peer_pid = peer_pid
        self._peer_uid = peer_uid
        self._yielded = False
        self._faulted = False
        logger.info(
            "Attached idle GPU lease on rank=%s gpu_id=%s socket=%s peer_pid=%s busy_timeout_ms=%s",
            self.rank,
            self.gpu_id,
            real_sock,
            peer_pid,
            eff_timeout_ms,
        )
        return (True, f"Attached idle GPU lease on rank {self.rank}.")

    def release_on_idle(self, *, device_module: Any) -> bool:
        """Synchronize GPU work and grant the idle GPU lease to the attached peer."""
        if not self.is_attached:
            return False
        if self._yielded:
            return True
        assert self._attachment is not None

        try:
            if device_module is not None:
                device_module.synchronize(self.gpu_id)
            reply = self._rpc(
                payload={"cmd": "idle"},
                timeout_s=self._attachment.busy_timeout_ms / 1000.0,
            )
            _extract_peer_state(reply)
            self._yielded = True
            return True
        except Exception as exc:
            self._disable_on_fault(
                reason=f"release_on_idle failed: {exc}",
                device_module=None,
                timed_out=isinstance(exc, (TimeoutError, socket.timeout)),
            )
            return False

    def acquire_before_work(self, *, device_module: Any) -> bool:
        """Reclaim the GPU before inference work; never raises into the scheduler."""
        if not self.is_attached or not self._yielded:
            return True
        assert self._attachment is not None

        t0 = time.perf_counter()
        try:
            reply = self._rpc(
                payload={"cmd": "busy"},
                timeout_s=self._attachment.busy_timeout_ms / 1000.0,
            )
            state = _extract_peer_state(reply)
            if state.get("permitted", False) or state.get("active", 0) != 0:
                raise RuntimeError(
                    f"Peer did not fully drain GPU on busy: state={state!r}"
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._yielded = False
            self._drain_count += 1
            self._last_drain_ms = elapsed_ms
            if elapsed_ms > self._max_drain_ms:
                self._max_drain_ms = elapsed_ms
            return True
        except Exception as exc:
            timed_out = isinstance(exc, (TimeoutError, socket.timeout))
            self._disable_on_fault(
                reason=f"acquire_before_work failed: {exc}",
                device_module=device_module,
                timed_out=timed_out,
            )
            return False

    def detach(self, *, device_module: Any) -> Tuple[bool, str]:
        """Drain any yielded lease and cleanly disconnect from the peer."""
        if not self.is_attached:
            self._yielded = False
            self._faulted = False
            return (True, f"Idle GPU lease already detached on rank {self.rank}.")

        if self._yielded:
            self.acquire_before_work(device_module=device_module)

        self._reset_connection(clear_fault=True)
        logger.info("Detached idle GPU lease on rank=%s gpu_id=%s", self.rank, self.gpu_id)
        return (True, f"Detached idle GPU lease on rank {self.rank}.")

    def detach_after_peer_fault(self, *, reason: str, device_module: Any) -> None:
        """Detach this rank after a sibling TP rank reported a lease fault."""
        if self.is_attached:
            if self._yielded:
                self.acquire_before_work(device_module=device_module)
            self._reset_connection(clear_fault=False)
        self._yielded = False
        self._faulted = True
        if self._last_fault is None:
            self._last_fault = reason

    def close(self) -> None:
        """Best-effort teardown during scheduler shutdown; never raises."""
        if self.is_attached and self._yielded and self._attachment is not None:
            try:
                self._rpc(
                    payload={"cmd": "busy"},
                    timeout_s=min(0.25, self._attachment.busy_timeout_ms / 1000.0),
                )
            except Exception:
                pass
        self._reset_connection(clear_fault=False)

    def status(self) -> IdleLeaseRankStatus:
        return IdleLeaseRankStatus(
            rank=self.rank,
            gpu_id=self.gpu_id,
            enabled=True,
            attached=self.is_attached,
            yielded=self._yielded,
            faulted=self._faulted,
            socket_path=(
                self._attachment.socket_path if self._attachment is not None else None
            ),
            peer_pid=self._peer_pid,
            drain_count=self._drain_count,
            last_drain_ms=self._last_drain_ms,
            max_drain_ms=self._max_drain_ms,
            fault_count=self._fault_count,
            last_fault=self._last_fault,
        )

    def _rpc(self, *, payload: Dict[str, Any], timeout_s: float) -> Any:
        assert self._sock is not None and self._rfile is not None
        return self._rpc_on(
            sock=self._sock,
            rfile=self._rfile,
            payload=payload,
            timeout_s=timeout_s,
        )

    @staticmethod
    def _rpc_on(
        *,
        sock: socket.socket,
        rfile: Any,
        payload: Dict[str, Any],
        timeout_s: float,
    ) -> Any:
        sock.settimeout(timeout_s)
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        sock.sendall(encoded)
        line = rfile.readline(_MAX_REPLY_BYTES)
        if not line:
            raise EOFError("Idle GPU lease peer closed the socket unexpectedly")
        if not line.endswith(b"\n"):
            raise ValueError(
                f"Idle GPU lease peer reply exceeded {_MAX_REPLY_BYTES} bytes or was truncated"
            )
        return json.loads(line.decode("utf-8"))

    def _disable_on_fault(
        self,
        *,
        reason: str,
        device_module: Any,
        timed_out: bool,
    ) -> None:
        attachment = self._attachment
        peer_pid = self._peer_pid
        peer_uid = self._peer_uid
        self._fault_count += 1
        self._last_fault = reason
        self._faulted = True
        self._yielded = False

        logger.error(
            "Idle GPU lease fault on rank=%s gpu_id=%s peer_pid=%s (%s); "
            "self-disabling lease so inference continues uninterrupted.",
            self.rank,
            self.gpu_id,
            peer_pid,
            reason,
        )

        self._reset_connection(clear_fault=False)

        if timed_out and attachment is not None and attachment.kill_on_timeout:
            killed = _terminate_hung_peer(
                peer_pid=peer_pid,
                peer_uid=peer_uid,
                wait_ms=attachment.peer_exit_wait_ms,
            )
            logger.warning(
                "Terminated timed-out idle-lease peer on rank=%s pid=%s exited=%s",
                self.rank,
                peer_pid,
                killed,
            )

        _safe_device_synchronize(device_module=device_module, gpu_id=self.gpu_id)

    def _reset_connection(self, *, clear_fault: bool) -> None:
        self._close_handles(sock=self._sock, rfile=self._rfile)
        self._sock = None
        self._rfile = None
        self._attachment = None
        self._peer_pid = None
        self._peer_uid = None
        self._yielded = False
        if clear_fault:
            self._faulted = False

    @staticmethod
    def _close_handles(*, sock: Optional[socket.socket], rfile: Optional[Any]) -> None:
        if rfile is not None:
            try:
                rfile.close()
            except Exception:
                pass
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
