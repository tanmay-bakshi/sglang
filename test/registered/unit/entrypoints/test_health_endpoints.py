import asyncio
import time
import types
import unittest
from unittest.mock import patch

from starlette.requests import Request

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.tokenizer_manager import ServerStatus


def _make_request(path: str, query_string: bytes = b"") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "query_string": query_string,
    }
    return Request(scope)


class _FakeReader:
    def __init__(self, loads):
        self._loads = loads

    def read_all(self):
        return list(self._loads)


class _FakeTokenizerManager:
    def __init__(
        self,
        *,
        status=ServerStatus.Up,
        gracefully_exit=False,
        loads=None,
        dp_size=1,
        cuda_graph_bs_prefill=None,
        page_size=64,
        is_generation=True,
        gen_delay=0.01,
        gen_error=None,
    ):
        self.server_status = status
        self.gracefully_exit = gracefully_exit
        self.load_snapshot_reader = _FakeReader(loads) if loads is not None else None
        self.server_args = types.SimpleNamespace(
            dp_size=dp_size,
            cuda_graph_bs_prefill=cuda_graph_bs_prefill,
            page_size=page_size,
            disaggregation_mode="null",
        )
        self.is_generation = is_generation
        self.last_receive_tstamp = 0.0
        self.rid_to_state = {}
        self.seen_inputs = []
        self._gen_delay = gen_delay
        self._gen_error = gen_error

    async def generate_request(self, gri, request):
        self.seen_inputs.append(gri)
        self.rid_to_state[gri.rid] = object()
        await asyncio.sleep(self._gen_delay)
        if self._gen_error is not None:
            raise self._gen_error
        self.last_receive_tstamp = time.time()
        yield {"text": "ok"}


class TestHealthEndpoints(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_lightweight_health_checks_status_and_fresh_snapshot(self):
        snap = types.SimpleNamespace(dp_rank=0, timestamp=time.time())
        tm = _FakeTokenizerManager(status=ServerStatus.Up, loads=[snap])
        with (
            patch.object(
                http_server,
                "_global_state",
                types.SimpleNamespace(tokenizer_manager=tm),
            ),
            patch.object(
                http_server.envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION,
                "get",
                return_value=False,
            ),
            patch.object(
                http_server.envs.SGLANG_HEALTH_SNAPSHOT_MAX_AGE_SECONDS,
                "get",
                return_value=20.0,
            ),
        ):
            resp = self._run(http_server.health_generate(_make_request("/health")))
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(tm.seen_inputs, [])

    def test_lightweight_health_rejects_stale_snapshot_and_unhealthy_status(self):
        stale = types.SimpleNamespace(dp_rank=0, timestamp=time.time() - 30.0)
        tm = _FakeTokenizerManager(status=ServerStatus.Up, loads=[stale])
        with (
            patch.object(
                http_server,
                "_global_state",
                types.SimpleNamespace(tokenizer_manager=tm),
            ),
            patch.object(
                http_server.envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION,
                "get",
                return_value=False,
            ),
            patch.object(
                http_server.envs.SGLANG_HEALTH_SNAPSHOT_MAX_AGE_SECONDS,
                "get",
                return_value=20.0,
            ),
        ):
            resp = self._run(http_server.health_generate(_make_request("/health")))
            self.assertEqual(resp.status_code, 503)

            # Fresh snapshot but UnHealthy status still returns 503
            tm.load_snapshot_reader = _FakeReader(
                [types.SimpleNamespace(dp_rank=0, timestamp=time.time())]
            )
            tm.server_status = ServerStatus.UnHealthy
            resp2 = self._run(http_server.health_generate(_make_request("/health")))
            self.assertEqual(resp2.status_code, 503)

            # Missing DP rank snapshot returns 503
            tm.server_status = ServerStatus.Up
            tm.server_args.dp_size = 2
            resp3 = self._run(http_server.health_generate(_make_request("/health")))
            self.assertEqual(resp3.status_code, 503)

    def test_health_generate_fast_wakeup_and_cuda_graph_input_len(self):
        snap = types.SimpleNamespace(dp_rank=0, timestamp=time.time())
        tm = _FakeTokenizerManager(
            status=ServerStatus.UnHealthy,
            loads=[snap],
            cuda_graph_bs_prefill=[32, 64, 128],
            page_size=64,
            gen_delay=0.01,
        )
        with (
            patch.object(
                http_server,
                "_global_state",
                types.SimpleNamespace(tokenizer_manager=tm),
            ),
            patch.object(
                http_server.envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION,
                "get",
                return_value=False,
            ),
        ):
            t0 = time.monotonic()
            resp = self._run(
                http_server.health_generate(_make_request("/health_generate"))
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(resp.status_code, 200)
            self.assertLess(elapsed, 0.5)
            self.assertEqual(tm.server_status, ServerStatus.Up)
            self.assertEqual(len(tm.seen_inputs), 1)
            self.assertEqual(tm.seen_inputs[0].input_ids, [0] * 16)
            self.assertEqual(tm.rid_to_state, {})

            # /health?generate=1 also triggers the generation canary even when
            # SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
            resp_q = self._run(
                http_server.health_generate(_make_request("/health", b"generate=1"))
            )
            self.assertEqual(resp_q.status_code, 200)
            self.assertEqual(len(tm.seen_inputs), 2)

    def test_health_generate_input_ids_fallback_when_no_prefill_graph_or_small_page(self):
        tm_no_cg = _FakeTokenizerManager(cuda_graph_bs_prefill=None, page_size=64)
        self.assertEqual(http_server._health_generate_input_ids(tm_no_cg), [0])

        tm_small_page = _FakeTokenizerManager(cuda_graph_bs_prefill=[32, 64], page_size=16)
        self.assertEqual(http_server._health_generate_input_ids(tm_small_page), [0])

        tm_embed = _FakeTokenizerManager(
            cuda_graph_bs_prefill=[32, 64], page_size=64, is_generation=False
        )
        self.assertEqual(http_server._health_generate_input_ids(tm_embed), [0])

    def test_health_generate_error_marks_unhealthy(self):
        tm = _FakeTokenizerManager(
            status=ServerStatus.Up,
            loads=[types.SimpleNamespace(dp_rank=0, timestamp=time.time())],
            gen_delay=0.01,
            gen_error=RuntimeError("cuda fault"),
        )
        with patch.object(
            http_server,
            "_global_state",
            types.SimpleNamespace(tokenizer_manager=tm),
        ):
            resp = self._run(
                http_server.health_generate(_make_request("/health_generate"))
            )
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(tm.server_status, ServerStatus.UnHealthy)
            self.assertEqual(tm.rid_to_state, {})


if __name__ == "__main__":
    unittest.main()
