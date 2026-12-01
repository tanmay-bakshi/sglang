# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
"""
/v1/loads API endpoint for comprehensive load metrics.

This module provides the /v1/loads endpoint which returns detailed scheduler
metrics for load balancing, monitoring, and capacity planning.
"""

import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from sglang.srt.observability.metrics_collector import (
    ITL_HIST_BOUNDS,
    QUEUE_HIST_BOUNDS,
)
from sglang.srt.utils import get_device_name
from sglang.version import __version__

router = APIRouter()


@lru_cache(maxsize=1)
def _accelerator_name() -> Optional[str]:
    """Accelerator marketing name (e.g. "NVIDIA GB300"), None if unavailable."""
    return get_device_name()


def _get_tokenizer_manager():
    """Dependency to get tokenizer_manager from global state."""
    from sglang.srt.entrypoints.http_server import get_global_state

    return get_global_state().tokenizer_manager


def _format_loads_prometheus(load_results, include=None) -> Response:
    """Format load metrics in Prometheus text exposition format."""
    section_prefixes = {"speculative": "spec", "disaggregation": "disagg"}
    metric_samples = {}

    for load in load_results:
        load_dict = load.to_dict(include)
        dp_rank = load_dict.pop("dp_rank")

        for key, value in load_dict.items():
            if isinstance(value, dict):
                prefix = section_prefixes.get(key, key)
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, (int, float)):
                        metric_samples.setdefault(
                            f"sglang_{prefix}_{sub_key}", []
                        ).append((dp_rank, sub_value))
            elif isinstance(value, (int, float)):
                metric_samples.setdefault(f"sglang_{key}", []).append((dp_rank, value))

    lines = []
    for metric_name, samples in metric_samples.items():
        lines.append(f"# TYPE {metric_name} gauge")
        for dp_rank, value in samples:
            lines.append(f'{metric_name}{{dp_rank="{dp_rank}"}} {value}')

    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/v1/loads")
async def get_loads(
    dp_rank: Optional[int] = None,
    include: Optional[str] = None,
    format: Optional[str] = None,
    tokenizer_manager=Depends(_get_tokenizer_manager),
):
    """
    Get comprehensive load metrics for all DP ranks.

    Query Parameters:
        dp_rank: Filter to specific DP rank (optional)
        include: Comma-separated sections to include (optional)
                 Options: core, memory, spec, lora, disagg, queues, all
                 Default: all
        format: Response format - 'json' (default) or 'prometheus'

    Returns:
        JSON response with timestamp, version, accelerator, and per-DP-rank loads
    """
    include_list = [s.strip() for s in include.split(",")] if include else None

    start = time.perf_counter()
    try:
        load_results = await tokenizer_manager.get_loads(
            include=include_list,
            dp_rank=dp_rank,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        mc = getattr(tokenizer_manager, "metrics_collector", None)
        if mc is not None:
            mc.get_loads_duration_seconds.labels(**mc.labels).observe(
                time.perf_counter() - start
            )

    include_set = set(include_list) if include_list else None

    if format == "prometheus":
        return _format_loads_prometheus(load_results, include_set)

    loads = []
    queue_counts = None
    queue_sum_s = 0.0
    queue_count = 0
    sched_itl_counts = None
    sched_itl_sum_s = 0.0
    sched_itl_count = 0
    retracted_total = 0
    for load in load_results:
        d = load.to_dict(include_set)
        loads.append(d)
        if load.queue_time_hist_counts is not None:
            if queue_counts is None:
                queue_counts = list(load.queue_time_hist_counts)
            elif len(queue_counts) == len(load.queue_time_hist_counts):
                for idx, val in enumerate(load.queue_time_hist_counts):
                    queue_counts[idx] += val
            queue_sum_s += float(load.queue_time_sum_s)
            queue_count += int(load.queue_time_count)
        if load.itl_hist_counts is not None:
            if sched_itl_counts is None:
                sched_itl_counts = list(load.itl_hist_counts)
            elif len(sched_itl_counts) == len(load.itl_hist_counts):
                for idx, val in enumerate(load.itl_hist_counts):
                    sched_itl_counts[idx] += val
            sched_itl_sum_s += float(load.itl_sum_s)
            sched_itl_count += int(load.itl_count)
        retracted_total += int(load.total_retracted_reqs)

    latency_histograms = None
    mc = getattr(tokenizer_manager, "metrics_collector", None)
    if mc is not None and hasattr(mc, "export_latency_histograms"):
        latency_histograms = mc.export_latency_histograms()
    if sched_itl_counts is not None and sched_itl_count > 0:
        if latency_histograms is None:
            latency_histograms = {}
        tok_itl_count = int((latency_histograms.get("itl") or {}).get("count", 0))
        if tok_itl_count == 0:
            latency_histograms["itl"] = {
                "bounds": list(ITL_HIST_BOUNDS),
                "counts": sched_itl_counts,
                "sum_s": sched_itl_sum_s,
                "count": sched_itl_count,
            }
    if queue_counts is not None:
        if latency_histograms is None:
            latency_histograms = {}
        latency_histograms["queue"] = {
            "bounds": list(QUEUE_HIST_BOUNDS),
            "counts": queue_counts,
            "sum_s": queue_sum_s,
            "count": queue_count,
        }
    if latency_histograms is not None:
        latency_histograms["retracted_total"] = retracted_total

    resp = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": __version__,
        "accelerator": _accelerator_name(),
        "loads": loads,
    }
    if latency_histograms is not None:
        resp["latency_histograms"] = latency_histograms
    return resp
