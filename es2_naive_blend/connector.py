"""Adapt scheduler metadata to the pinned LMCache InProcess connector."""

from copy import copy
from dataclasses import replace

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
    LMCacheConnectorV1,
)
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput


class ColocatedBlendConnector(LMCacheConnectorV1):
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        cached = scheduler_output.scheduled_cached_reqs
        if (
            isinstance(cached, CachedRequestData)
            and cached.req_ids
            and not hasattr(cached, "resumed_req_ids")
            and not hasattr(cached, "resumed_from_preemption")
        ):
            # The pinned scheduler puts resumed requests in scheduled_new_reqs.
            # CachedRequestData only contains continuations of running requests.
            cached = copy(cached)
            setattr(cached, "resumed_req_ids", frozenset())
            scheduler_output = replace(scheduler_output, scheduled_cached_reqs=cached)
        return super().build_connector_meta(scheduler_output)
