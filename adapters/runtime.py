"""Install verified adapters at the imports actually used by each process."""

import hashlib
import importlib.abc
import importlib.machinery
import os
import sys
import uuid
from functools import wraps
from pathlib import Path

from adapters import gpu_lifecycle, live_samples, patches, records
from adapters.catalog import NIXL_MODULE, role_family


def status(adapter, verdict, **details):
    records.emit("adapter_status", adapter=adapter, verdict=verdict, **details)


@records.best_effort
def observe_local_prefix(scheduler, request, result, hit_cap):
    _, local_tokens, shared_boundary, hit_diverged = result
    block_size = scheduler.block_size
    records.emit(
        "local_prefix", req=request.request_id, local_tokens=local_tokens,
        source="scheduler_native_prefix", unit="tokens", block_size=block_size,
        connector_local_tokens=local_tokens - local_tokens % block_size,
        prompt_tokens=request.num_prompt_tokens, request_computed_tokens=request.num_computed_tokens,
        shared_prefix_boundary=shared_boundary, hit_diverged=hit_diverged,
        max_cache_hit_length=hit_cap, phase="before_connector_lookup",
    )


@records.best_effort
def observe_receive_plan(request, entry, kind, external_tokens):
    params = request.kv_transfer_params
    if not entry or not params:
        return
    _, local_blocks, computed_blocks, awaiting = entry
    records.emit(
        "nixl_receive_plan", req=request.request_id, kind=kind,
        remote=params.get("remote_request_id"), remote_engine_id=params.get("remote_engine_id"),
        remote_registration_generation=params.get("remote_registration_generation"),
        remote_num_tokens=params.get("remote_num_tokens"), remote_tp_size=params.get("tp_size"),
        remote_pp_size=params.get("pp_size"), remote_dcp_size=params.get("dcp_size"),
        external_tokens=external_tokens, awaiting_kvs=awaiting,
        local_blocks=records.normalize(local_blocks),
        block_id_space="scheduler_logical",
        local_computed_block_counts=records.normalize(computed_blocks),
        local_computed_block_unit="logical_blocks_by_cache_group",
    )


@records.best_effort
def pool_created(pool):
    pool._kvtrace_identity = f"pool-{uuid.uuid4().hex}"
    pool._kvtrace_generations = {}
    records.emit("allocator_pool", stream="placements", pool=pool._kvtrace_identity,
                 medium=pool.medium, slot_capacity=pool.num_gpu_blocks,
                 initial_usable_slots=pool.num_gpu_blocks - 1,
                 reserved_null_slot=pool.null_block.block_id,
                 hash_block_size=pool.hash_block_size, scope="scheduler")


def slot_reference(pool, block):
    owner = block.pool() if block.pool is not None else pool
    if owner is None or not hasattr(owner, "_kvtrace_generations"):
        return None
    generation = owner._kvtrace_generations.get(block.block_id)
    return None if generation is None else [owner._kvtrace_identity, block.block_id, generation]


@records.best_effort
def pool_assigned(pool, blocks):
    if not hasattr(pool, "_kvtrace_generations"):
        return
    for block in blocks:
        previous = slot_reference(pool, block)
        generations = pool._kvtrace_generations
        generations[block.block_id] = generations.get(block.block_id, 0) + 1
        records.emit("assign", stream="placements", slot=slot_reference(pool, block),
                     previous_slot=previous, previous_refs=0,
                     refs=block.ref_cnt, scope="scheduler_allocation")


@records.best_effort
def pool_reference(pool, block, action, req=None):
    slot = slot_reference(pool, block)
    if slot is not None:
        change = {"touch": 1, "cow_pin": 1, "unpin": -1, "release": -1}.get(action)
        records.emit("slot_ref", stream="placements", slot=slot, refs=block.ref_cnt,
                     previous_refs=block.ref_cnt - change if change is not None else None,
                     action=action, req=req, scope="scheduler_reference")


@records.best_effort
def pool_index_change(pool, block, keys, action):
    slot = slot_reference(pool, block)
    if slot is not None and keys:
        records.emit("slot_index", stream="placements", slot=slot, action=action,
                     keys_with_group=records.normalize(keys), scope="scheduler_prefix_index")


@records.best_effort
def pool_index_reset(pool):
    identity = getattr(pool, "_kvtrace_identity", None)
    if identity is not None:
        records.emit("slot_index_reset", stream="placements", pool=identity,
                     scope="scheduler_prefix_index")


@records.best_effort
def cache_block_indexed(pool, block, request, group, start, end, key):
    slot = slot_reference(pool, block)
    if slot is not None:
        records.emit("scheduler_indexed_span", stream="placements", req=request.request_id,
                     slot=slot, group=group, span=[start, end], key_with_group=records.normalize(key),
                     scope="scheduler_prefix_index")
        live_samples.indexed_span(pool, block, request, group, start, end, key, slot)


def attach(module):
    name = module.__name__
    if name == "vllm.v1.engine.core":
        original = module.EngineCore.preprocess_add_request

        @wraps(original)
        def preprocess(engine, request):
            result = original(engine, request)
            records.engine_input(request, result[0])
            gpu_lifecycle.bind_engine(engine)
            live_samples.engine_input(engine, result[0])
            return result

        module.EngineCore.preprocess_add_request = preprocess
    elif name == "vllm.v1.worker.gpu.model_runner":
        if not gpu_lifecycle.enabled():
            return
        runner_class = module.GPUModelRunner
        original_execute = runner_class.execute_model
        original_prepare_attn = runner_class.prepare_attn
        original_update = runner_class.update_requests

        @wraps(original_execute)
        def execute(runner, scheduler_output, intermediate_tensors=None, dummy_run=False, *args, **kwargs):
            with gpu_lifecycle.model_batch(runner, scheduler_output, dummy_run):
                return original_execute(runner, scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs)

        @wraps(original_prepare_attn)
        def prepare_attn(runner, input_batch):
            result = original_prepare_attn(runner, input_batch)
            gpu_lifecycle.set_input_batch(input_batch)
            return result

        @wraps(original_update)
        def update_requests(runner, scheduler_output):
            result = original_update(runner, scheduler_output)
            gpu_lifecycle.observe_block_mutations(scheduler_output)
            return result

        runner_class.execute_model = execute
        runner_class.prepare_attn = prepare_attn
        runner_class.update_requests = update_requests
    elif name == "vllm.v1.attention.backends.flash_attn":
        if not gpu_lifecycle.enabled():
            return
        original = module.FlashAttentionImpl.do_kv_cache_update

        @wraps(original)
        def model_write(impl, layer, key, value, kv_cache, slot_mapping):
            ticket = gpu_lifecycle.before_model_write(layer, kv_cache, slot_mapping)
            result = original(impl, layer, key, value, kv_cache, slot_mapping)
            gpu_lifecycle.model_write_enqueued(ticket)
            return result

        module.FlashAttentionImpl.do_kv_cache_update = model_write
    elif name == NIXL_MODULE + "connector" and live_samples.any_sampling():
        original = module.NixlPullConnector.register_kv_caches

        @wraps(original)
        def register_caches(connector, kv_caches):
            original(connector, kv_caches)
            live_samples.register_worker(connector.connector_worker)

        module.NixlPullConnector.register_kv_caches = register_caches
    elif name == NIXL_MODULE + "connector":
        return
    elif name == NIXL_MODULE + "pull_scheduler":
        original_finish = module.NixlPullConnectorScheduler.request_finished
        original_allocate = module.NixlPullConnectorScheduler.update_state_after_alloc

        @wraps(original_finish)
        def finish(scheduler, request, block_ids):
            previous = scheduler._reqs_need_recv.get(request.request_id)
            result = original_finish(scheduler, request, block_ids)
            live_samples.prefill_target(scheduler, request, result[1], result[0])
            records.nixl_publish(request, result[1])
            entry = scheduler._reqs_need_recv.get(request.request_id)
            if entry is not previous:
                observe_receive_plan(request, entry, "abort_cleanup", None)
            return result

        @wraps(original_allocate)
        def allocate(scheduler, request, blocks, num_external_tokens):
            previous = scheduler._reqs_need_recv.get(request.request_id)
            result = original_allocate(scheduler, request, blocks, num_external_tokens)
            entry = scheduler._reqs_need_recv.get(request.request_id)
            if entry is not previous:
                observe_receive_plan(request, entry, "scheduled_receive", num_external_tokens)
            return result

        module.NixlPullConnectorScheduler.request_finished = finish
        module.NixlPullConnectorScheduler.update_state_after_alloc = allocate
    elif name == "vllm.v1.core.sched.scheduler":
        original_wait = module.Scheduler._handle_blocked_waiting_request
        original_prefix = module.Scheduler._get_local_prefix_cache_hit

        @wraps(original_prefix)
        def local_prefix(scheduler, request, max_cache_hit_length=None):
            result = original_prefix(scheduler, request, max_cache_hit_length)
            observe_local_prefix(scheduler, request, result, max_cache_hit_length)
            return result

        @wraps(original_wait)
        def handle_wait(scheduler, request):
            waiting = request.status == module.RequestStatus.WAITING_FOR_REMOTE_KVS
            failed = waiting and request.request_id in scheduler.failed_recving_kv_req_ids
            before = request.num_computed_tokens if waiting else None
            result = original_wait(scheduler, request)
            if waiting and result:
                records.scheduler_ready(request, failed, before=before,
                                        prefix_replay=scheduler.prefix_replay_tokens)
            return result

        module.Scheduler._get_local_prefix_cache_hit = local_prefix
        module.Scheduler._handle_blocked_waiting_request = handle_wait
    elif name == "es2_mp_blend.model":
        original = module._record_blend

        @wraps(original)
        def record_model(plan, candidates, chosen, active, layers):
            result = original(plan, candidates, chosen, active, layers)
            records.blend_recompute(plan, candidates, chosen, active, layers, module.CHECK_LAYER)
            return result

        module._record_blend = record_model
    elif name == "lmcache.v1.mp_observability.event_bus":
        attach_bus(module)
    elif name == "lmcache.integration.vllm.vllm_multi_process_adapter":
        original = module.LMCacheMPSchedulerAdapter.maybe_submit_lookup_request

        @wraps(original)
        def lookup(scheduler, request_id, *args, **kwargs):
            result = original(scheduler, request_id, *args, **kwargs)
            if result is True:
                records.mp_session(request_id)
            return result

        module.LMCacheMPSchedulerAdapter.maybe_submit_lookup_request = lookup
    elif name == "lmcache.v1.distributed.storage_manager":
        original = module.StorageManager.submit_prefetch_task

        @wraps(original)
        def prefetch(storage, spec, external_request_id=""):
            handle = original(storage, spec, external_request_id)
            records.prefetch_submission(storage._prefetch_controller, handle)
            return handle

        module.StorageManager.submit_prefetch_task = prefetch
    else:
        raise ValueError(f"No reviewed attachment for {name}")


def attach_bus(module):
    prefixes = ("mp.", "cb.", "l1.", "l2.", "sm.")

    class Subscriber(module.EventSubscriber):
        def get_subscriptions(self):
            return {event_type: records.native_event for event_type in module.EventType
                    if event_type.value.startswith(prefixes)}

    original = module.init_event_bus

    @records.best_effort
    def register(bus):
        if not bus.enabled:
            status(module.__name__, "unsupported", reason="event_bus_disabled")
            return
        bus.register_subscriber(Subscriber())

        @records.best_effort
        def dropped():
            records.emit("provider_drop", provider="lmcache_event_bus",
                         dropped=bus.dropped_events_count(), basis="cumulative")

        bus.subscribe_drops(dropped)
        status(module.__name__, "subscribed", path=module.__file__)

    @wraps(original)
    def init(*args, **kwargs):
        bus = original(*args, **kwargs)
        register(bus)
        return bus

    module.init_event_bus = init


class VerifiedLoader(importlib.abc.Loader):
    def __init__(self, original, receipt):
        self.original = original
        self.receipt = receipt

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        path = module.__spec__.origin
        name = module.__name__
        method = self.receipt["method"]
        reason = None
        code = None
        try:
            data = Path(path).read_bytes()
            observed = hashlib.sha256(data).hexdigest()
            if observed != self.receipt["sha256"]:
                reason = "runtime_source_mismatch"
            else:
                source = data.decode("utf-8")
                if method == "overlay":
                    source = patches.transform(name, source)
                code = compile(source, path, "exec", dont_inherit=True)
        except (OSError, ValueError, SyntaxError) as error:
            reason = str(error)
            observed = None
        if reason is not None:
            status(name, "unsupported", path=path, reason=reason, observed_sha256=observed)
            self.original.exec_module(module)
            return

        if method == "overlay":
            module.__dict__["_kvtrace"] = records
            module.__dict__["_kvtrace_runtime"] = sys.modules[__name__]
            module.__dict__["_kvtrace_live"] = live_samples
        exec(code, module.__dict__)
        if method != "overlay":
            try:
                attach(module)
            except (AttributeError, TypeError, ValueError) as error:
                status(name, "unsupported", path=path, reason=str(error))
                return
        status(name, "loaded", path=path, method=method, sha256=observed,
               boundary=self.receipt["boundary"])


class ReviewedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, receipts):
        self.receipts = receipts

    def find_spec(self, fullname, path=None, target=None):
        receipt = self.receipts.get(fullname)
        if receipt is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = VerifiedLoader(spec.loader, receipt)
            return spec
        status(fullname, "unsupported", reason="live_module_not_a_reviewed_source_file")
        return None


def activate(plan):
    role = role_family(os.environ["KVTRACE_ROLE"])
    if any(isinstance(finder, ReviewedFinder) for finder in sys.meta_path):
        return
    available = {entry["module"]: entry for entry in plan["adapters"]
                 if role in entry["roles"] and entry["verdict"] == "staged"}
    for module in set(available).intersection(sys.modules):
        status(module, "unsupported", reason="already_imported_before_activation")
        del available[module]
    if available:
        sys.meta_path.insert(0, ReviewedFinder(available))
    status("process", "prepared", providers=sorted(available), importer="kvtrace.sitecustomize")
    if role == "router":
        status("router_dispatch", "unsupported", reason=plan["unsupported"]["router_dispatch"])
