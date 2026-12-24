"""Install verified adapters at the imports actually used by each process."""

import hashlib
import importlib.abc
import importlib.machinery
import os
import sys
from functools import wraps
from pathlib import Path

from adapters import patches, records
from adapters.catalog import NIXL_MODULE, role_family

def status(adapter, verdict, **details):
    records.emit("adapter_status", adapter=adapter, verdict=verdict, **details)


def attach(module):
    name = module.__name__
    if name == "vllm.v1.engine.core":
        original = module.EngineCore.preprocess_add_request

        @wraps(original)
        def preprocess(engine, request):
            result = original(engine, request)
            records.engine_input(request, result[0])
            return result

        module.EngineCore.preprocess_add_request = preprocess
    elif name == NIXL_MODULE + "pull_scheduler":
        original = module.NixlPullConnectorScheduler.request_finished

        @wraps(original)
        def finish(scheduler, request, block_ids):
            result = original(scheduler, request, block_ids)
            records.nixl_publish(request, result[1])
            return result

        module.NixlPullConnectorScheduler.request_finished = finish
    elif name == "vllm.v1.core.sched.scheduler":
        original = module.Scheduler._handle_blocked_waiting_request

        @wraps(original)
        def handle_wait(scheduler, request):
            waiting = request.status == module.RequestStatus.WAITING_FOR_REMOTE_KVS
            failed = waiting and request.request_id in scheduler.failed_recving_kv_req_ids
            result = original(scheduler, request)
            if waiting and result:
                records.scheduler_ready(request, failed)
            return result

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
