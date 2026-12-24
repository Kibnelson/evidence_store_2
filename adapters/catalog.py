"""Source identities and supported hook boundaries for the Blend trace-test mirror."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Adapter:
    module: str
    path: str
    sha256: str
    roles: tuple[str, ...]
    method: str
    boundary: str

    def receipt(self):
        return asdict(self)


VLLM = "third_party/checkouts/vllm/vllm/"
LMCACHE = "third_party/checkouts/lmcache/lmcache/"
NIXL = "distributed/kv_transfer/kv_connector/v1/nixl/"
NIXL_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.nixl."

UPSTREAM = {
    "vllm": {"commit": "b24eda7127a9c5c317f699db3f580135eec7322b",
             "tree": "02eb2d498f23077281956678e4123b5283ac751a"},
    "lmcache": {"commit": "bb3d7b6e935ae95811e72adf7741a97e816784b3",
                "tree": "9f21e82dd5254208b32c650a481c65be3b28ea07"},
}

CATALOG = (
    Adapter("vllm.v1.engine.core", VLLM + "v1/engine/core.py",
            "f2c2e6b282fe04719f2b177ed14a4282a0dcbee79f286e9e70b0da49af0ebebb",
            ("prefill", "decode"), "attach", "EngineCore.preprocess_add_request"),
    Adapter(NIXL_MODULE + "pull_scheduler", VLLM + NIXL + "pull_scheduler.py",
            "71c24c5d03b97baca11ca21fc94d0ca7ac3ea352c0cb67c9bda71478475606b0",
            ("prefill",), "attach", "NixlPullConnectorScheduler.request_finished"),
    Adapter(NIXL_MODULE + "pull_worker", VLLM + NIXL + "pull_worker.py",
            "2398e58ad54508465464d61a16a21056a485b7cabfadaa514186911f9be08b7a",
            ("decode",), "overlay", "NixlPullConnectorWorker._read_blocks"),
    Adapter(NIXL_MODULE + "base_worker", VLLM + NIXL + "base_worker.py",
            "1e60110b3ccfc10cb86d53bd94f3e29be3e18bc5183c00f758c3253ab20f8e1d",
            ("decode",), "overlay", "NixlBaseConnectorWorker._pop_done_transfers"),
    Adapter("vllm.v1.core.sched.scheduler", VLLM + "v1/core/sched/scheduler.py",
            "d26621c690ed924d5da286b022ac0f0d7d44d3caa2b5add73fb4743b25de3295",
            ("decode",), "attach", "Scheduler._handle_blocked_waiting_request"),
    Adapter("lmcache.v1.mp_observability.event_bus",
            LMCACHE + "v1/mp_observability/event_bus.py",
            "763a4b701c92c90e3d5ca823009ca4bfba6cb384c1247b0631a180bf56b127b9",
            ("lmcache",), "native", "init_event_bus register_subscriber/subscribe_drops"),
    Adapter("es2_mp_blend.model", "es2_mp_blend/model.py",
            "e455d643a577d3d649615afca86e42ebed9988653b791ffffdc6522ae8e176f7",
            ("prefill",), "attach", "_record_blend"),
    Adapter("es2_mp_blend.connector", "es2_mp_blend/connector.py",
            "3027d224d41e257035d1d1f83bad9025026e4ea5c5cd3132850bfaba4d3c44fb",
            ("prefill",), "overlay", "EvidenceStoreMPBlendConnector._load_sparse_prefill"),
)

UNSUPPORTED = {
    "router_dispatch": "The standalone router wheel has no reviewed dispatch adapter.",
    "gpu_slots": "GPU slot generation, lifetime, and actual device readiness are not captured.",
    "nixl_mixed_memory": "This slice covers the ordinary pull descriptor path only.",
    "nixl_descriptor_geometry": "Descriptor IDs are captured. Byte offsets, lengths, and memory types are unavailable.",
    "tensor_samples": "No tensor sample provider is installed by this adapter set.",
    "blend_recomputed_row_ids": "The model receipt provides counts and ranges, without every selected row ID.",
    "mp_filesystem_bytes": "Native storage events alone cannot prove per-key file payload bytes.",
    "mp_key_request_binding": "Native sessions and object payloads are retained without an inferred engine join.",
}


def role_family(role):
    if role.startswith(("decode", "lmcache")):
        return "decode" if role.startswith("decode") else "lmcache"
    return role
