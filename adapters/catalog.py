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
FS_MODULE = "lmcache.v1.distributed.l2_adapters.fs_l2_adapter"
L2_BASE_MODULE = "lmcache.v1.distributed.l2_adapters.base"
MP_LOOKUP_MODULE = "lmcache.v1.multiprocess.modules.lookup"
MP_TRANSFER_MODULE = "lmcache.v1.multiprocess.modules.lmcache_driven_transfer"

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
            ("prefill", "decode"), "attach", "NixlPullConnectorScheduler.request_finished and update_state_after_alloc"),
    Adapter(NIXL_MODULE + "connector", VLLM + NIXL + "connector.py",
            "a6294d0efb6a8007cee783d54cc8e19e6e7e4b1325365291405d62a0cdbcc6b3",
            ("prefill", "decode"), "attach", "NixlPullConnector.register_kv_caches for opt-in sampling"),
    Adapter(NIXL_MODULE + "pull_worker", VLLM + NIXL + "pull_worker.py",
            "2398e58ad54508465464d61a16a21056a485b7cabfadaa514186911f9be08b7a",
            ("decode",), "overlay", "NixlPullConnectorWorker._read_blocks"),
    Adapter(NIXL_MODULE + "base_worker", VLLM + NIXL + "base_worker.py",
            "1e60110b3ccfc10cb86d53bd94f3e29be3e18bc5183c00f758c3253ab20f8e1d",
            ("decode",), "overlay", "NixlBaseConnectorWorker._pop_done_transfers"),
    Adapter("vllm.v1.core.sched.scheduler", VLLM + "v1/core/sched/scheduler.py",
            "d26621c690ed924d5da286b022ac0f0d7d44d3caa2b5add73fb4743b25de3295",
            ("decode",), "attach", "Scheduler._get_local_prefix_cache_hit and _handle_blocked_waiting_request"),
    Adapter("vllm.v1.core.block_pool", VLLM + "v1/core/block_pool.py",
            "30d66bd2ee5c79974e17e883aeaddb19fdc66137d7deddd68211b9ef782ab8f1",
            ("prefill", "decode"), "overlay", "BlockPool allocation, references and cache index"),
    Adapter("vllm.v1.core.single_type_kv_cache_manager", VLLM + "v1/core/single_type_kv_cache_manager.py",
            "7463f295d7c66cacb79e0e2bd09c132eb9a322fe69e83f7c9f5c021b6830c4f9",
            ("prefill", "decode"), "overlay", "Single-type cache copy-on-write reference changes"),
    Adapter("vllm.v1.worker.gpu.model_runner", VLLM + "v1/worker/gpu/model_runner.py",
            "6395ffa476985af7ef36f969264f2a99de11f002b53a0cd5a0e7d6c4980ef6ab",
            ("prefill", "decode"), "attach", "Opt-in eager model batch and KV mutation boundaries"),
    Adapter("vllm.v1.attention.backends.flash_attn", VLLM + "v1/attention/backends/flash_attn.py",
            "8815766f768f709942aa7360dca30766d4e4e1fe19e44770aeba34e66ad89679",
            ("prefill", "decode"), "attach", "Opt-in FlashAttention KV write enqueue and completion"),
    Adapter("lmcache.v1.mp_observability.event_bus",
            LMCACHE + "v1/mp_observability/event_bus.py",
            "763a4b701c92c90e3d5ca823009ca4bfba6cb384c1247b0631a180bf56b127b9",
            ("lmcache",), "native", "init_event_bus register_subscriber/subscribe_drops"),
    Adapter("lmcache.integration.vllm.vllm_multi_process_adapter",
            LMCACHE + "integration/vllm/vllm_multi_process_adapter.py",
            "515fc62335a80ec505640b293f20e33ef2fb6befdf098d7d26a1bcdd0f46bd23",
            ("prefill", "decode"), "attach", "LMCacheMPSchedulerAdapter.maybe_submit_lookup_request"),
    Adapter("lmcache.v1.distributed.storage_manager", LMCACHE + "v1/distributed/storage_manager.py",
            "b29fcb5242a2f5613180cf8c2b5794edf8ba663b68d1d6ba64728436ddfc5542",
            ("lmcache",), "attach", "StorageManager.submit_prefetch_task"),
    Adapter("lmcache.v1.distributed.storage_controllers.prefetch_controller",
            LMCACHE + "v1/distributed/storage_controllers/prefetch_controller.py",
            "d4131e02b185ae0a35724fe4818bf99fc555499d70bb20495e2cab27d6b3efd7",
            ("lmcache",), "overlay", "PrefetchController._poll_load_results and _publish_result"),
    Adapter(FS_MODULE, LMCACHE + "v1/distributed/l2_adapters/fs_l2_adapter.py",
            "f23eba86b818a83a7d445e49f19565d6a54a356a5ce840eb85ad7421f27a618e",
            ("lmcache",), "overlay", "FSL2Adapter per-key filesystem reads, publications, skips, and deletes"),
    Adapter(L2_BASE_MODULE, LMCACHE + "v1/distributed/l2_adapters/base.py",
            "11d1721a503481f7bf44bbcc51c4bce5d1c197021261cd058105ee8dfe4b306f",
            ("lmcache",), "overlay", "L2AdapterInterface.submit_touch"),
    Adapter(MP_LOOKUP_MODULE, LMCACHE + "v1/multiprocess/modules/lookup.py",
            "37662acab242bf6a84db2e039d2773b3074c17751007985a8eda6d4aa66fbfac",
            ("lmcache",), "overlay", "MP lookup complete chunk bindings and metadata touches"),
    Adapter(MP_TRANSFER_MODULE, LMCACHE + "v1/multiprocess/modules/lmcache_driven_transfer.py",
            "665fdd556802484420badd978fb9a1577b8f07a0b7a1f3320b69520e4ec2f123",
            ("lmcache",), "overlay", "LMCacheDrivenTransferModule.retrieve object geometry"),
    Adapter("es2_mp_blend.model", "es2_mp_blend/model.py",
            "e455d643a577d3d649615afca86e42ebed9988653b791ffffdc6522ae8e176f7",
            ("prefill",), "attach", "_record_blend"),
    Adapter("es2_mp_blend.connector", "es2_mp_blend/connector.py",
            "3027d224d41e257035d1d1f83bad9025026e4ea5c5cd3132850bfaba4d3c44fb",
            ("prefill",), "overlay", "EvidenceStoreMPBlendConnector._load_sparse_prefill"),
)

UNSUPPORTED = {
    "router_dispatch": "The standalone router wheel has no reviewed dispatch adapter.",
    "gpu_device_residency": "Opt-in eager FlashAttention write events do not establish complete device residency. Connector copies, model-specific writes, and all-rank device readiness require separate evidence.",
    "gpu_kv_cross_rank_identity": "Scheduler slot generations are not projected into worker physical descriptor IDs across ranks or layouts.",
    "nixl_mixed_memory": "This slice covers the ordinary pull descriptor path only.",
    "nixl_descriptor_geometry": "Ordinary paths with both registered lists expose lengths and memory types. Split or unobserved lists have unknown payload geometry. Device addresses are omitted.",
    "tensor_samples": "Opt-in same-process synthetic sampling covers one eight-token slice in layer 0, rank 0.",
    "nixl_payload_capture": "Opt-in MT-RAG captures valid payload rows for verified ordinary BF16 TP1 reads; padding and prior decoder contents are excluded.",
    "blend_recomputed_row_ids": "The model receipt provides counts and ranges, without every selected row ID.",
    "mp_physical_disk_traffic": "Accepted filesystem payload can be served from host page cache.",
    "mp_store_only_binding": "An MP operation without an observed lookup/session binding remains unjoined.",
}


def role_family(role):
    if role.startswith(("decode", "lmcache")):
        return "decode" if role.startswith("decode") else "lmcache"
    return role
