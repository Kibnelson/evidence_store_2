"""Adapt the pinned vLLM worker to upstream in-process CacheBlend."""

from lmcache import lmcache_native
from lmcache.inprocess.v1.compute import positional_encoding
from lmcache.inprocess.v1.compute.models.utils import VLLMModelTracker
from lmcache.inprocess.v1.gpu_connector import gpu_connectors
from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.common.utils import assert_is_vllm_mla_or_flash_attn_or_flash_infer
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu_worker import Worker

from es2_naive_blend.kv_transfer import InProcessDeviceOps


def _inprocess_get_rope(*, dual_chunk_attention_config=None, **kwargs):
    # InProcess rc4 passes the retired keyword for standard Qwen3 RoPE.
    if dual_chunk_attention_config is not None:
        raise ValueError("The colocated worker supports standard RoPE without dual-chunk attention")
    return get_rope(**kwargs)


def _assert_layerwise_prefix_format(engine_kv_format):
    # The prefix connector uses the same packed copy with token-major staging.
    if engine_kv_format != lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS:
        assert_is_vllm_mla_or_flash_attn_or_flash_infer(engine_kv_format)


class BlendWorker(Worker):
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # The native connector looks up the model while vLLM allocates its
        # KV cache. Keep vLLM's initialization and allocation order intact.
        positional_encoding.vllm_get_rope = _inprocess_get_rope
        if not isinstance(gpu_connectors.device_ops, InProcessDeviceOps):
            gpu_connectors.device_ops = InProcessDeviceOps(
                gpu_connectors.device_ops, lmcache_native
            )
            gpu_connectors.assert_is_vllm_mla_or_flash_attn_or_flash_infer = (
                _assert_layerwise_prefix_format
            )
        VLLMModelTracker.register_model(ENGINE_NAME, self.get_model())
        super().initialize_from_config(kv_cache_config)
