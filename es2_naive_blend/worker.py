"""Register the loaded model before vLLM initializes in-process CacheBlend."""

from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.inprocess.v1.compute.models.utils import VLLMModelTracker
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu_worker import Worker


class BlendWorker(Worker):
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # The native connector looks up the model while vLLM allocates its
        # KV cache. Keep vLLM's initialization and allocation order intact.
        VLLMModelTracker.register_model(ENGINE_NAME, self.get_model())
        super().initialize_from_config(kv_cache_config)
