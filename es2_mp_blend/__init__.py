# SPDX-License-Identifier: Apache-2.0
"""Prefill-side integration for EvidenceStore's MP Blend experiment."""

from functools import cache


@cache
def register_connector():
    """Register the connector for vLLM's name-only stats reconstruction."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    KVConnectorFactory.register_connector(
        "EvidenceStoreMPBlendConnector",
        "es2_mp_blend.connector",
        "EvidenceStoreMPBlendConnector",
    )
