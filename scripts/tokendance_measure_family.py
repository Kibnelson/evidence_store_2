"""Measure offline Master–Mirror encoding of verified CPU KV tensors."""

import json
from pathlib import Path
import sys


def measure_family(family, semantic, lmcache_source, expected_source, source_identity):
    import torch

    lmcache_source = Path(lmcache_source).resolve()
    actual_source = source_identity(lmcache_source)
    if actual_source["status_porcelain"] or any(
        actual_source[field] != expected_source[field] for field in ("commit", "tree")
    ):
        raise ValueError("The codec requires the clean pinned LMCache source.")

    sys.path.insert(0, str(lmcache_source))
    from lmcache.v1.distributed.serde import kmesh_family as codec

    if not Path(codec.__file__).resolve().is_relative_to(lmcache_source):
        raise ValueError("The family codec was imported outside the pinned LMCache source.")

    members = semantic["members"]
    request_ids = [member["trace_request_id"] for member in members]
    if len(request_ids) != 4 or len(set(request_ids)) != 4 or set(request_ids) != set(family):
        raise ValueError("Expected four independently verified numerical family members.")

    tensors, spans = [], []
    for member, request_id in zip(members, request_ids, strict=True):
        selected = member["selected_spans"]["spans"]
        if not selected or any(
            left[1] != right[0] for left, right in zip(selected, selected[1:])
        ):
            raise ValueError("The family codec requires one contiguous content-aligned span per member.")
        key, value = family[request_id]["key"], family[request_id]["value"]
        if any(
            tensor.device.type != "cpu"
            or tensor.dtype != torch.bfloat16
            or tensor.shape != (24, 512, 128)
            or not tensor.is_contiguous()
            for tensor in (key, value)
        ):
            raise ValueError("Expected contiguous captured BF16 KV with shape [24, 512, 128] on CPU.")
        tensors.append(
            torch.stack((key, value)).permute(0, 2, 1, 3).contiguous().reshape(2, 512, -1)
        )
        spans.append((selected[0][0], selected[-1][1]))

    spans = tuple(spans)
    candidates = []
    best_blob = None
    best_index = 0
    for index, request_id in enumerate(request_ids):
        blob = codec.encode_family(tensors, spans, index)
        candidates.append({
            "index": index,
            "request_id": request_id,
            "encoded_family_bytes": len(blob),
        })
        if best_blob is None or len(blob) < len(best_blob):
            best_blob = blob
            best_index = index

    recovered = codec.decode_family(best_blob)
    if not all(
        torch.equal(want.view(torch.int16), got.view(torch.int16))
        for want, got in zip(tensors, recovered, strict=True)
    ):
        raise ValueError("The family codec failed bitwise restoration.")
    damaged = bytearray(best_blob)
    damaged[-1] ^= 1
    try:
        codec.decode_family(bytes(damaged))
    except codec.KMeshFamilyCodecError:
        pass
    else:
        raise ValueError("The family codec accepted a corrupt payload.")

    framing = len(codec.MAGIC) + 8
    header_size = int.from_bytes(best_blob[len(codec.MAGIC):framing], "little")
    header = json.loads(best_blob[framing:framing + header_size])
    if header["master_index"] != best_index:
        raise ValueError("The encoded header selected a different Master.")
    sections = header["sections"]
    accounting = []
    for index, (request_id, tensor, entry) in enumerate(
        zip(request_ids, tensors, header["members"], strict=True)
    ):
        is_master = index == best_index
        if is_master:
            descriptors = [section for section in sections if section["label"] == "master"]
        else:
            descriptors = [
                section for section in sections if section["label"].startswith(f"{index}/")
            ]
        payload = {section["label"]: section["length"] for section in descriptors}
        payload_bytes = sum(payload.values())
        member_json_bytes = len(json.dumps(entry, sort_keys=True).encode())
        descriptor_json_bytes = sum(
            len(json.dumps(section, sort_keys=True).encode()) for section in descriptors
        )
        attributable_bytes = payload_bytes + member_json_bytes + descriptor_json_bytes
        dense_bytes = tensor.numel() * tensor.element_size()
        shared_start, shared_end = entry["shared_span"]
        row = {
            "index": index,
            "request_id": request_id,
            "role": "master" if is_master else "mirror",
            "shared_span": entry["shared_span"],
            "shared_blocks": (shared_end - shared_start + 31) // 32,
            "dense_bytes": dense_bytes,
            "payload_bytes": payload_bytes,
            "member_json_bytes": member_json_bytes,
            "section_descriptors_json_bytes": descriptor_json_bytes,
            "attributable_encoded_bytes": attributable_bytes,
            "dense_to_attributable_ratio": dense_bytes / attributable_bytes,
        }
        if not is_master:
            changed_keys = entry["k_changed_aligned_indices"]
            changed_values = entry["v_changed_aligned_indices"]
            changed = set(changed_keys) | set(changed_values)
            changed_blocks = sorted({position // 32 for position in changed})
            row.update(
                private_payload_bytes=payload.get(f"{index}/private", 0),
                key_shared_diff_payload_bytes=payload.get(f"{index}/k/shared_diff", 0),
                value_shared_diff_payload_bytes=payload.get(f"{index}/v/shared_diff", 0),
                changed_key_shared_token_count=len(changed_keys),
                changed_value_shared_token_count=len(changed_values),
                changed_either_plane_shared_token_count=len(changed),
                changed_shared_blocks=len(changed_blocks),
                changed_shared_block_indices=changed_blocks,
            )
        accounting.append(row)

    payload_bytes = sum(row["payload_bytes"] for row in accounting)
    shared_json_bytes = header_size - sum(
        row["member_json_bytes"] + row["section_descriptors_json_bytes"] for row in accounting
    )
    if shared_json_bytes < 0 or framing + header_size + payload_bytes != len(best_blob):
        raise ValueError("The member payload and JSON accounting does not match the family blob.")
    dense_bytes = sum(row["dense_bytes"] for row in accounting)
    return {
        "schema_version": 1,
        "kind": "offline_family_encoding",
        "codec_source": {field: expected_source[field] for field in ("commit", "tree")},
        "members": accounting,
        "reference_master_index": 0,
        "selected_master_index": best_index,
        "master_selection": "smallest encoded family, ties resolved by member order",
        "master_candidates": candidates,
        "dense_family_bytes": dense_bytes,
        "encoded_family_bytes": len(best_blob),
        "dense_to_encoded_family_ratio": dense_bytes / len(best_blob),
        "payload_bytes": payload_bytes,
        "header_json_bytes": header_size,
        "shared_header_json_bytes": shared_json_bytes,
        "framing_bytes": framing,
        "shared_overhead_bytes": shared_json_bytes + framing,
        "shared_change_block_size_tokens": 32,
        "all_members_bitwise_exact": True,
        "corruption_rejected": True,
        "live_gpu_page_sharing": False,
        "performance_claim": False,
    }
