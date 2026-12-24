"""Small in-memory edits checked against the reviewed source digests."""

from adapters.catalog import NIXL_MODULE


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one reviewed source boundary: {old.strip()}")
    return source.replace(old, new, 1)


def transform(module, source):
    if module == "es2_mp_blend.connector":
        source = replace_once(
            source,
            '        session_id = f"es2-blend-{uuid4().hex}"\n',
            '        session_id = f"es2-blend-{uuid4().hex}"\n'
            '        _kvtrace.blend_session(prefill.request_id, session_id)\n',
        )
        return replace_once(
            source,
            "            ranges = [(row.cur_st, row.cur_ed) for row in matches]\n",
            "            ranges = [(row.cur_st, row.cur_ed) for row in matches]\n"
            "            _kvtrace.blend_applied(prefill.request_id, session_id, matches)\n",
        )
    if module == NIXL_MODULE + "pull_worker":
        source = replace_once(
            source,
            "            # Use handle to check completion in future step().",
            "            _kvtrace.nixl_submission(\n"
            "                self, handle, request_id, remote_request_id,\n"
            "                local_block_ids, remote_block_ids, remote_rank,\n"
            "                local_block_descs_ids, remote_block_descs_ids,\n"
            "            )\n"
            "            # Use handle to check completion in future step().",
        )
        source = replace_once(
            source,
            '            # A full prefix cache hit is indicated with an empty list.\n'
            '            try:\n'
            '                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)\n'
            '            except Exception as e:',
            '            # A full prefix cache hit is indicated with an empty list.\n'
            '            try:\n'
            '                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)\n'
            '                _kvtrace.nixl_notification(request_id, remote_request_id, remote_rank, True)\n'
            '            except Exception as e:\n'
            '                _kvtrace.nixl_notification(request_id, remote_request_id, remote_rank, False)',
        )
        return replace_once(
            source,
            "            if self._mixed_mem_types:\n                self._read_blocks_mixed(",
            '            if self._mixed_mem_types:\n'
            '                _kvtrace.nixl_unsupported(request_id, remote_request_id, "mixed_memory")\n'
            '                self._read_blocks_mixed(',
        )
    if module == NIXL_MODULE + "base_worker":
        source = replace_once(
            source,
            "                        res = self.nixl_wrapper.get_xfer_telemetry(handle)\n",
            "                        res = self.nixl_wrapper.get_xfer_telemetry(handle)\n"
            "                        _kvtrace.nixl_done(self, handle, req_id, True, res)\n",
        )
        return replace_once(
            source,
            '                    else:\n                        self._log_failure(\n'
            '                            failure_type="transfer_failed",',
            '                    else:\n'
            '                        _kvtrace.nixl_done(self, handle, req_id, False)\n'
            '                        self._log_failure(\n'
            '                            failure_type="transfer_failed",',
        )
    raise ValueError(f"No reviewed in-memory overlay for {module}")
