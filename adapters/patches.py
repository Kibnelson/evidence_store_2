"""Small in-memory edits checked against the reviewed source digests."""

from adapters.catalog import FS_MODULE, NIXL_MODULE


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one reviewed source boundary: {old.strip()}")
    return source.replace(old, new, 1)


def transform(module, source):
    if module == FS_MODULE:
        for indent in ("                        ", "                    "):
            anchor = (
                f"{indent}bitmap.set(i)\n"
                f'{indent}logger.debug(\n{indent}    "FSL2Adapter loaded key '
            )
            source = replace_once(
                source, "\n" + anchor,
                f"\n{indent}_kvtrace.filesystem_read(key, task_id, file_path, num_read)\n" + anchor,
            )
        return source
    if module == "lmcache.v1.distributed.storage_controllers.prefetch_controller":
        return replace_once(
            source,
            "        if abandoned and request.lock_mode == PrefetchLockMode.LOCK:\n"
            "            self._release_all_locks(request)\n\n"
            "    def _abort_request(",
            "        if abandoned and request.lock_mode == PrefetchLockMode.LOCK:\n"
            "            self._release_all_locks(request)\n"
            "        _kvtrace.prefetch_result(self, request, result, published=not abandoned)\n\n"
            "    def _abort_request(",
        )
    if module == "vllm.v1.core.block_pool":
        return block_pool(source)
    if module == "vllm.v1.core.single_type_kv_cache_manager":
        source = replace_once(
            source,
            "        cow_block.ref_cnt += 1\n",
            "        cow_block.ref_cnt += 1\n"
            "        _kvtrace_runtime.pool_reference(self.block_pool, cow_block, 'cow_pin', request_id)\n",
        )
        return replace_once(
            source,
            "                        source_block.ref_cnt += 1\n",
            "                        source_block.ref_cnt += 1\n"
            "                        _kvtrace_runtime.pool_reference(self.block_pool, source_block, 'cow_pin', request_id)\n",
        )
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
            "                    remote_request_id=meta.remote.request_id,\n"
            "                    local_xfer_side_handle=local_xfer_side_handle,",
            "                    remote_request_id=meta.remote.request_id,\n"
            "                    kvtrace_remote_generation=meta.remote.registration_generation,\n"
            "                    local_xfer_side_handle=local_xfer_side_handle,",
        )
        source = replace_once(
            source,
            '        remote_agent: str,\n    ) -> bool:\n'
            '        """Post a READ point-to-point xfer request from a single local worker to',
            '        remote_agent: str,\n        kvtrace_remote_generation: int | None = None,\n'
            '    ) -> bool:\n'
            '        """Post a READ point-to-point xfer request from a single local worker to',
        )
        source = replace_once(
            source,
            "            # Use handle to check completion in future step().",
            "            _kvtrace.nixl_submission(\n"
            "                self, handle, request_id, remote_request_id,\n"
            "                local_block_ids, remote_block_ids, remote_rank,\n"
            "                local_block_descs_ids, remote_block_descs_ids,\n"
            "                remote_registration_generation=kvtrace_remote_generation,\n"
            "                remote_engine_id=dst_engine_id,\n"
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
            '            notified = False\n'
            '            try:\n'
            '                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)\n'
            '                notified = True\n'
            '            except Exception as e:',
        )
        source = replace_once(
            source,
            "            # Report even on notification failure: the KV is already local, and\n",
            "            _kvtrace.nixl_notification(\n"
            "                request_id, remote_request_id, remote_rank, notified,\n"
            "                remote_registration_generation=kvtrace_remote_generation,\n"
            "                remote_engine_id=dst_engine_id, reason='empty_selected_local_read_groups',\n"
            "                no_payload_posted_for_read=True, local_rank=self.tp_rank, awaiting_kvs=awaiting_kvs,\n"
            "            )\n"
            "            # Report even on notification failure: the KV is already local, and\n",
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
            "            for handle in handles:\n                try:\n"
            "                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)\n",
            "            for handle in handles:\n                kvtrace_phase = 'poll'\n                try:\n"
            "                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)\n",
        )
        source = replace_once(
            source,
            "                        res = self.nixl_wrapper.get_xfer_telemetry(handle)\n",
            "                        kvtrace_phase = 'telemetry'\n"
            "                        res = self.nixl_wrapper.get_xfer_telemetry(handle)\n"
            "                        _kvtrace.nixl_done(self, handle, req_id, True, res)\n"
            "                        kvtrace_phase = 'after_done'\n",
        )
        source = replace_once(
            source,
            '                    else:\n                        self._log_failure(\n'
            '                            failure_type="transfer_failed",',
            '                    else:\n'
            '                        _kvtrace.nixl_done(self, handle, req_id, False)\n'
            '                        self._log_failure(\n'
            '                            failure_type="transfer_failed",',
        )
        return replace_once(
            source,
            '                except Exception as e:\n                    self._log_failure(\n'
            '                        failure_type="transfer_exception",',
            '                except Exception as e:\n'
            '                    _kvtrace.nixl_read_exception(self, handle, req_id, kvtrace_phase)\n'
            '                    self._log_failure(\n'
            '                        failure_type="transfer_exception",',
        )
    raise ValueError(f"No reviewed in-memory overlay for {module}")


def block_pool(source):
    boundaries = (
        (
            "        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}\n",
            "        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}\n"
            "        _kvtrace_runtime.pool_created(self)\n",
        ),
        ("        return ret\n", "        _kvtrace_runtime.pool_assigned(self, ret)\n        return ret\n"),
        (
            "        block.reset_hash()\n        return removed_hashes\n",
            "        block.reset_hash()\n"
            "        _kvtrace_runtime.pool_index_change(self, block, removed_hashes, 'remove')\n"
            "        return removed_hashes\n",
        ),
        (
            "        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)\n",
            "        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)\n"
            "        _kvtrace_runtime.pool_index_change(self, block, [block_hash_with_group_id], 'insert')\n",
        ),
        (
            "            block.ref_cnt -= 1\n            self._reuse_watchers[block.block_id] = on_reuse\n",
            "            block.ref_cnt -= 1\n"
            "            _kvtrace_runtime.pool_reference(self, block, 'unpin')\n"
            "            self._reuse_watchers[block.block_id] = on_reuse\n",
        ),
        (
            "            block.ref_cnt += 1\n            if self.metrics_collector:\n",
            "            block.ref_cnt += 1\n"
            "            _kvtrace_runtime.pool_reference(self, block, 'touch')\n"
            "            if self.metrics_collector:\n",
        ),
        (
            "            block.ref_cnt -= 1\n            if block.ref_cnt == 0:\n",
            "            block.ref_cnt -= 1\n"
            "            _kvtrace_runtime.pool_reference(self, block, 'release')\n"
            "            if block.ref_cnt == 0:\n",
        ),
        (
            '        logger.info("Successfully reset prefix cache")\n',
            '        _kvtrace_runtime.pool_index_reset(self)\n'
            '        logger.info("Successfully reset prefix cache")\n',
        ),
        (
            "            self._insert_block_hash(\n"
            "                block_hash_with_group_id,\n"
            "                blk,\n"
            "                num_tokens=num_hash_tokens,\n"
            "            )\n",
            "            self._insert_block_hash(\n"
            "                block_hash_with_group_id,\n"
            "                blk,\n"
            "                num_tokens=num_hash_tokens,\n"
            "            )\n"
            "            _kvtrace_runtime.cache_block_indexed(\n"
            "                self, blk, request, kv_cache_group_id,\n"
            "                (num_cached_blocks + i) * block_size, num_hash_tokens, block_hash_with_group_id,\n"
            "            )\n",
        ),
    )
    for original, replacement in boundaries:
        source = replace_once(source, original, replacement)
    return source
