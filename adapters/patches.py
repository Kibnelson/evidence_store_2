"""Small in-memory edits checked against the reviewed source digests."""

from adapters.catalog import FS_MODULE, L2_BASE_MODULE, MP_LOOKUP_MODULE, MP_TRANSFER_MODULE, NIXL_MODULE


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one reviewed source boundary: {old.strip()}")
    return source.replace(old, new, 1)


def filesystem(source):
    source = replace_once(
        source,
        "        dst_buf: Union[bytearray, memoryview, bytes],\n    ) -> int:\n"
        '        """Synchronous O_DIRECT read',
        "        dst_buf: Union[bytearray, memoryview, bytes],\n"
        "        kvtrace_opened_files: list | None = None,\n    ) -> int:\n"
        '        """Synchronous O_DIRECT read',
    )
    source = replace_once(
        source,
        "                with fdo:\n                    return _readinto_full(fdo, dst_buf)\n",
        "                with fdo:\n"
        "                    if kvtrace_opened_files is None:\n"
        "                        return _readinto_full(fdo, dst_buf)\n"
        "                    version = _kvtrace.filesystem_file_identity(fdo)\n"
        "                    try:\n"
        "                        return _readinto_full(fdo, dst_buf)\n"
        "                    finally:\n"
        "                        kvtrace_opened_files.append((version, _kvtrace.filesystem_file_identity(fdo)))\n",
    )
    source = replace_once(
        source,
        '        with open(file_path, "rb") as f:\n            return _readinto_full(f, dst_buf)\n',
        '        with open(file_path, "rb") as f:\n'
        "            if kvtrace_opened_files is None:\n"
        "                return _readinto_full(f, dst_buf)\n"
        "            version = _kvtrace.filesystem_file_identity(f)\n"
        "            try:\n"
        "                return _readinto_full(f, dst_buf)\n"
        "            finally:\n"
        "                kvtrace_opened_files.append((version, _kvtrace.filesystem_file_identity(f)))\n",
    )
    source = replace_once(
        source,
        "            file_path = self._key_to_path(key)\n            try:\n"
        "                dst_buf: Union[bytes, memoryview] = objects[i].byte_array\n"
        "                expected = len(dst_buf)\n                num_read: Optional[int] = None\n",
        "            file_path = self._key_to_path(key)\n"
        "            expected: Optional[int] = None\n            num_read: Optional[int] = None\n"
        "            kvtrace_opened_files = []\n            kvtrace_error = None\n"
        "            try:\n                dst_buf: Union[bytes, memoryview] = objects[i].byte_array\n"
        "                expected = len(dst_buf)\n",
    )
    source = replace_once(
        source,
        "                if self._use_odirect:\n                    num_read = await self._loop.run_in_executor(\n"
        "                        None,\n                        self._read_with_odirect,\n"
        "                        file_path,\n                        dst_buf,\n                    )\n",
        "                if self._use_odirect:\n                    num_read = await self._loop.run_in_executor(\n"
        "                        None,\n                        self._read_with_odirect,\n"
        "                        file_path,\n                        dst_buf,\n                        kvtrace_opened_files,\n"
        "                    )\n",
    )
    source = replace_once(
        source,
        '                async with aiofiles.open(file_path, "rb") as f:\n'
        "                    if self._read_ahead_size is None:\n",
        '                async with aiofiles.open(file_path, "rb") as f:\n'
        "                    kvtrace_version = _kvtrace.filesystem_file_identity(f)\n"
        "                    kvtrace_opened_files.append((kvtrace_version, None))\n"
        "                    if self._read_ahead_size is None:\n",
    )
    source = replace_once(
        source,
        "                            num_read = n_head\n\n                    if num_read != expected:\n",
        "                            num_read = n_head\n\n"
        "                    kvtrace_opened_files[-1] = (kvtrace_version, _kvtrace.filesystem_file_identity(f))\n"
        "                    if num_read != expected:\n",
    )
    source = replace_once(
        source,
        "            except FileNotFoundError:\n                continue\n            except Exception:\n"
        '                logger.exception(\n                    "FSL2Adapter failed to load %s",\n'
        "                    file_path,\n                )\n                continue\n\n"
        "        loaded_keys = [keys[i] for i in bitmap.get_indices_list()]\n",
        "            except FileNotFoundError as error:\n"
        "                kvtrace_error = error\n"
        "                if num_read is None and not kvtrace_opened_files:\n                    num_read = 0\n"
        "                continue\n            except Exception as error:\n                kvtrace_error = error\n"
        '                logger.exception(\n                    "FSL2Adapter failed to load %s",\n'
        "                    file_path,\n                )\n                continue\n"
        "            finally:\n"
        "                opened, ended = kvtrace_opened_files[-1] if kvtrace_opened_files else (None, None)\n"
        "                _kvtrace.filesystem_read(\n"
        "                    key, task_id, file_path, num_read, expected_bytes=expected, adapter=self,\n"
        "                    opened_file=opened, closed_file=ended, error=kvtrace_error,\n"
        "                )\n\n        loaded_keys = [keys[i] for i in bitmap.get_indices_list()]\n",
    )
    return filesystem_mutations(source)


def filesystem_mutations(source):
    source = replace_once(
        source,
        "        self, file_path: Path, buf: Union[bytearray, memoryview, bytes]\n    ) -> None:\n"
        '        """Synchronous O_DIRECT write',
        "        self, file_path: Path, buf: Union[bytearray, memoryview, bytes],\n"
        "        kvtrace_fds: list | None = None,\n    ) -> None:\n"
        '        """Synchronous O_DIRECT write',
    )
    source = replace_once(
        source,
        "                    _write_full(fd, buf)\n                finally:\n                    os.close(fd)\n"
        "                return\n            except OSError as e:",
        "                    _write_full(fd, buf)\n"
        "                    if kvtrace_fds is not None:\n"
        "                        _kvtrace.filesystem_pin_fd(fd, kvtrace_fds)\n"
        "                finally:\n                    os.close(fd)\n"
        "                return\n            except OSError as e:",
    )
    source = replace_once(
        source,
        '        with open(file_path, "wb") as f:\n            f.write(buf)\n',
        '        with open(file_path, "wb") as f:\n            f.write(buf)\n'
        "            if kvtrace_fds is not None:\n"
        "                _kvtrace.filesystem_pin_fd(f.fileno(), kvtrace_fds)\n",
    )
    source = replace_once(
        source,
        '        pairs: list[tuple[ObjectKey, "MemoryObj"]],\n'
        "    ) -> tuple[list[ObjectKey], list[int], bool]:\n",
        '        pairs: list[tuple[ObjectKey, "MemoryObj"]],\n'
        "        kvtrace_task_id: L2TaskId | None = None,\n"
        "    ) -> tuple[list[ObjectKey], list[int], bool]:\n",
    )
    source = replace_once(
        source,
        "            if os.path.exists(file_path):\n                continue\n"
        "            try:\n                buf = obj.byte_array\n                size = len(buf)\n"
        "                if self._use_odirect:\n                    self._write_with_odirect(tmp_path, buf)\n",
        "            if os.path.exists(file_path):\n"
        "                _kvtrace.filesystem_write(self, kvtrace_task_id, key, file_path, skipped=True)\n"
        "                continue\n"
        "            kvtrace_fds = []\n            size = None\n"
        "            try:\n                buf = obj.byte_array\n                size = len(buf)\n"
        "                if self._use_odirect:\n                    self._write_with_odirect(tmp_path, buf, kvtrace_fds)\n",
    )
    source = replace_once(
        source,
        "                        _write_full(fd, buf)\n                    finally:\n                        os.close(fd)\n"
        "                os.replace(tmp_path, file_path)\n            except Exception:\n",
        "                        _write_full(fd, buf)\n"
        "                        _kvtrace.filesystem_pin_fd(fd, kvtrace_fds)\n"
        "                    finally:\n                        os.close(fd)\n"
        "                os.replace(tmp_path, file_path)\n"
        "                _kvtrace.filesystem_write(\n"
        "                    self, kvtrace_task_id, key, file_path, published=True, expected_bytes=size,\n"
        "                    opened_file=_kvtrace.filesystem_published_identity(kvtrace_fds, file_path),\n"
        "                )\n"
        "            except Exception as error:\n"
        "                _kvtrace.filesystem_write(self, kvtrace_task_id, key, file_path,\n"
        "                                          expected_bytes=size, error=error)\n",
    )
    source = replace_once(
        source,
        "                failed = True\n                continue\n            stored.append(key)\n",
        "                failed = True\n                continue\n"
        "            finally:\n                for kvtrace_fd in kvtrace_fds:\n"
        "                    _kvtrace.filesystem_close_fd(kvtrace_fd)\n"
        "            stored.append(key)\n",
    )
    source = replace_once(
        source, "None, self._store_keys_sync, batch\n", "None, self._store_keys_sync, batch, task_id\n",
    )
    return replace_once(
        source,
        "            async with sem:\n                try:\n"
        "                    size = (await aiofiles.os.stat(file_path)).st_size\n"
        "                    await aiofiles.os.unlink(file_path)\n"
        "                except FileNotFoundError:\n                    return None\n"
        '                except Exception:\n                    logger.exception(\n'
        '                        "FSL2Adapter failed to delete %s",\n'
        "                        file_path,\n                    )\n                    return None\n"
        "            return key, size\n",
        "            async with sem:\n                kvtrace_stat = None\n                kvtrace_error = None\n"
        "                try:\n                    metadata = await aiofiles.os.stat(file_path)\n"
        "                    size = metadata.st_size\n"
        "                    kvtrace_stat = _kvtrace.filesystem_stat_identity(metadata)\n"
        "                    await aiofiles.os.unlink(file_path)\n"
        "                except FileNotFoundError as error:\n                    kvtrace_error = error\n"
        "                    return None\n"
        "                except Exception as error:\n                    kvtrace_error = error\n"
        '                    logger.exception(\n                        "FSL2Adapter failed to delete %s",\n'
        "                        file_path,\n                    )\n                    return None\n"
        "                finally:\n                    _kvtrace.filesystem_delete(\n"
        "                        self, key, file_path, path_snapshot=kvtrace_stat, error=kvtrace_error,\n"
        "                    )\n"
        "            return key, size\n",
    )


def transform(module, source):
    if module == FS_MODULE:
        return filesystem(source)
    if module == L2_BASE_MODULE:
        return replace_once(
            source,
            "        self._notify_keys_accessed(keys)\n\n    def _notify_keys_stored(",
            "        self._notify_keys_accessed(keys)\n"
            "        _kvtrace.l2_metadata_touch(self, keys)\n\n    def _notify_keys_stored(",
        )
    if module == MP_LOOKUP_MODULE:
        source = replace_once(
            source,
            "            self._ctx.storage_manager.touch_cached_keys(\n"
            "                _chunk_major_object_keys(",
            "            _kvtrace.touch_cached_keys(\n"
            "                self._ctx.storage_manager, key.request_id, 'apc_covered_prefix',\n"
            "                _chunk_major_object_keys(",
        )
        source = replace_once(
            source,
            "        self._ctx.storage_manager.touch_cached_keys(obj_keys)\n",
            "        _kvtrace.touch_cached_keys(\n"
            "            self._ctx.storage_manager, request_id, 'end_session', obj_keys)\n",
        )
        source = replace_once(
            source,
            "        if (\n"
            "            self._ctx.event_bus.has_subscribers(EventType.MP_TOKENS)\n"
            "            and self._ctx.storage_manager.l2_adapters()\n"
            "        ):\n",
            "        kvtrace_token_bindings = self._ctx.event_bus.has_subscribers(EventType.MP_TOKENS)\n"
            "        if kvtrace_token_bindings and self._ctx.storage_manager.l2_adapters():\n",
        )
        return replace_once(
            source,
            "\n        spec = PrefetchTaskSpec(\n            key_groups=ipc_key_to_grouped_object_keys(\n",
            "        elif kvtrace_token_bindings:\n"
            "            _kvtrace.mp_lookup_token_binding(\n"
            "                key, suffix_hashes, chunk_hashes[start_chunk - 1] if start_chunk else None,\n"
            "                start_chunk, chunk_size, unpack_token_ids,\n"
            "            )\n\n"
            "        spec = PrefetchTaskSpec(\n            key_groups=ipc_key_to_grouped_object_keys(\n",
        )
    if module == MP_TRANSFER_MODULE:
        return mp_retrieve(source)
    if module == "lmcache.v1.distributed.storage_controllers.prefetch_controller":
        source = replace_once(
            source,
            "            request.load_bytes_by_adapter.pop(adapter_idx, None)\n\n"
            "            self._event_bus.publish(",
            "            request.load_bytes_by_adapter.pop(adapter_idx, None)\n"
            "            _kvtrace.l2_load_completed(\n"
            "                self, request.request_id, self._l2_adapters[adapter_idx], task_id, loaded_keys)\n\n"
            "            self._event_bus.publish(",
        )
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
            "            # Begin async xfer.\n            self.nixl_wrapper.transfer(handle)\n",
            "            kvtrace_operation = None\n"
            "            if _kvtrace_live.any_sampling():\n"
            "                kvtrace_operation = _kvtrace.nixl_operation_id()\n"
            "                if _kvtrace_live.nixl_payload.enabled():\n"
            "                    _kvtrace_live.payload_receive_plan(\n"
            "                        self, request_id, remote_request_id, local_block_ids, remote_block_ids,\n"
            "                        pairs, remote_info, by_region=by_region, awaiting=awaiting_kvs,\n"
            "                        operation=kvtrace_operation, remote_rank=remote_rank,\n"
            "                    )\n"
            "                else:\n"
            "                    _kvtrace_live.before_read(\n"
            "                        self, request_id, remote_request_id, local_block_ids, remote_block_ids,\n"
            "                        region_indexed=by_region, operation=kvtrace_operation,\n"
            "                    )\n"
            "            # Begin async xfer.\n            self.nixl_wrapper.transfer(handle)\n",
        )
        source = replace_once(
            source,
            "            # Use handle to check completion in future step().",
            "            _kvtrace.nixl_submission(\n"
            "                self, handle, request_id, remote_request_id,\n"
            "                local_block_ids, remote_block_ids, remote_rank,\n"
            "                local_block_descs_ids, remote_block_descs_ids,\n"
            "                remote_registration_generation=kvtrace_remote_generation,\n"
            "                remote_engine_id=dst_engine_id, local_dlist=local_xfer_side_handle,\n"
            "                remote_dlist=remote_xfer_side_handle,\n"
            "                operation=kvtrace_operation,\n"
            "                geometry=_kvtrace.nixl_geometry(\n"
            "                    self, remote_info, pairs, read_spec, remote_region_num_blocks, block_size_ratio,\n"
            "                ),\n"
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
            "        self._cleanup_remote_engines()\n        return KVConnectorTransferResults(\n",
            "        self._cleanup_remote_engines()\n"
            "        _kvtrace_live.after_receive(self, done_recving, failed_recv_reqs)\n"
            "        return KVConnectorTransferResults(\n",
        )
        source = replace_once(
            source,
            '        # NIXL_INIT_AGENT to be used for preparations of local descs.\n'
            '        handle = self.nixl_wrapper.prep_xfer_dlist(\n'
            '            "NIXL_INIT_AGENT", blocks_data, mem_type=self.region_mem_types[0]\n'
            '        )\n        return handle, blocks_data\n',
            '        # NIXL_INIT_AGENT to be used for preparations of local descs.\n'
            '        handle = self.nixl_wrapper.prep_xfer_dlist(\n'
            '            "NIXL_INIT_AGENT", blocks_data, mem_type=self.region_mem_types[0]\n'
            '        )\n'
            '        _kvtrace.nixl_register_dlist(self, handle, blocks_data, self.region_mem_types[0])\n'
            '        return handle, blocks_data\n',
        )
        source = replace_once(
            source,
            '        stage.xfer_side_handles[remote_tp_rank] = self.nixl_wrapper.prep_xfer_dlist(\n'
            '            remote_agent_name, blocks_data, mem_type=remote_mem_types.pop()\n'
            '        )\n',
            '        remote_memory_type = remote_mem_types.pop()\n'
            '        stage.xfer_side_handles[remote_tp_rank] = self.nixl_wrapper.prep_xfer_dlist(\n'
            '            remote_agent_name, blocks_data, mem_type=remote_memory_type\n'
            '        )\n'
            '        _kvtrace.nixl_register_dlist(\n'
            '            self, stage.xfer_side_handles[remote_tp_rank], blocks_data, remote_memory_type,\n'
            '        )\n',
        )
        source = replace_once(
            source,
            '        for stage in self._remote_stages.pop(engine_id, {}).values():\n'
            '            for handle in stage.xfer_side_handles.values():\n'
            '                self.nixl_wrapper.release_dlist_handle(handle)\n',
            '        for stage in self._remote_stages.pop(engine_id, {}).values():\n'
            '            for handle in stage.xfer_side_handles.values():\n'
            '                self.nixl_wrapper.release_dlist_handle(handle)\n'
            '                _kvtrace.nixl_forget_dlist(self, handle)\n',
        )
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


def mp_retrieve(source):
    boundaries = (
        (
            "            prefetched_keys: list[ObjectKey] = []\n",
            "            prefetched_keys: list[ObjectKey] = []\n"
            "            kvtrace_copied_object_bytes = []\n",
        ),
        (
            "                    total_bytes += sum(mo.get_size() for mo in window_objs)\n",
            "                    kvtrace_window_sizes = [mo.get_size() for mo in window_objs]\n"
            "                    total_bytes += sum(kvtrace_window_sizes)\n",
        ),
        (
            "                    prefetched_keys.extend(in_window_keys)\n",
            "                    prefetched_keys.extend(in_window_keys)\n"
            "                    kvtrace_copied_object_bytes.extend(kvtrace_window_sizes)\n",
        ),
        (
            "                self._ctx.event_bus.publish_on_stream(\n"
            "                    cache_context.cupy_stream,\n"
            "                    Event(\n"
            "                        event_type=EventType.MP_RETRIEVE_END,\n",
            "                _kvtrace.mp_retrieve_geometry(\n"
            "                    key, transfer_key, instance_id, cache_context.device, model_name,\n"
            "                    chunk_size, skip_first_n_tokens, group_skips, skipped_groups,\n"
            "                    bool(unfull_obj_keys), retrieve_succeeded, prefetched_keys,\n"
            "                    kvtrace_copied_object_bytes, total_bytes, num_tokens,\n"
            "                )\n"
            "                self._ctx.event_bus.publish_on_stream(\n"
            "                    cache_context.cupy_stream,\n"
            "                    Event(\n"
            "                        event_type=EventType.MP_RETRIEVE_END,\n",
        ),
    )
    for original, replacement in boundaries:
        source = replace_once(source, original, replacement)
    return source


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
