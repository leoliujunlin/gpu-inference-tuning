"""Read-only worker extension: report physical KV block requirements, no tensor operations."""


def _group_allocation(group, config):
    if hasattr(group, 'max_allocated_blocks_per_request'):
        # This is the same per-group allocation used by native get_kv_cache_capacity.
        # Layers in this group share one block table. Their bytes add, their IDs do not.
        blocks = group.max_allocated_blocks_per_request(config)
        page = group.page_size_bytes
        manager = group.manager_cls.__name__
        policy = repr(group.manager_config)
        return {
            'type': manager,
            'spec': f'KVCacheGroup(block_size={group.block_size}, manager_config={policy})',
            'layer_specs': {name: repr(spec) for name, spec in group.kv_cache_specs.items()},
            'dcp_sharded': group.dcp_sharded,
            'page_size_bytes': page,
            'request_bytes': blocks * page,
            'request_blocks': blocks,
        }

    spec = group.kv_cache_spec
    required_bytes = spec.max_memory_usage_bytes(config)
    page = spec.page_size_bytes
    return {
        'type': type(spec).__name__,
        'spec': repr(spec),
        'page_size_bytes': page,
        'request_bytes': required_bytes,
        'request_blocks': (required_bytes + page - 1) // page,
    }


class KVCapacityObserver:
    def init_worker_extension(self):
        # Each DP writes its own post-ready CPU snapshot. The public RPC routes
        # to DP0 only, so one RPC response must not be mistaken for all ranks.
        import os,threading,time,json,urllib.request
        from pathlib import Path
        directory=Path(os.environ['KV_GROUP_OBSERVER_DIR'])
        rank=self.vllm_config.parallel_config.data_parallel_rank
        def capture():
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline=time.time()+1800
            while time.time()<deadline:
                try:
                    with opener.open('http://127.0.0.1:'+os.environ.get('KV_GROUP_OBSERVER_PORT','18133')+'/health',timeout=1) as response:
                        if response.status!=200:continue
                    snapshot=self.inspect_kv_group_capacity()
                    snapshot['capture_stage']='post_ready_before_formal_requests'
                    target=directory/f'kv_group_capacity_rank{rank}.json'
                    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(snapshot,indent=2));tmp.replace(target)
                    return
                except Exception as error:
                    last=str(error)
                time.sleep(.5)
            (directory/f'kv_group_capacity_rank{rank}.error.txt').write_text(last)
        threading.Thread(target=capture,name='kv-capacity-once',daemon=True).start()

    def inspect_kv_group_capacity(self):
        import copy,math
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
        cfg=self.model_runner.kv_cache_config
        base=self.vllm_config
        pc=base.parallel_config
        out={'kind':'kv_group_capacity_v1','dp_rank':pc.data_parallel_rank,'tp_rank':getattr(self,'rank',None),
             'num_blocks':cfg.num_blocks,'host_num_blocks':getattr(cfg,'hisparse_host_num_blocks',None),
             'max_num_seqs':base.scheduler_config.max_num_seqs,'configured_max_model_len':base.model_config.max_model_len,
             'reported_capacity':get_kv_cache_capacity(base,cfg),'lengths':{}}
        extra=base.speculative_config.num_speculative_tokens if base.speculative_config else 0
        out['lookahead_tokens']=extra
        for length in sorted(set([16414+1024,131102+1024,16414+1024+extra,131102+1024+extra,base.model_config.max_model_len])):
            proxy=copy.copy(base);proxy.model_config=copy.copy(base.model_config);proxy.model_config.max_model_len=length
            groups=[];device_blocks=0;host_blocks=0
            for i,g in enumerate(cfg.kv_cache_groups):
                allocation = _group_allocation(g, proxy)
                blocks = allocation['request_blocks']
                host=getattr(g,'host_resident',False)
                if host:host_blocks+=blocks
                else:device_blocks+=blocks
                groups.append({'group': i, 'layers': list(g.layer_names), 'host_resident': host, **allocation})
            raw=cfg.num_blocks/device_blocks;safe=.9*cfg.num_blocks/device_blocks
            if host_blocks:
                raw=min(raw,cfg.hisparse_host_num_blocks/host_blocks);safe=min(safe,.9*cfg.hisparse_host_num_blocks/host_blocks)
            out['lengths'][str(length)]={'device_blocks_per_request':device_blocks,'host_blocks_per_request':host_blocks,
                'concurrency_unrounded':raw,'conservative_per_dp':min(base.scheduler_config.max_num_seqs,math.floor(raw)),
                'admission_per_dp':min(base.scheduler_config.max_num_seqs,math.floor(safe)),
                'reserve_fraction':.1,'groups':groups}
        return out
