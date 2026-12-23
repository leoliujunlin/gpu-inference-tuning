"""Read-only per-worker physical KV evidence; never changes scheduling or tensors."""
class KVObserver:
    def init_worker_extension(self):
        import json,os,threading,time,urllib.request
        from pathlib import Path
        rank=self.vllm_config.parallel_config.data_parallel_rank
        tp=getattr(self,'rank',0)
        directory=Path(os.environ['KV_GROUP_OBSERVER_DIR'])
        def capture():
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            last='not ready'
            for _ in range(1800):
                try:
                    with opener.open('http://127.0.0.1:18158/health',timeout=1) as response:
                        assert response.status==200
                    result=self.inspect_kv_group_capacity()
                    target=directory/f'kv_group_capacity_rank{rank}_tp{tp}.json'
                    target.write_text(json.dumps(result,indent=2));return
                except Exception as ex:last=repr(ex)
                time.sleep(1)
            (directory/f'kv_group_capacity_rank{rank}_tp{tp}.error.txt').write_text(last)
        threading.Thread(target=capture,daemon=True,name='readonly-kv-evidence').start()

    def inspect_kv_group_capacity(self):
        import math
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
        cfg=self.model_runner.kv_cache_config
        base=self.vllm_config
        groups=[]
        for i,g in enumerate(cfg.kv_cache_groups):
            spec=g.kv_cache_spec
            page=spec.page_size_bytes
            size=spec.max_memory_usage_bytes(base)
            groups.append(dict(group=i,type=type(spec).__name__,spec=repr(spec),
                layers=list(g.layer_names),page_size_bytes=page,request_bytes=size,
                request_blocks=math.ceil(size/page),host_resident=getattr(g,'host_resident',False)))
        device=sum(g['request_blocks'] for g in groups if not g['host_resident'])
        host=sum(g['request_blocks'] for g in groups if g['host_resident'])
        limits=[math.floor(cfg.num_blocks/device)]
        if host:
            assert cfg.hisparse_host_num_blocks is not None
            limits.append(math.floor(cfg.hisparse_host_num_blocks/host))
        # Worst complete request at configured max length, including the model's
        # actual group-specific state rules; startup bound is additionally enforced.
        return dict(dp_rank=base.parallel_config.data_parallel_rank,tp_rank=getattr(self,'rank',0),
            configured_max_model_len=base.model_config.max_model_len,
            max_num_seqs=base.scheduler_config.max_num_seqs,num_blocks=cfg.num_blocks,
            cache_config=str(base.cache_config),
            prefix_match_unit=base.cache_config.prefix_match_unit,
            host_num_blocks=getattr(cfg,'hisparse_host_num_blocks',None),
            lookahead_tokens=base.speculative_config.num_speculative_tokens if base.speculative_config else 0,
            reported_capacity=get_kv_cache_capacity(base,cfg),groups=groups,
            complete_request_device_blocks=device,
            complete_request_host_blocks=host,physical_integer_admission=min(limits),
            capture_stage='post_ready_before_formal_requests')
