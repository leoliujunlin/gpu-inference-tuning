"""One post-ready CPU snapshot of selected P kernels; no tensor operations."""
class KernelBackendObserver:
    def init_worker_extension(self):
        import json,os,threading,time,urllib.request
        from pathlib import Path
        directory=Path(os.environ['KERNEL_OBSERVER_DIR'])
        rank=self.vllm_config.parallel_config.data_parallel_rank
        def capture():
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            last='health not ready'
            deadline=time.time()+1800
            while time.time()<deadline:
                try:
                    with opener.open('http://127.0.0.1:'+os.environ.get('KERNEL_OBSERVER_PORT','18133')+'/health',timeout=1) as response:
                        if response.status!=200:continue
                    snapshot=self.inspect_kernel_backends()
                    target=directory/f'kernel_backends_rank{rank}.json'
                    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(snapshot,indent=2));tmp.replace(target)
                    return
                except Exception as error:last=str(error)
                time.sleep(.5)
            (directory/f'kernel_backends_rank{rank}.error.txt').write_text(last)
        threading.Thread(target=capture,name='kernel-backends-once',daemon=True).start()

    def inspect_kernel_backends(self):
        import json,os,sys
        from enum import Enum
        def typename(value):
            cls=value if isinstance(value,type) else type(value)
            return cls.__module__+'.'+cls.__qualname__
        model=self.model_runner.get_model()
        groups={}
        for name,module in model.named_modules():
            method=getattr(module,'quant_method',None)
            if method is None:continue
            item={'quant_method':typename(method)}
            for attr in ('fp8_linear','kernel','moe_kernel','experts_cls','mxfp4_backend','fp8_backend','use_deep_gemm'):
                value=getattr(method,attr,None)
                if value is None:continue
                item[attr]=value.value if isinstance(value,Enum) else (value if isinstance(value,(str,int,float,bool)) else typename(value))
                if attr=='moe_kernel':
                    for child in ('fused_experts','experts','prepare_finalize','prepare_and_finalize'):
                        obj=getattr(value,child,None)
                        if obj is not None:item['moe_kernel.'+child]=typename(obj)
            # This checkpoint's [32,32]/ue8m0 MXFP8 linears are routed to
            # ModelOptLinearMethod.kernel rather than Fp8LinearMethod.fp8_linear.
            if item['quant_method'].endswith('.ModelOptLinearMethod') and 'kernel' in item:
                item['fp8_linear']=item['kernel']
            key=json.dumps(item,sort_keys=True)
            entry=groups.setdefault(key,dict(selection=item,count=0,example_modules=[]))
            entry['count']+=1
            if len(entry['example_modules'])<3:entry['example_modules'].append(name)
        assert groups,'No quantized modules observed'
        helper=getattr(sys.modules.get('vllm.utils.deep_gemm'),'is_deep_gemm_supported',None)
        dispatch={'deep_gemm_supported':bool(helper()) if helper is not None else None,
                  'v41_mhc_dispatch_module_loaded':'vllm.models.deepseek_v41.nvidia.ops.mhc' in sys.modules,
                  'basis':'CPU predicate and loaded module; not a GPU operator trace'}
        return {'kind':'kernel_backends_v1','capture_stage':'post_ready_before_formal_requests',
                'dp_rank':self.vllm_config.parallel_config.data_parallel_rank,
                'model_class':typename(model),'groups':list(groups.values()),'dispatch_capability':dispatch,
                'environment':{k:os.environ.get(k) for k in ('VLLM_USE_DEEP_GEMM','VLLM_MOE_USE_DEEP_GEMM')},
                'tensor_operations_performed':False}
