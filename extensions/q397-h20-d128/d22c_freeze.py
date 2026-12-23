import json
from pathlib import Path
from d22b_balance import QwenBalance, digest


class FixedLayout(QwenBalance):
    def q397_eplb(self, action):
        import os
        from vllm.distributed.parallel_state import get_ep_group
        if action == 'inspect':
            return QwenBalance.q397_eplb(self, action)
        assert action in ('move','review')
        folder=Path(os.environ['GPU_BENCH_KV_DIR'])
        assert folder.parent==Path('/work/results') and folder.name.endswith('-bal')
        state=self.model_runner.eplb_state
        assert state is self.model_runner.eplb.state
        cfg=self.model_runner.eplb.parallel_config.eplb_config
        assert cfg.step_interval==65536 and cfg.window_size==768
        assert cfg.log_balancedness is (action=='move')
        rank=get_ep_group().device_group.rank()
        record=folder/f'stats_{action}_{rank}.json'
        assert not record.exists()
        before=bool(state.should_record_tensor.item())
        if action=='move':
            assert before
            report=QwenBalance.q397_eplb(self,'move')
            cfg.log_balancedness=False
            state._update_layer_should_record(log_stats=False)
        else:
            report=json.loads((folder/f'moved_{rank}.json').read_bytes())
            assert not before
        assert not state._should_record_current_step(log_stats=False)
        assert not bool(state.should_record_tensor.item())
        models=sorted(state.model_states.values(),key=lambda m:m.model.num_moe_layers,reverse=True)
        layout=[digest(m.physical_to_logical_map.long().cpu()) for m in models]
        assert len(layout)==2 and layout==[x['layout'] for x in report['models']]
        obj=dict(action=action,rank=rank,step=state.expert_rearrangement_step,layout=layout,
                 recording_before=before,recording_after=False,log_balancedness=cfg.log_balancedness)
        record.write_text(json.dumps(obj))
        return report if action=='move' else obj
