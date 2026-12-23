from h200_d_shared_20261203 import actual_tables
from kernel_backend_observer import KernelBackendObserver


def gpu_engram_tables(worker):
    modules = dict(worker.model_runner.get_model().named_modules())
    tables = actual_tables(worker)
    for table in tables:
        module = modules[table["module"]]
        pointers = getattr(module, "peer_ptrs", None)
        table.update(peer_rows=module.peer_rows, row_start=module.weight.engram_vocab_start,
                     lookup_end=module.vocab_end_idx, peer_pointer_count=0 if pointers is None else pointers.numel())
    return tables


class GPUResidentWorker(KernelBackendObserver):
    def inspect_kernel_backends(self):
        record = KernelBackendObserver.inspect_kernel_backends(self)
        record["engram_tables"] = gpu_engram_tables(self)
        return record
