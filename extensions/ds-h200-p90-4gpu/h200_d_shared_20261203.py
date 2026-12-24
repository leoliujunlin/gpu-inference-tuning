from pathlib import Path


def mmap_id(ptr):
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(None,5)
        lo,hi = (int(x,16) for x in parts[0].split("-"))
        if lo <= ptr < hi:
            return dict(device=parts[3], inode=int(parts[4]), path=parts[5] if len(parts)>5 else "")
    raise ValueError("Shared CPU table was not found in the worker memory map")


def actual_tables(worker):
    rows = []
    model = worker.model_runner.get_model()
    for name, table in model.named_modules():
        if not all(hasattr(table,k) for k in ("dp_shared_memory", "dp_size")):
            continue
        storage = getattr(table,"_shared_memory",None)
        shape = list(table.weight.shape)
        rows.append(dict(module=name, cpu_offload=table.cpu_offload, actual_dp_size=table.dp_size,
                         actual_tp_size=table.tp_size, shared=table.dp_shared_memory,
                         storage=type(storage).__name__, device=table.weight.device.type,
                         storage_device=storage.weight.device.type if storage is not None else None,
                         shape=shape, mmap=mmap_id(storage.weight.data_ptr()) if storage is not None else None))
    return rows
