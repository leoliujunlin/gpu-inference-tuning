import json, os, time
from pathlib import Path
import hashlib, math


CHUNK = 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(CHUNK), b""):
            h.update(part)
    return h.hexdigest()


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


class SharedEngramObserver:
    def init_worker_extension(self):
        from kv_capacity_observer import KVCapacityObserver
        import threading
        import urllib.request
        rank = self.vllm_config.parallel_config.data_parallel_rank
        folder = Path(os.environ["KV_GROUP_OBSERVER_DIR"])
        def record():
            deadline = time.monotonic()+1800
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while time.monotonic()<deadline:
                try:
                    port = int(os.environ.get("KV_GROUP_OBSERVER_PORT", "18133"))
                    with opener.open(f"http://127.0.0.1:{port}/health",timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                return
            try:
                import inspect
                from vllm.models.deepseek_v41.common import engram
                tables = actual_tables(self)
                # Bind the runtime flags and actual storage to the loaded implementation.
                code = dict(hash_gather=inspect.getsource(engram.gather_engram_hashes),
                            sharded_batch=inspect.getsource(engram.EngramBatch.create),
                            ready_rows=inspect.getsource(engram.Engram._ready_rows))
                modules = self.model_runner.get_model().named_modules()
                hopper = {}
                for name, module in modules:
                    cls = type(module)
                    if ".specialized_decode.hopper." in cls.__module__:
                        hopper[name] = cls.__name__
                records = {f"engram_rank{rank}.json":dict(rank=rank, tables=tables,
                                module_sha256=digest(Path(engram.__file__)), paths=code, hopper=hopper),
                           f"kv_group_capacity_rank{rank}.json":dict(KVCapacityObserver.inspect_kv_group_capacity(self),
                                                                    capture_stage="post_ready_before_formal_requests")}
                for filename, row in records.items():
                    path = folder / filename
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(row,indent=2))
                    tmp.replace(path)
            except Exception as error:
                (folder / f"engram_rank{rank}.error.txt").write_text(repr(error))
        threading.Thread(target=record,daemon=True,name="shared-engram-kv-proof").start()
