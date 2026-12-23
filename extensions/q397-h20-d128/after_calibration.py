"""One expert placement update on an isolated, already calibrated local server."""
import fcntl
import json
import os
from pathlib import Path
import sys
import urllib.request

MODEL = "q397"
PORT = 28438


def main():
    if not __debug__ or MODEL not in ("q397", "ds") or not PORT or len(sys.argv) != 2:
        raise SystemExit("Run the generated kit with Python assertions enabled and pass its RUN directory")
    ds = MODEL == "ds"
    method = "balance_h20_decode" if ds else "q397_eplb"
    worker = "d22_bal_worker.BalanceWorker" if ds else "d22c_freeze.FixedLayout"
    dp = 8 if ds else 4
    folder = Path(sys.argv[1]).resolve(strict=True)
    assert folder.stat().st_uid == os.getuid()
    assert folder.name.startswith("ds_h20_calibration_") if ds else folder.name.endswith("-bal")
    pid = int((folder / "launch.pid").read_text())
    assert pid > 1
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{PORT}/"

    def identity():
        proc = Path("/proc") / str(pid)
        assert proc.stat().st_uid == os.getuid()
        env = (proc / "environ").read_bytes().split(b"\0")
        assert f"GPU_BENCH_KV_DIR={folder}".encode() in env and f"GPU_BENCH_VLLM_PORT={PORT}".encode() in env
        assert b"VLLM_SERVER_DEV_MODE=1" in env
        assert worker in (Path(__file__).parent / "start.sh").read_text()

    def idle():
        identity()
        with client.open(url + "metrics", timeout=12) as response:
            text = response.read().decode().splitlines()
        for metric in ("num_requests_running", "num_requests_waiting"):
            rows = [s for s in text if s.startswith("vllm:" + metric + "{")]
            assert len(rows) == dp and all(float(x.split()[-1]) == 0 for x in rows), metric

    def rpc(action):
        idle()
        body = json.dumps(dict(method=method, args=[action], timeout=540)).encode()
        req = urllib.request.Request(url + "collective_rpc", data=body, headers={"Content-Type": "application/json"})
        with client.open(req, timeout=590) as response:
            assert response.status == 200
            json.load(response)

    def reports(stem):
        return [json.loads((folder / f"{stem}_{n}.json").read_bytes()) for n in range(8)]

    with (folder / "layout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not list(folder.glob("moved_*.json")) and not (folder / "move_started").exists()
        assert not list(folder.glob("layout_inspect_*.json")), "Use a fresh service if an earlier inspection failed"
        rpc("inspect")
        rows = reports("layout_inspect")
        if ds:
            assert all(x["dp"] == i and x["counts"] > 0 for i, x in enumerate(rows))
            assert len({x["mapping"] for x in rows}) == 1
        else:
            assert all(x["rank"] == i and x["models"][0]["routes"] > 0 for i, x in enumerate(rows))
            assert {x["dp"] for x in rows} == set(range(dp)) and len({x["step"] for x in rows}) == 1
        (folder / "move_started").touch(exist_ok=False)
        rpc("balance" if ds else "move")
        moved = reports("moved")
        if ds:
            assert all(x["dp"] == i and x["before_sha"] == x["after_sha"] and x["moved"] > 0
                       and x["step"] < 65536 and x["bytes_local"] > 0 for i, x in enumerate(moved))
            assert len({(x["before_sha"], x["load_sha"], x["target_sha"]) for x in moved}) == 1
        else:
            assert all(x["rank"] == i for i, x in enumerate(moved))
            for j, info in enumerate(moved[0]["models"]):
                for entry in moved:
                    m = entry["models"][j]
                    assert m["before"] == m["after"] == info["before"]
                    assert m["layout"] == info["layout"] and m["load"] == info["load"]
                assert sum(x["models"][j]["routes"] for x in rows) == info["total"]
            assert moved[0]["models"][0]["cross_card"] > 0
            rpc("review")
            for action in ("move", "review"):
                stats = reports("stats_" + action)
                assert all(x["rank"] == i and x["step"] == stats[0]["step"] < 65536 - 768
                           and x["layout"] == stats[0]["layout"] and x["recording_before"] == (action == "move")
                           and not x["recording_after"] and not x["log_balancedness"] for i, x in enumerate(stats))
        idle()
        (folder / "balance_verified.json").write_text(json.dumps(moved))
        print("EPLB verified on all eight workers. Reset the prefix cache and warm up independently.")


if __name__ == "__main__":
    main()
