import gc
import hashlib
import json
import random
import sys
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

app = FastAPI()

# Fault state (off by default)
state_lock = threading.Lock()
active_fault: str | None = None
fault_params: dict = {}
error_rate: float = 0.0
error_ramp_sec: float = 0.0
fault_start_mono: float = 0.0
leaked_chunks: list[bytearray] = []
fault_stop_event = threading.Event()
fault_threads: list[threading.Thread] = []


def stop_all_faults() -> None:
    global active_fault, fault_params, error_rate, error_ramp_sec, fault_start_mono
    fault_stop_event.set()
    for t in fault_threads:
        t.join(timeout=1.0)
    fault_threads.clear()
    leaked_chunks.clear()
    gc.collect()
    error_rate = 0.0
    error_ramp_sec = 0.0
    fault_start_mono = 0.0
    active_fault = None
    fault_params = {}


def memory_leak_worker(mb_per_sec: float, stop_event: threading.Event) -> None:
    bytes_per_tick = max(1024, int((mb_per_sec * 1024 * 1024) / 2))
    while not stop_event.is_set():
        # Allocate and fill to commit real physical memory (working set)
        leaked_chunks.append(bytearray(b"\x01") * bytes_per_tick)
        stop_event.wait(0.5)


def cpu_loop_worker(
    worker_index: int,
    num_threads: int,
    ramp_sec: float,
    start_mono: float,
    stop_event: threading.Event,
) -> None:
    x = 123456789
    slice_sec = 0.1
    while not stop_event.is_set():
        elapsed = time.monotonic() - start_mono
        frac = min(1.0, max(0.0, elapsed / ramp_sec)) if ramp_sec > 0 else 1.0
        duty = max(0.0, min(1.0, num_threads * frac - worker_index))
        busy_sec = slice_sec * duty
        idle_sec = slice_sec - busy_sec
        if busy_sec > 0:
            end_busy = time.monotonic() + busy_sec
            while time.monotonic() < end_busy and not stop_event.is_set():
                for _ in range(5000):
                    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        if idle_sec > 0:
            stop_event.wait(idle_sec)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "route": request.url.path,
        "status_code": response.status_code,
        "latency_ms": latency_ms,
    }
    sys.stdout.write(json.dumps(log_entry) + "\n")
    sys.stdout.flush()
    return response


@app.get("/health")
async def health():
    return {"status": "ok", "service": "app-python"}


@app.get("/work")
def work():
    if active_fault == "error_spike":
        elapsed = time.monotonic() - fault_start_mono
        frac = min(1.0, max(0.0, elapsed / error_ramp_sec)) if error_ramp_sec > 0 else 1.0
        if random.random() < (error_rate * frac):
            return JSONResponse(status_code=500, content={"error": "injected_error", "service": "app-python"})

    # Small temporary memory allocation (256 KB), freed after request
    temp_buf = bytearray(256 * 1024)
    temp_buf[0] = 1
    digest = b"seed"
    for _ in range(300):
        digest = hashlib.sha256(digest).digest()
    bytes_allocated = len(temp_buf)
    del temp_buf

    return {
        "status": "ok",
        "service": "app-python",
        "work_hash": digest.hex()[:12],
        "temp_bytes": bytes_allocated,
    }


@app.post("/fault/memory-leak")
def fault_memory_leak(mb_per_sec: float = Query(default=5.0)):
    global active_fault, fault_params
    if mb_per_sec <= 0:
        raise HTTPException(status_code=400, detail="mb_per_sec must be > 0")
    with state_lock:
        stop_all_faults()
        fault_stop_event.clear()
        active_fault = "memory_leak"
        fault_params = {"mb_per_sec": mb_per_sec}
        t = threading.Thread(target=memory_leak_worker, args=(mb_per_sec, fault_stop_event), daemon=True)
        fault_threads.append(t)
        t.start()
        return {"active_fault": active_fault, "params": fault_params}


@app.post("/fault/cpu-loop")
def fault_cpu_loop(intensity: float = Query(default=1.0), ramp_sec: float = Query(default=0.0)):
    global active_fault, fault_params, fault_start_mono
    if intensity <= 0:
        raise HTTPException(status_code=400, detail="intensity must be > 0")
    if ramp_sec < 0:
        raise HTTPException(status_code=400, detail="ramp_sec must be >= 0")
    with state_lock:
        stop_all_faults()
        fault_stop_event.clear()
        fault_start_mono = time.monotonic()
        active_fault = "cpu_loop"
        fault_params = {"intensity": intensity, "ramp_sec": ramp_sec}
        num_threads = max(1, min(16, int(round(intensity * 2))))
        for idx in range(num_threads):
            t = threading.Thread(
                target=cpu_loop_worker,
                args=(idx, num_threads, ramp_sec, fault_start_mono, fault_stop_event),
                daemon=True,
            )
            fault_threads.append(t)
            t.start()
        return {"active_fault": active_fault, "params": fault_params}


@app.post("/fault/error-spike")
def fault_error_spike(rate: float = Query(default=0.7), ramp_sec: float = Query(default=0.0)):
    global active_fault, fault_params, error_rate, error_ramp_sec, fault_start_mono
    if rate < 0.0 or rate > 1.0:
        raise HTTPException(status_code=400, detail="rate must be between 0.0 and 1.0")
    if ramp_sec < 0:
        raise HTTPException(status_code=400, detail="ramp_sec must be >= 0")
    with state_lock:
        stop_all_faults()
        fault_start_mono = time.monotonic()
        active_fault = "error_spike"
        error_rate = rate
        error_ramp_sec = ramp_sec
        fault_params = {"rate": rate, "ramp_sec": ramp_sec}
        return {"active_fault": active_fault, "params": fault_params}


@app.post("/fault/stop")
async def fault_stop():
    with state_lock:
        stop_all_faults()
        return {"active_fault": None, "params": {}}


@app.get("/fault/status")
async def fault_status():
    return {"active_fault": active_fault, "params": fault_params}
