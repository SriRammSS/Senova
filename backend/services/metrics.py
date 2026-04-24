"""
In-memory metrics for SeenSense-v3.
Tracks Florence-2 performance, fallback rates, and latency.
Exposed via GET /api/metrics.
"""
import threading
import time

_lock = threading.Lock()

_data: dict = {
    "florence_calls": 0,
    "florence_success": 0,
    "yolo_fallback_triggered": 0,
    "frames_skipped_queue_full": 0,
    "dark_frame_skipped": 0,
    "detection_latency_ms_total": 0.0,
    "detection_count": 0,
    "vocab_injections": 0,
    "query_count": 0,
    "start_time": 0.0,
}


def init():
    with _lock:
        _data["start_time"] = time.time()


def increment(key: str, value: float = 1.0):
    with _lock:
        if key in _data:
            _data[key] += value


def record_latency(latency_ms: float):
    with _lock:
        _data["detection_latency_ms_total"] += latency_ms
        _data["detection_count"] += 1


def get_all() -> dict:
    with _lock:
        d = dict(_data)

    elapsed = time.time() - d.pop("start_time", time.time())
    d["uptime_seconds"] = round(elapsed, 1)

    calls = d.get("florence_calls", 0)
    count = d.get("detection_count", 0)

    d["florence_success_rate"] = (
        round(d["florence_success"] / calls, 3) if calls > 0 else None
    )
    d["yolo_fallback_rate"] = (
        round(d["yolo_fallback_triggered"] / calls, 3) if calls > 0 else None
    )
    d["avg_detection_latency_ms"] = (
        round(d["detection_latency_ms_total"] / count, 1) if count > 0 else None
    )
    return d


def reset():
    with _lock:
        for key in _data:
            if key == "start_time":
                _data[key] = time.time()
            elif isinstance(_data[key], float):
                _data[key] = 0.0
            else:
                _data[key] = 0
