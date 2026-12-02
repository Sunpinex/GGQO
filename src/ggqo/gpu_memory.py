"""用 NVIDIA 驱动计数采样本机整卡显存。"""
from __future__ import annotations

import subprocess
import threading
import time


def _read_devices() -> dict[str, dict]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "nvidia-smi 执行失败")
    devices = {}
    for line in result.stdout.splitlines():
        if line.strip():
            uuid, used, total = (field.strip() for field in line.split(","))
            devices[uuid] = {"used_mib": int(used), "total_mib": int(total)}
    if not devices:
        raise ValueError("nvidia-smi 没有报告设备显存")
    return devices


class GpuMemorySampler:
    """记录 EXPLAIN 客户端窗口内完成的显存采样。"""

    def __init__(self, interval_ms: int):
        self.interval_ms = interval_ms
        self._stop = threading.Event()
        self._thread = None
        self._baseline = {}
        self._samples = []
        self._error = None

    def __enter__(self):
        try:
            self._baseline = _read_devices()
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            self._error = str(exc)
        self._start_ns = time.monotonic_ns()
        if self._baseline:
            thread = threading.Thread(target=self._collect)
            try:
                thread.start()
            except RuntimeError as exc:
                self._error = str(exc)
            else:
                self._thread = thread
        return self

    def _collect(self):
        while not self._stop.is_set():
            start_ns = time.monotonic_ns()
            try:
                devices = _read_devices()
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
                self._error = str(exc)
                return
            end_ns = time.monotonic_ns()
            self._samples.append((start_ns, end_ns, devices))
            remaining_ns = self.interval_ms * 1_000_000 - (end_ns - start_ns)
            self._stop.wait(max(0, remaining_ns) / 1_000_000_000)

    def __exit__(self, exc_type, exc_value, traceback):
        self._end_ns = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def report(self) -> dict:
        devices = {uuid: [] for uuid in self._baseline}
        for start_ns, end_ns, readings in self._samples:
            if self._start_ns <= start_ns <= end_ns <= self._end_ns:
                for uuid, reading in readings.items():
                    devices.setdefault(uuid, []).append({
                        "offset_ms": round((end_ns - self._start_ns) / 1_000_000, 3),
                        **reading,
                    })

        summaries = []
        for uuid, samples in devices.items():
            baseline = self._baseline.get(uuid)
            peak = max((item["used_mib"] for item in samples), default=None)
            summaries.append({
                "uuid": uuid,
                "baseline": baseline,
                "sample_count": len(samples),
                "sampled_peak_used_mib": peak,
                "peak_minus_baseline_mib": (
                    peak - baseline["used_mib"] if peak is not None and baseline else None
                ),
                "samples": samples,
            })
        has_samples = any(devices.values())
        complete = has_samples and all(devices.values()) and not self._error
        return {
            "source": "nvidia-smi",
            "scope": "local_whole_gpu",
            "window": "explain_analyze_client",
            "window_ms": round((self._end_ns - self._start_ns) / 1_000_000, 3),
            "requested_interval_ms": self.interval_ms,
            "status": "observed" if complete else "partial" if has_samples else "unavailable",
            "error": self._error or (None if has_samples else "窗口内没有完成显存采样"),
            "devices": summaries,
        }
