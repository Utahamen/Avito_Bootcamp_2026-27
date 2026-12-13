"""Periodic device-wide NVIDIA counters, including during failed fits."""

import csv
import subprocess
from threading import Event, Thread
from time import monotonic


class NvidiaMonitor:
    def __init__(self, device, interval=0.25):
        self.device = device
        self.interval = interval
        self.samples = []
        self.errors = 0
        self.stopped = Event()
        self.start_time = monotonic()
        self.thread = Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stopped.is_set():
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "-i",
                        self.device,
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).stdout
                memory, utilization = map(int, next(csv.reader(out.splitlines())))
                self.samples.append((round(monotonic() - self.start_time, 3), memory, utilization))
            except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
                self.errors += 1
            self.stopped.wait(self.interval)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopped.set()
        self.thread.join()
        return {
            "samples": len(self.samples),
            "poll_errors": self.errors,
            "interval_s": self.interval,
            "initial_vram_mib": self.samples[0][1] if self.samples else None,
            "peak_vram_mib": max((row[1] for row in self.samples), default=None),
            "peak_utilization_percent": max((row[2] for row in self.samples), default=None),
            "mean_utilization_percent": (
                sum(row[2] for row in self.samples) / len(self.samples) if self.samples else None
            ),
            "series_seconds_vram_mib_utilization": self.samples,
        }
