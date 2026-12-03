from threading import Event, Thread

import psutil


class ResourceMonitor:
    """Measure system-wide CPU and RAM during a single inference call."""

    def __init__(self, interval: float = 0.1):
        if interval <= 0:
            raise ValueError("Sampling interval must be positive.")
        self.interval = interval
        self.metrics = {}

    @staticmethod
    def _used_ram():
        memory = psutil.virtual_memory()
        return memory.total - memory.available

    def _sample(self):
        while not self._stop.wait(self.interval):
            self._peak_ram = max(self._peak_ram, self._used_ram())

    def __enter__(self):
        self.metrics = {}
        self._stop = Event()
        self._baseline_ram = self._used_ram()
        self._peak_ram = self._baseline_ram
        psutil.cpu_percent(interval=None)  # Establish CPU baseline.

        self._thread = Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        cpu_percent = psutil.cpu_percent(interval=None)
        self._stop.set()
        self._thread.join()
        self._peak_ram = max(self._peak_ram, self._used_ram())

        mib = 1024 ** 2
        self.metrics = {
            "average_cpu_percent": round(cpu_percent, 2),
            "baseline_ram_mib": round(self._baseline_ram / mib, 2),
            "peak_ram_mib": round(self._peak_ram / mib, 2),
            "peak_ram_increase_mib": round(
                (self._peak_ram - self._baseline_ram) / mib, 2
            ),
        }
        return False  # Do not suppress inference exceptions.
