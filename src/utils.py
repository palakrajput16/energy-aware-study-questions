"""Helper functions: answer parsing, correctness checks, GPU energy meter."""
import re
import time


# ----------------------------- answer parsing -------------------------------
def _to_float(s):
    s = str(s).replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_gsm(reply):
    """Return the final numeric answer in a GSM8K-style reply, or None."""
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", reply)
    if m:
        return _to_float(m.group(1))
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply)
    if not nums:
        return None
    return _to_float(nums[-1])


def parse_mcq(reply):
    """Return the first standalone option letter A-E in a reply, or ''."""
    m = re.search(r"\b([A-E])\b", reply.strip())
    return m.group(1) if m else ""


def is_correct(dataset, reply, gold):
    """Return (1 or 0, parsed prediction as text)."""
    if dataset == "gsm8k":
        p = parse_gsm(reply)
        g = _to_float(gold)
        ok = p is not None and g is not None and abs(p - g) < 1e-6
        return int(ok), ("" if p is None else str(p))
    p = parse_mcq(reply)
    return int(p == gold), p


# ----------------------------- energy meter ---------------------------------
class EnergyMeter:
    """
    Measures energy of a code block.
    Preferred: the GPU's own cumulative energy counter (NVML), read before and
    after each call. This covers the GPU only, not CPU, RAM or cooling.
    Fallback: elapsed time x an assumed power (crude, flagged in the output).
    """

    def __init__(self, assumed_power_w=70.0):
        self.assumed_power_w = assumed_power_w
        self.method = "time_x_assumed_power"
        self._nv = None
        self._h = None
        self._e0 = 0.0
        self._t0 = 0.0
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # raises if unsupported
            self._nv, self._h = pynvml, h
            self.method = "nvml_gpu_counter"
        except Exception:
            pass

    def _sync(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    def _read(self):
        # NVML reports millijoules since the driver was loaded
        return self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h) / 1000.0

    def start(self):
        self._sync()
        if self._h is not None:
            self._e0 = self._read()
        self._t0 = time.perf_counter()

    def stop(self):
        self._sync()
        seconds = time.perf_counter() - self._t0
        if self._h is not None:
            joules = self._read() - self._e0
        else:
            joules = seconds * self.assumed_power_w
        return joules, seconds

    def idle_power_w(self, seconds=10):
        """Average power while the GPU is doing nothing (watts).
        Returns 0.0 when no energy counter is available (net energy then equals gross)."""
        if self._h is None:
            return 0.0
        self.start()
        time.sleep(seconds)
        joules, secs = self.stop()
        return joules / secs
