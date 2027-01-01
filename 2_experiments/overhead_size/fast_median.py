"""R's encoding with a faster median. Same numbers as main/agent.py; only np.median (slow on 5 values) is replaced.
Usage:  with fast_median(): ...   (main/agent.py is not edited)"""
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
import agent as A                                          # noqa: E402


def median(x):
    s = sorted(x.tolist())
    k = len(s) // 2
    return s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2


class _Numpy:
    """numpy for agent.py, with `median` replaced."""
    def __init__(self, real):
        self._real = real
        self.median = median

    def __getattr__(self, k):
        return getattr(self._real, k)


@contextlib.contextmanager
def fast_median():
    real = A.np
    A.np = _Numpy(real)
    try:
        yield
    finally:
        A.np = real
