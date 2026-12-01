from collections import deque
from concurrent.futures import ThreadPoolExecutor
import logging
from contextlib import contextmanager
log = logging.getLogger(__name__)

def prefetch(fn, items, workers=3):
    it = iter(items)
    q = deque()
    with ThreadPoolExecutor(workers) as ex:
        for x in it:
            q.append((x, ex.submit(fn, x)))
            if len(q) >= workers:
                break
        while q:
            x, f = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(fn, nxt)))
            yield x, f.result()

import time


def rss_split():
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("RssAnon", "RssFile", "RssShmem")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) // 1024   # MiB
    return out


@contextmanager
def stage(name):
    t = time.perf_counter()
    try:
        yield
    finally:
        m = rss_split()
        log.info(f"{name}: {time.perf_counter() - t:.0f}s | "
                 f"anon {m.get('RssAnon', 0)} MiB, file {m.get('RssFile', 0)} MiB, "
                 f"shmem {m.get('RssShmem', 0)} MiB")