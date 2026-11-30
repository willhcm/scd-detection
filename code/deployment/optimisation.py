from collections import deque
from concurrent.futures import ThreadPoolExecutor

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