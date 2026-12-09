"""Find the first block at or after a UTC time through condenser_api.get_block_header (binary search).

Usage:
  python src/find_block_by_time.py --time 2019-08-27T15:00:00      # HF21 activation (STEEM_HARDFORK_0_21_TIME)
Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.request


def rpc(node, method, params, timeout=30):
    req = urllib.request.Request(node, data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                                                         "params": params}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["result"]


def block_time(node, n):
    return dt.datetime.fromisoformat(rpc(node, "condenser_api.get_block_header", [n])["timestamp"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True, help="UTC, e.g. 2019-08-27T15:00:00")
    ap.add_argument("--node", default="https://api.hive.blog")
    ap.add_argument("--lo", type=int, default=30_000_000)
    ap.add_argument("--hi", type=int, default=40_000_000)
    a = ap.parse_args()
    t = dt.datetime.fromisoformat(a.time)
    lo, hi = a.lo, a.hi
    while lo < hi:
        mid = (lo + hi) // 2
        if block_time(a.node, mid) < t:
            lo = mid + 1
        else:
            hi = mid
    print(f"first block at or after {t} UTC: {lo} (timestamp {block_time(a.node, lo)}; "
          f"previous block {block_time(a.node, lo - 1)})")


if __name__ == "__main__":
    main()
