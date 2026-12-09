"""Monthly series of the vote market (first stage of the HF21 comparison, hypothesis H0).

Per month, from the SteemOps transfer, vote and comment archives:
  bid_bots          recipients of >= 20 transfers with a post link in the memo (same rule as build_mi_events.py)
  payments          transfers with a post link to those bid bots          <- primary outcome of H0
  buyers            distinct senders of those payments
  paid_sbd, paid_steem   amounts of those payments
  link_share        share of all transfers that carry a post link
  posts_bought      distinct posts named in payments to bid bots
  root_posts        root posts published in the month; bought_share = posts_bought / root_posts
  downvotes         votes with negative weight; downvotes_bought: of them, on posts bought that month

Then the H0 rule of the preregistration: relative change of the mean monthly payments
Post vs Pre-1 and Pre-1 vs Pre-2 (windows given by --pre2, --pre1, --post).

Usage (from the data folder):
  python src/market_series.py --months 36 37 38 39 40 41 42 43 44 45 --out market_series.csv
Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_mi_events import BID_MEMOS, RE_POST, amount, archive, zlines  # noqa: E402


def month_stats(root, m):
    url_to = collections.Counter()
    pay = []                                      # (to, frm, author, permlink, value, currency)
    n_tr = n_link = 0
    for line in zlines(archive(root, "transfer", m)):
        f = line.split(",", 4)
        if len(f) != 5 or not f[0].isdigit():
            continue
        n_tr += 1
        if "/@" in f[4]:
            mm = RE_POST.search(f[4])
            if mm:
                n_link += 1
                url_to[f[2]] += 1
                v, cur = amount(f[3])
                pay.append((f[2], f[1], mm.group(1), mm.group(2), v, cur))
    bots = {x for x, c in url_to.items() if c >= BID_MEMOS}
    pay = [p for p in pay if p[0] in bots]
    bought = {(p[2], p[3]) for p in pay}
    roots = 0
    cp = archive(root, "comment", m)
    if cp:
        seen = set()
        for line in zlines(cp):
            f = line.split(",")
            if len(f) == 5 and f[0].isdigit() and f[1] == "" and (f[3], f[4]) not in seen:
                seen.add((f[3], f[4]))
                roots += 1
    dv = dvb = 0
    vp = archive(root, "vote", m)
    if vp:
        for line in zlines(vp):
            f = line.split(",")
            if len(f) != 5 or not f[0].isdigit():
                continue
            try:
                w = int(f[4])
            except ValueError:
                continue
            if w < 0:
                dv += 1
                dvb += (f[2], f[3]) in bought
    return dict(month=m, bid_bots=len(bots), payments=len(pay), buyers=len({p[1] for p in pay}),
                paid_sbd=round(sum(p[4] for p in pay if p[5] == "SBD"), 3),
                paid_steem=round(sum(p[4] for p in pay if p[5] == "STEEM"), 3),
                transfers=n_tr, link_share=round(n_link / max(n_tr, 1), 4), posts_bought=len(bought),
                root_posts=roots, bought_share=round(len(bought) / max(roots, 1), 4),
                downvotes=dv, downvotes_bought=dvb)


def h0(rows, pre2, pre1, post, threshold=0.30):
    mean = lambda ms: sum(r["payments"] for r in rows if r["month"] in ms) / max(1, sum(r["month"] in ms for r in rows))
    p2, p1, po = mean(pre2), mean(pre1), mean(post)
    ch_post = po / p1 - 1 if p1 else float("nan")
    ch_pre = p1 / p2 - 1 if p2 else float("nan")
    ok = ch_post <= -threshold and ch_post < ch_pre
    return p2, p1, po, ch_pre, ch_post, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--months", type=int, nargs="+", default=list(range(36, 46)))
    ap.add_argument("--pre2", type=int, nargs="+", default=[36, 37, 38])
    ap.add_argument("--pre1", type=int, nargs="+", default=[39, 40, 41])
    ap.add_argument("--post", type=int, nargs="+", default=[43, 44, 45])
    ap.add_argument("--threshold", type=float, default=0.30, help="H0: relative fall of payments Post vs Pre-1")
    ap.add_argument("--out", default="market_series.csv")
    a = ap.parse_args()
    rows = []
    for m in a.months:
        if not archive(a.data_root, "transfer", m):
            print(f"month {m}: no transfer archive, skipped")
            continue
        r = month_stats(a.data_root, m)
        rows.append(r)
        print(", ".join(f"{k} {v}" for k, v in r.items()), flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p2, p1, po, ch_pre, ch_post, ok = h0(rows, a.pre2, a.pre1, a.post, a.threshold)
    print(f"--- H0: mean monthly payments to bid bots: Pre-2 {p2:.0f}, Pre-1 {p1:.0f}, Post {po:.0f}; "
          f"change Pre-1 vs Pre-2 {ch_pre:+.1%}, Post vs Pre-1 {ch_post:+.1%}; "
          f"rule (fall >= {a.threshold:.0%} and larger than the drift): {'PASSED' if ok else 'NOT PASSED'}")


if __name__ == "__main__":
    main()
