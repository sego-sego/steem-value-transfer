"""Hypothesis H1 of the preregistration: is the I->M effect larger after the reform than before?

Two author-week panels (built by build_panel_4b.py on two windows) are stacked as in fit_model_c.py;
the stacks of both windows are fitted jointly with every coefficient (event-time indicators, ln F,
ln P) interacted with the window label of the stack. Stack-author and stack-week effects absorb all
level differences between the windows. The statistic is the difference Post - Pre of the mean lambda
over lags 0..6, each relative to its pre-shock mean. Null distribution: the window labels are
permuted among stacks (the data of each stack are kept), which is valid under equal effects.
The observed statistic is averaged over --control-seeds draws of the clean controls.

Usage:
  python src/perm_window_diff.py --pre panel_pre1 --post panel_post --n-perm 1000 --controls 5000 --control-seeds 5
  python src/perm_window_diff.py --selftest
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_model_c as fc          # noqa: E402
from cpois import cpois           # noqa: E402

LMIN, LMAX = -4, 6


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def load(panel_dir):
    weeks = pd.read_csv(os.path.join(panel_dir, "panel_weeks.csv"))
    posts = quiet(fc.drop_reblogged, pd.read_csv(os.path.join(panel_dir, "panel_posts.csv")), panel_dir)
    return weeks, posts


def stacks(pre, post, controls, seed, lmin, lmax):
    out = []
    for lab, (weeks, posts) in ((0, pre), (1, post)):
        d, nc, nt = quiet(fc.stack, weeks, posts, lmin, lmax, controls, seed)
        d = d.copy()
        d["stack"] = f"{lab}:" + d["stack"].astype(str)
        d["win"] = lab
        out.append(d)
    return pd.concat(out, ignore_index=True)


def design(d, lab, lmin, lmax):
    """Regressors with window-specific coefficients; lab: window label per row (0 = pre, 1 = post)."""
    rels = [l for l in range(lmin, lmax + 1) if l != -1]
    base, inter = [], []
    for l in rels:
        x = ((d["treated"].values == 1) & (d["rel"].values == l)).astype(float)
        base.append(x)
        inter.append(x * lab)
    lf = np.log1p(d["F"].astype(float).values)
    lp = np.log1p(d["P"].astype(float).values)
    X = np.column_stack(base + inter + [lf, lf * lab, lp, lp * lab])
    return X, rels


def diff_stat(d, lab, outcome, lmin, lmax):
    X, rels = design(d, lab, lmin, lmax)
    unit = (d["stack"] + ":" + d["author"]).values
    sw = (d["stack"] + ":" + d["week"].astype(str)).values
    r = cpois(d[outcome].astype(float).values, X, unit, [sw], cluster=d["author"].values)
    b, V = r["beta"], r["vcov"]
    nl = len(rels)
    pre = [i for i, l in enumerate(rels) if l < -1]
    post = [i for i, l in enumerate(rels) if l >= 0]

    def mean_contrast(off):
        c = np.zeros(len(b))
        c[[off + i for i in pre]] = -1 / (len(pre) + 1)
        c[[off + i for i in post]] += 1 / len(post)
        return c

    c_pre, c_diff = mean_contrast(0), mean_contrast(nl)
    c_post = c_pre + c_diff
    val = lambda c: (float(c @ b), float(np.sqrt(c @ V @ c)))
    return dict(pre=val(c_pre), post=val(c_post), diff=val(c_diff))


def run(pre_dirs, post_dirs, outcome="r_org", n_perm=1000, controls=5000, control_seeds=5, seed=20261104,
        lmin=LMIN, lmax=LMAX, verbose=True):
    pre, post = load(pre_dirs), load(post_dirs)
    obs, ds = [], []
    for j in range(control_seeds):
        d = stacks(pre, post, controls, 1 + j, lmin, lmax)
        ds.append(d)
        obs.append(diff_stat(d, d["win"].values, outcome, lmin, lmax))
    o = {k: (float(np.mean([x[k][0] for x in obs])), float(np.mean([x[k][1] for x in obs]))) for k in obs[0]}
    if verbose:
        print(f"mean lambda (lags 0..{lmax}, rel. to pre-shock mean), average of {control_seeds} control draws:")
        print(f"    Pre {o['pre'][0]:+.3f} ± {o['pre'][1]:.3f};  Post {o['post'][0]:+.3f} ± {o['post'][1]:.3f};  "
              f"difference Post - Pre {o['diff'][0]:+.3f} ± {o['diff'][1]:.3f} (analytic)")
    rnd = np.random.default_rng(seed)
    perm = []
    for i in range(n_perm):
        d = ds[i % control_seeds]
        st = d["stack"].unique()
        nlab = d.groupby("stack")["win"].first().reindex(st).values
        newlab = dict(zip(st, rnd.permutation(nlab)))
        lab = d["stack"].map(newlab).values
        perm.append(diff_stat(d, lab, outcome, lmin, lmax)["diff"][0])
        if verbose:
            print(f"\r  window-label permutation {i + 1}/{n_perm}", end="", flush=True)
    pm = np.array(perm)
    p_one = float((1 + np.sum(pm >= o["diff"][0])) / (1 + n_perm))
    if verbose:
        print(f"\n=== H1: difference Post - Pre {o['diff'][0]:+.3f}; permutation mean {pm.mean():+.3f}, "
              f"95% band [{np.percentile(pm, 2.5):+.3f}, {np.percentile(pm, 97.5):+.3f}]; "
              f"one-sided p = {p_one:.3f} ({n_perm} permutations)")
    return dict(obs=o, perm=pm, p=p_one)


def selftest(n_perm=40, seeds=(21, 22)):
    """Pre = synthetic case 'zero', Post = case 'lambda' (true difference 0.114), and Pre = Post = 'zero'."""
    import subprocess
    import tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    synth = os.path.join(here, "..", "validation", "synth_twolayer.py")

    def panel(case, seed):
        tmp = tempfile.mkdtemp(prefix=f"win_{case}_{seed}_")
        subprocess.run([sys.executable, synth, "--out", tmp, "--case", case, "--seed", str(seed)], check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(here, "build_panel_4b.py"), "--data-root", tmp,
                        "--hist-dir", os.path.join(tmp, "custom_json_hist"), "--authors",
                        os.path.join(tmp, "authors_sample.csv"), "--posts", os.path.join(tmp, "posts_fetch.csv"),
                        "--rewards", os.path.join(tmp, "post_rewards.csv"), "--bots", os.path.join(tmp, "bots.csv"),
                        "--out-dir", tmp], check=True, stdout=subprocess.DEVNULL)
        return tmp

    for s in seeds:
        z1, z2, lam = panel("zero", s), panel("zero", s + 100), panel("lambda", s + 200)
        for lab, a, b, truth in (("zero vs lambda", z1, lam, 0.114), ("zero vs zero", z1, z2, 0.0)):
            r = run(a, b, n_perm=n_perm, controls=1500, control_seeds=1, verbose=False)
            print(f"seed {s}, {lab}: difference {r['obs']['diff'][0]:+.3f} (true {truth:+.3f}); "
                  f"permutation 95% band [{np.percentile(r['perm'], 2.5):+.3f}, {np.percentile(r['perm'], 97.5):+.3f}]; "
                  f"one-sided p = {r['p']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre")
    ap.add_argument("--post")
    ap.add_argument("--outcome", default="r_org")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--controls", type=int, default=5000)
    ap.add_argument("--control-seeds", type=int, default=5)
    ap.add_argument("--lmin", type=int, default=LMIN)
    ap.add_argument("--lmax", type=int, default=LMAX)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    run(a.pre, a.post, a.outcome, a.n_perm, a.controls, a.control_seeds, a.seed, a.lmin, a.lmax)


if __name__ == "__main__":
    main()
