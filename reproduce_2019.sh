#!/usr/bin/env bash
# Preregistered analyses of 2019: replication (Part A, Feb-Jul 2019) and the HF21 reform (Part B).
# Run ONLY after the preregistration is registered on OSF. From the data folder:
#   SRC=/path/to/steem-value-transfer/src bash /path/to/steem-value-transfer/reproduce_2019.sh STEP
# STEP = h0 | sample | fetch | panels | im | mi | info | material | all
# Months (SteemOps numbering): Pre-2 36-38 (Feb-Apr 2019), Pre-1 39-41 (May-Jul), Post 43-45 (Sep-Nov);
# August 2019 (42) is excluded from all estimates. HF21 = block 35 921 786.
set -euo pipefail
SRC=$(cd "${SRC:-src}" && pwd)
STEP=${1:-all}
OUT=${OUT:-results2019}
mkdir -p "$OUT"
A="36 37 38 39 40 41"; PRE2="36 37 38"; PRE1="39 40 41"; POST="43 44 45"
SAMPLE="36 37 38 39 40 41 43 44 45"

h0() {   # first stage: the vote market by month (no API needed)
  python $SRC/market_series.py --months 36 37 38 39 40 41 42 43 44 45 --pre2 $PRE2 --pre1 $PRE1 --post $POST \
      --out $OUT/market_series.csv | tee $OUT/results_h0.txt
}

sample() {   # one sample of authors for 2019, seed fixed by the preregistration
  mkdir -p s2019
  python $SRC/sample_authors.py --data-root . --months $SAMPLE --buyer-months $SAMPLE --min-months 3 \
      --seed 20261104 --out-dir s2019 | tee $OUT/results_sample.txt
  python $SRC/thin_posts.py --posts s2019/posts_sample.csv --per-week 3 --out s2019/posts_fetch.csv | tee $OUT/results_thin.txt
}

fetch() {   # rewards and votes through the API: two nodes, two threads each; rerun to resume
  for pass in 1 2; do
    python $SRC/fetch_post_rewards.py --posts s2019/posts_fetch.csv --out s2019/rewards_hive.jsonl \
        --node https://api.hive.blog --shard 0/2 --timeout 30 --threads 2 >> s2019/fetch_hive.log 2>&1 &
    python $SRC/fetch_post_rewards.py --posts s2019/posts_fetch.csv --out s2019/rewards_steemit.jsonl \
        --node https://api.steemit.com --shard 1/2 --timeout 30 --threads 2 >> s2019/fetch_steemit.log 2>&1 &
    wait
  done
  python $SRC/check_rewards.py --posts s2019/posts_fetch.csv --files s2019/rewards_hive.jsonl s2019/rewards_steemit.jsonl \
      --bots s2019/bots.csv | tee $OUT/results_check_rewards.txt
  python $SRC/parse_post_rewards.py --in s2019/rewards_hive.jsonl s2019/rewards_steemit.jsonl --bots s2019/bots.csv \
      --out s2019/post_rewards.csv
}

panels() {   # author-week panels, fresh-post reblogs by the top 5% of rebloggers
  for W in A PRE2 PRE1 POST; do
    python $SRC/build_panel_4b.py --data-root . --hist-dir custom_json_hist --months ${!W} --top 0.05 --past-days 0 \
        --authors s2019/authors_sample.csv --posts s2019/posts_fetch.csv --rewards s2019/post_rewards.csv \
        --bots s2019/bots.csv --out-dir s2019/panel_$W | tee $OUT/results_panel_$W.txt
  done
}

im() {   # R4 (replication) and H1 (reform)
  { for s in 1 2 3 4 5; do
      python $SRC/fit_model_c.py --panel-dir s2019/panel_A --controls 5000 --seed $s --no-F
    done
    python $SRC/perm_model_c.py --panel-dir s2019/panel_A --controls 5000 --control-seeds 5 --n-stacked 500 --n-dl 0
  } 2>&1 | grep -v "permutation [0-9]*/" | tee $OUT/results_R4.txt
  { echo "##### H1: Post vs Pre-1"
    python $SRC/perm_window_diff.py --pre s2019/panel_PRE1 --post s2019/panel_POST --n-perm 1000
    echo "##### drift without a reform: Pre-1 vs Pre-2"
    python $SRC/perm_window_diff.py --pre s2019/panel_PRE2 --post s2019/panel_PRE1 --n-perm 1000
  } 2>&1 | grep -v "permutation [0-9]*/" | tee $OUT/results_H1.txt
}

mi() {   # R5, R5b (replication) and H2, H3 (reform)
  for W in A PRE2 PRE1 POST; do
    python $SRC/build_mi_events.py --data-root . --months ${!W} --posts s2019/posts_fetch.csv --bots s2019/bots.csv \
        --rewards s2019/rewards_hive.jsonl s2019/rewards_steemit.jsonl --out-dir s2019/mi_$W 2>&1 | tail -2
  done
  { for o in votes_new_poster votes_new_other; do
      echo "=== R5, outcome $o"; python $SRC/fit_mi.py --dir s2019/mi_A --outcome $o
    done
    echo "=== R5b, dose of very active voters"; python $SRC/fit_mi.py --dir s2019/mi_A --outcome votes_active --dose
  } 2>&1 | tee $OUT/results_R5.txt
  { for W in PRE2 PRE1 POST; do
      echo "##### window $W"
      echo "=== H2, new readers who post"; python $SRC/fit_mi.py --dir s2019/mi_$W --outcome votes_new_poster
      echo "=== H3, dose of very active voters, posts below 4e12 rshares"
      python $SRC/fit_mi.py --dir s2019/mi_$W --outcome votes_active --dose --rmax 4e12
      echo "=== H3, dose of very active voters, posts at or above 4e12 rshares"
      python $SRC/fit_mi.py --dir s2019/mi_$W --outcome votes_active --dose --rmin 4e12
    done
  } 2>&1 | tee $OUT/results_H2_H3.txt
}

info() {   # R1, R2, R2b, R3 (replication) and H4 (control)
  for m in 38 40 44; do
    python $SRC/build_reblog_pairs.py --month-dir data$m --month $m --hist-dir custom_json_hist --out data$m/pairs_month$m.csv
  done
  for m in 36 37 39 41 43 45; do      # reader summaries for the panels
    python $SRC/build_reblog_pairs.py --month-dir data$m --month $m --hist-dir custom_json_hist --out data$m/pairs_month$m.csv --no-load
  done
  { for m in 38 40 44; do
      echo "=== month $m: source side"; python $SRC/fit_reblog.py data$m/pairs_month$m.csv --max-maxday 50
      echo "=== month $m: recipient side"; python $SRC/fit_recipient_cc.py data$m/pairs_month$m.csv --max-maxday 50
    done } 2>&1 | tee $OUT/results_R1_R2.txt
  FA=""; for m in 36 37 38 39 40 41; do FA="$FA data$m/pairs_month${m}_followers.csv"; done
  FP=""; for m in 43 44 45; do FP="$FP data$m/pairs_month${m}_followers.csv"; done
  F1=""; for m in 39 40 41; do F1="$F1 data$m/pairs_month${m}_followers.csv"; done
  { echo "##### within-reader panel, Feb-Jul 2019"; python $SRC/fit_follower_panel.py $FA
    echo "##### within-reader panel, Pre-1";        python $SRC/fit_follower_panel.py $F1
    echo "##### within-reader panel, Post";         python $SRC/fit_follower_panel.py $FP
  } 2>&1 | tee $OUT/results_R2_panel_H4.txt
  python $SRC/follow_decomposition.py --months $A --month-dirs $(for m in $A; do echo data$m; done) \
      --hist-dir custom_json_hist --followers $FA --out $OUT/follow_decomposition_2019.csv
  python $SRC/fit_asymmetry.py --decomp $OUT/follow_decomposition_2019.csv --months $A --followers $FA \
      | tee $OUT/results_R3.txt
}

material() {   # R6 (replication) and H5 (reform)
  python $SRC/build_material.py --data-root . --months 36 37 38 39 40 41 42 43 44 45 \
      --rewards s2019/rewards_hive.jsonl s2019/rewards_steemit.jsonl --bots s2019/bots.csv --out s2019/material_panel.csv
  { echo "##### R6, Feb-Jul 2019"; python $SRC/fit_material.py --panel s2019/material_panel.csv --kind user --months $A
    echo "##### H5, Post";         python $SRC/fit_material.py --panel s2019/material_panel.csv --kind user --months $POST
  } 2>&1 | tee $OUT/results_R6_H5.txt
}

case "$STEP" in
  h0|sample|fetch|panels|im|mi|info|material) $STEP ;;
  all) h0; sample; fetch; panels; im; mi; info; material ;;
  *) echo "usage: reproduce_2019.sh [h0|sample|fetch|panels|im|mi|info|material|all]"; exit 1 ;;
esac
echo "DONE $STEP"
