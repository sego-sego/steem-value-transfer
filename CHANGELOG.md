# Changelog

## 1.1.0 (2026-11-05)
- Preregistered 2019 analyses: `reproduce_2019.sh`.
- `src/market_series.py`: monthly vote-market series and the first-stage rule H0.
- `src/perm_window_diff.py`: I→M effect Post − Pre with window-label permutations (H1).
- `src/build_mi_events.py`: `r_at_event`, total positive rshares on the post at the event; `--ref-block/--ref-time`.
- `src/fit_mi.py`: `--rmin/--rmax` (purchases by vote weight at the event), dose estimate returned; `--selftest-hf21`.
- `src/fit_material.py`: `--months`.
- `src/find_block_by_time.py`: block at a UTC time through the API.
- `validation/synth_mi.py`: case `dosecut` (dose only on heavy posts), writes `rewards.jsonl`.
- No change to any estimator used for the 2017–2018 results.

## 1.0.0 (2026-11-02)
- First release with the article.
