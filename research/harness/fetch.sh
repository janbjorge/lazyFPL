#!/bin/sh
# Downloads vaastav's FPL history into .cache/model_eval/vaastav (git-ignored).
# Usage, from the repo root: sh research/harness/fetch.sh
set -eu
BASE=https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data
DEST=.cache/model_eval/vaastav
for season in 2020-21 2021-22 2022-23 2023-24 2024-25 2025-26 2026-27; do
  mkdir -p "$DEST/$season"
  curl -sSfL "$BASE/$season/gws/merged_gw.csv" -o "$DEST/$season/merged_gw.csv"
  for f in players_raw.csv teams.csv fixtures.csv; do
    curl -sSfL "$BASE/$season/$f" -o "$DEST/$season/$f"
  done
done
