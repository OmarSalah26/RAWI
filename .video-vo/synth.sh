#!/usr/bin/env bash
# Voice the Egyptian script with Lahgtna 2.0 (rawi model "lahgtna"), two spellings of the English terms.
set -euo pipefail
OUT=.video-vo/out; mkdir -p "$OUT"
uv run --no-sync rawi pull lahgtna -y
for variant in latin ar; do
  while IFS=$'\t' read -r id text; do
    [ -z "$id" ] && continue
    printf '%s' "$text" > /tmp/line.txt
    uv run --no-sync rawi run lahgtna --local -f /tmp/line.txt -o "/tmp/${variant}_$id.wav"
    ffmpeg -v error -y -i "/tmp/${variant}_$id.wav" "$OUT/${variant}_$id.flac"
  done < ".video-vo/lines_$variant.tsv"
done
