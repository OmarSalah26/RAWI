#!/usr/bin/env bash
set -euo pipefail
OUT=.video-vo/out; mkdir -p "$OUT"
uv run rawi pull tiny-voca-ar-en -y
while IFS=$'\t' read -r id text; do
  [ -z "$id" ] && continue
  printf '%s' "$text" > /tmp/line.txt
  for v in 0 1; do
    uv run rawi run tiny-voca-ar-en --local --voice "$v" -f /tmp/line.txt -o "/tmp/${id}_v$v.wav"
    ffmpeg -v error -y -i "/tmp/${id}_v$v.wav" "$OUT/v${v}_$id.flac"
  done
done < .video-vo/lines.tsv
ls -la "$OUT"
