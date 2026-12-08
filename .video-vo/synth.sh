#!/usr/bin/env bash
set -euo pipefail
OUT=.video-vo/out; mkdir -p "$OUT"
uv run rawi pull tiny-voca-ar -y || uv run rawi pull tiny-voca-ar
uv run rawi pull tiny-voca-ar-v2 -y || true
while IFS=$'\t' read -r id text; do
  [ -z "$id" ] && continue
  printf '%s' "$text" > /tmp/line.txt
  uv run rawi run tiny-voca-ar --local -f /tmp/line.txt -o "$OUT/$id.wav"
  ffmpeg -v error -y -i "$OUT/$id.wav" "$OUT/$id.flac" && rm "$OUT/$id.wav"
  # v2 alternative (default voice) for comparison
  uv run rawi run tiny-voca-ar-v2 --local -f /tmp/line.txt -o "/tmp/v2_$id.wav" && ffmpeg -v error -y -i "/tmp/v2_$id.wav" "$OUT/v2_$id.flac" || true
done < .video-vo/lines.tsv
ls -la "$OUT"
