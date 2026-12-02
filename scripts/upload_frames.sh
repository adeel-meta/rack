#!/bin/bash
# Upload CCTV training frames to Roboflow project cam04-cctv.
# Resumable: skips files already listed in uploaded.log.
# Needs RF_API_KEY in the environment (never written to disk).
set -u
FRAMES="$HOME/workspace/all-rack/cctv-train/frames"
LOG="$HOME/workspace/all-rack/cctv-train/uploaded.log"
touch "$LOG"
n=0; done_n=0; failed=0
for f in "$FRAMES"/*.jpg; do
  base=$(basename "$f")
  n=$((n+1))
  if grep -qx "$base" "$LOG"; then done_n=$((done_n+1)); continue; fi
  resp=$(curl -sSL --max-time 90 -F "file=@$f" \
    "https://api.roboflow.com/dataset/cam04-cctv/upload?api_key=$RF_API_KEY")
  if echo "$resp" | grep -q '"success":true'; then
    echo "$base" >> "$LOG"; done_n=$((done_n+1))
  else
    echo "FAIL $base: $resp" >&2; failed=$((failed+1))
  fi
  if [ $((n % 25)) -eq 0 ]; then
    echo "progress: $n checked, $done_n uploaded, $failed failed"
  fi
done
echo "UPLOAD DONE: $done_n uploaded, $failed failed, $n total"
