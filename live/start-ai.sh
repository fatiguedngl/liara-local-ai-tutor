#!/bin/bash
# Place this in /etc/profile.d/start-ai.sh (inside the ISO). It is executed upon autologin of the root user on tty1.

[ "$(tty)" = "/dev/tty1" ] || return 0 2>/dev/null || exit 0
[ -z "$AI_STARTED" ] || return 0 2>/dev/null || exit 0
export AI_STARTED=1

# Large font
for f in ter-v24n Uni3-TerminusBold24x12 Uni3-Terminus24x12 Uni3-TerminusBold32x16; do
  setfont "$f" 2>/dev/null && break
done

BIN=/opt/ai/bin
MODELS=/opt/ai/models
export RAG_DB=/opt/ai/db/red_cross.db

# CPU architecture detection (checking for the full set of vector instructions)
flags=" $(grep -m1 '^flags' /proc/cpuinfo) "
VARIANT=avx2
for f in avx avx2 fma f16c bmi2; do
  case "$flags" in *" $f "*) ;; *) VARIANT=compat ;; esac
done
export RAG_VARIANT="$VARIANT"
THREADS=$(nproc)

echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "Selected binaries: *-$VARIANT   (threads: $THREADS)"
echo "Loading models, please wait..."

# 1. Embeddings server (bge-small-en-v1.5) on port 8081
"$BIN/llama-server-$VARIANT" -m "$MODELS/bge-small-en-v1.5-f16.gguf" \
  --embedding --pooling cls -c 512 -b 512 -ub 512 -t "$THREADS" \
  --host 127.0.0.1 --port 8081 >/tmp/embed.log 2>&1 &

# 2. Generation server on port 8080
"$BIN/llama-server-$VARIANT" -m "$MODELS/Falcon3-1B-Instruct-Q4_K_M.gguf" \
  -c 2048 -t "$THREADS" --host 127.0.0.1 --port 8080 >/tmp/gen.log 2>&1 &

wait_ready() {
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null && return 0
    sleep 1
  done
  return 1
}

wait_ready 8081 || { echo "embedding server failed, see /tmp/embed.log"; return 1 2>/dev/null || exit 1; }
wait_ready 8080 || { echo "generation server failed, see /tmp/gen.log";  return 1 2>/dev/null || exit 1; }

clear
exec "$BIN/rag"
