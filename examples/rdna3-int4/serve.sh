#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# INT4_KV: f16 or q8_0 (the default build includes the Q8 cache kernels), INT4_CTX: context size,
# INT4_ALIAS: model name the server reports, INT4_CKPT: recurrent-state checkpoints kept in host RAM (0 = fastest prompt processing, more lets long chats reuse the cache; default 0, or 8 with INT4_DISK)
# Every layer stays on the GPU (-ngl 99 in run.sh) and the context is fixed by -c, so llama.cpp's automatic fitting is off: it only
# adjusts settings left unset. If the context does not fit, the server stops at start-up with an out-of-memory error; lower INT4_CTX.
# Speculative decoding is off by default. To turn it on, set INT4_MTP to an ordinary MTP draft GGUF of the same model (for example ggml-org's
# mtp-Qwen3.8-27B-Q4_0.gguf): the model then guesses INT4_MTP_N tokens ahead (default 2) and checks them in one pass. The full model still decides
# every token. It takes about 1-2 GB of VRAM, so use it with INT4_KV=q8_0. INT4_MTP=off, or leaving it unset, turns it off.
# The disk cache is off by default. To turn it on, set INT4_DISK to a folder: conversations and the documents read in them are saved there when the
# server is stopped (Ctrl+C, then wait) or makes room for another one, and loaded back later, also after a restart. INT4_DISK_GB is the most the folder
# may hold (default 100, the oldest files go first). It uses up to 8 GB of host RAM. The files contain the text of your documents.
kv="${INT4_KV:-f16}"
# off is llama.cpp's own default, so nothing is passed for it: with an explicit "--spec-type none" a draft file given any other way crashes the
# server. Settings left in the shell must not turn drafting on or load a second model
unset LLAMA_ARG_SPEC_TYPE LLAMA_ARG_SPEC_DRAFT_MODEL LLAMA_ARG_SPEC_DRAFT_HF_REPO
spec=()
case "${INT4_MTP:-off}" in
    off|0|no|false) echo "MTP speculative decoding: off (INT4_MTP=<draft file> turns it on)" >&2 ;;
    *)
        [[ -f "$INT4_MTP" ]] || { echo "INT4_MTP must be the path of an MTP draft file, or off; not found: $INT4_MTP" >&2; exit 2; }
        n="${INT4_MTP_N:-2}"
        [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "INT4_MTP_N must be a number from 1 up, not: $n" >&2; exit 2; }
        echo "MTP speculative decoding: on, $n tokens ahead" >&2
        spec=(--spec-type draft-mtp -md "$INT4_MTP" -ngld 99 --spec-draft-n-max "$n" -ctkd q8_0 -ctvd q8_0) ;;
esac
# settings left in the shell must not turn the disk cache on or resize it
unset LLAMA_ARG_CACHE_DISK LLAMA_ARG_CACHE_DISK_MAX_SIZE
ckpt="${INT4_CKPT:-0}" cache=(--cache-ram 0)
case "${INT4_DISK:-off}" in
    off|0|no|false) echo "Disk cache: off (INT4_DISK=<folder> turns it on)" >&2 ;;
    *)
        gb="${INT4_DISK_GB:-100}"
        [[ "$gb" =~ ^[1-9][0-9]*$ ]] || { echo "INT4_DISK_GB must be a whole number of gigabytes, not: $gb" >&2; exit 2; }
        umask 077        # the files hold the text of your documents: readable by you only
        mkdir -p -- "$INT4_DISK" || { echo "INT4_DISK: cannot create the folder $INT4_DISK" >&2; exit 2; }
        [[ -w "$INT4_DISK" ]] || { echo "INT4_DISK: no permission to write to $INT4_DISK" >&2; exit 2; }
        # Qwen 3.5-3.8 keep a recurrent state, which can only be picked up again at a checkpoint
        ckpt="${INT4_CKPT:-8}"
        (( ckpt > 0 )) || echo "Disk cache: INT4_CKPT=0 leaves nothing to resume from, so saved chats would be read again; leave INT4_CKPT unset" >&2
        echo "Disk cache: on, in $INT4_DISK, up to $gb GB" >&2
        cache=(--cache-ram 8192 --cache-disk "$INT4_DISK" --cache-disk-max-size $((gb * 1024))) ;;
esac
exec "$script_dir/run.sh" llama-server \
    --alias "${INT4_ALIAS:-qwen3.8-27b-int4}" --host 127.0.0.1 --port 8080 \
    -tb 12 -b 2048 -ub 512 -c "${INT4_CTX:-65536}" -np 1 -ctk "$kv" -ctv "$kv" -fa on \
    --metrics --perf --timeout 3600 --no-cache-idle-slots "${cache[@]}" \
    --ctx-checkpoints "$ckpt" --fit off "${spec[@]}" "$@"
