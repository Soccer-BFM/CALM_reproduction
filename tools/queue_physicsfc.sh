#!/usr/bin/env bash
set -euo pipefail

# Run from any directory. Paths supplied to the Python entry point are project-relative.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PHYSICSFC_PYTHON:-python3}"
gpu="${PHYSICSFC_GPU:-0}"
min_free="${PHYSICSFC_MIN_FREE_MIB:-8192}"
if [[ "$#" -eq 0 || "$1" == "--help" ]]; then
    printf 'Usage: %s --motion PATH [training options]\n' "$0"
    printf 'Set PHYSICSFC_PYTHON to the UniLab Python executable. GPU defaults to index 0.\n'
    exit 0
fi

train=("$python_bin" -m physicsfc.train)
"${train[@]}" "$@" --backend unilab --device cuda:0 --validate-only

gpu_uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
[[ "$gpu_uuid" == GPU-* ]] || { printf 'Expected one NVIDIA GPU\n' >&2; exit 1; }
exec 9>"${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/physicsfc-${gpu_uuid}.lock"
flock 9

wait_for_gpu() {
    local active free
    while true; do
        active="$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader)"
        free="$(nvidia-smi -i "$gpu_uuid" --query-gpu=memory.free --format=csv,noheader,nounits)"
        if [[ -z "$active" ]] && (( free >= min_free )); then
            return
        fi
        printf 'Waiting for GPU %s, %s MiB available\n' "$gpu" "$free"
        sleep 15
    done
}

formal_args=("$@")
smoke_args=()
while (( $# )); do
    case "$1" in
        --checkpoint) shift 2 ;;
        --checkpoint=*) shift ;;
        *) smoke_args+=("$1"); shift ;;
    esac
done
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
wait_for_gpu
smoke_dir="$(mktemp -d -t physicsfc-smoke.XXXXXX)"
trap 'rm -rf -- "$smoke_dir"' EXIT
"${train[@]}" "${smoke_args[@]}" --backend unilab --device cuda:0 --num-envs 2 --output "$smoke_dir" --smoke
if ! compgen -G "$smoke_dir/*/nn/*.pth" >/dev/null; then
    printf 'Smoke training produced no checkpoint\n' >&2
    exit 1
fi
rm -rf -- "$smoke_dir"
wait_for_gpu
exec "${train[@]}" "${formal_args[@]}" --backend unilab --device cuda:0
