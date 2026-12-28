#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
image="${ORIN_IMAGE:-edge-orin-ocr:r35}"
action="${1:-image}"
if (( $# )); then shift; fi
mkdir -p logs

if [[ "$action" == "setup" ]]; then
  if ! dpkg -s libcusparselt0 >/dev/null 2>&1; then
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
    sudo dpkg -i /tmp/cuda-keyring.deb
    rm -f /tmp/cuda-keyring.deb
  fi
  sudo apt-get update
  sudo apt-get install -y python3-pip python3-venv libopenblas-dev libcusparselt0 libcusparselt-dev
  python3 -m venv .venv_orin
  .venv_orin/bin/python -m pip install --no-cache-dir --upgrade pip setuptools wheel
  .venv_orin/bin/python -m pip install --no-cache-dir -r jetson_nano/requirements-orin.txt
  .venv_orin/bin/python -m pip install --no-cache-dir \
    --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126 \
    torch==2.8.0 onnxruntime-gpu==1.23.0 "numpy<2"
  exec .venv_orin/bin/python -m jetson_nano.doctor --strict --require-fp16
fi

client=(jetson_nano.client --mode standalone --device cuda --precision fp16 --ocr-filter f5)
data="${ORIN_DATA_DIR:-$PWD/benchmark_data}"
if [[ ! -d "$data" && -z "${ORIN_DATA_DIR:-}" ]]; then data="$PWD/.."; fi

if [[ -x "$PWD/.venv_orin/bin/python" && "${ORIN_BACKEND:-host}" != "docker" ]]; then
  export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
  py="$PWD/.venv_orin/bin/python"
  case "$action" in
    doctor)
      exec "$py" -m jetson_nano.doctor --require-fp16 "$@" ;;
    benchmark)
      exec "$py" -m jetson_nano.benchmark_orin --data-dir "$data" --output "$PWD/logs/orin_benchmark.json" "$@" ;;
    new_sample)
      input="$data/new_sample_30"
      [[ -d "$input" ]] || { echo "Cannot find $input" >&2; exit 1; }
      mkdir -p "$PWD/logs/new_sample_30"
      exec "$py" -m "${client[@]}" --image "$input" --output "$PWD/logs/new_sample_30/summary.json" \
        --hud-output "$PWD/logs/new_sample_30/latest_hud.jpg" "$@" ;;
    image)
      input="jetson_nano/samples/demo.jpg"
      if (( $# )) && [[ "$1" != --* ]]; then input="$1"; shift; fi
      [[ -e "$input" ]] || { echo "Cannot find $input" >&2; exit 1; }
      exec "$py" -m "${client[@]}" --image "$input" --output "$PWD/logs/orin_latest.json" \
        --hud-output "$PWD/logs/orin_hud.jpg" "$@" ;;
    camera)
      index="${1:-0}"
      if (( $# )); then shift; fi
      exec "$py" -m "${client[@]}" --camera "$index" --output "$PWD/logs/orin_latest.json" \
        --hud-output "$PWD/logs/orin_hud.jpg" "$@" ;;
    text)
      exec "$py" -m "${client[@]}" --text "$@" ;;
    *)
      echo "Usage: $0 {setup|doctor|image [file]|new_sample|text TEXT|camera [index]|benchmark} [options]" >&2
      exit 2 ;;
  esac
fi

opts=(--rm --runtime=nvidia --user "$(id -u):$(id -g)" -e HOME=/tmp
      -v "$PWD/models:/app/models:ro" -v "$PWD/logs:/app/logs"
      -v "$PWD/jetson_nano/samples:/app/jetson_nano/samples:ro")
if [[ -f /proc/device-tree/model ]]; then opts+=(-v /proc/device-tree/model:/run/jetson-info/model:ro); fi
if [[ -f /etc/nv_tegra_release ]]; then opts+=(-v /etc/nv_tegra_release:/etc/nv_tegra_release:ro); fi
if group_line=$(getent group video); then
  opts+=(--group-add "$(cut -d: -f3 <<< "$group_line")")
fi
case "$action" in
  doctor)
    module=(jetson_nano.doctor --require-fp16 "$@") ;;
  benchmark)
    for item in kstr_10_samples kstr_10_ground_truth.csv jetson_logs new_sample_30; do
      [[ -e "$data/$item" ]] || { echo "Missing experiment input: $data/$item" >&2; exit 1; }
      opts+=(-v "$(realpath "$data/$item"):/data/$item:ro")
    done
    module=(jetson_nano.benchmark_orin --data-dir /data --output /app/logs/orin_benchmark.json "$@") ;;
  new_sample)
    input="$data/new_sample_30"
    [[ -d "$input" ]] || { echo "Cannot find $input" >&2; exit 1; }
    mkdir -p logs/new_sample_30
    opts+=(-v "$(realpath "$input"):/input/new_sample_30:ro")
    module=("${client[@]}" --image /input/new_sample_30 --output /app/logs/new_sample_30/summary.json
            --hud-output /app/logs/new_sample_30/latest_hud.jpg "$@") ;;
  image)
    input="jetson_nano/samples/demo.jpg"
    if (( $# )) && [[ "$1" != --* ]]; then input="$1"; shift; fi
    [[ -e "$input" ]] || { echo "Cannot find $input" >&2; exit 1; }
    dest="/input/$(basename "$(realpath "$input")")"
    opts+=(-v "$(realpath "$input"):$dest:ro")
    module=("${client[@]}" --image "$dest" --output /app/logs/orin_latest.json
            --hud-output /app/logs/orin_hud.jpg "$@") ;;
  camera)
    index="${1:-0}"
    if (( $# )); then shift; fi
    [[ "$index" =~ ^[0-9]+$ && -c "/dev/video$index" ]] || { echo "Invalid camera: $index" >&2; exit 1; }
    opts+=(--device "/dev/video$index" --group-add "$(stat -c '%g' "/dev/video$index")")
    module=("${client[@]}" --camera "$index" --output /app/logs/orin_latest.json
            --hud-output /app/logs/orin_hud.jpg "$@") ;;
  text) module=("${client[@]}" --text "$@") ;;
  *) echo "Usage: $0 {setup|doctor|image [file]|new_sample|text TEXT|camera [index]|benchmark} [options]" >&2; exit 2 ;;
esac
exec docker run "${opts[@]}" "$image" "${module[@]}"
