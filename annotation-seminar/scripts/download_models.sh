#!/usr/bin/env bash
set -euo pipefail

seminar_dir=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$seminar_dir/models/sentiment"

verify_checksum() {
    local expected=$1 file=$2
    if command -v sha256sum >/dev/null; then
        printf '%s  %s\n' "$expected" "$file" | sha256sum -c -
    else
        printf '%s  %s\n' "$expected" "$file" | shasum -a 256 -c -
    fi
}

download() {
    local url=$1 file=$2 expected=$3
    if [[ -f "$file" ]] && verify_checksum "$expected" "$file"; then
        return
    fi
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 \
        --output "$file.part" "$url"
    verify_checksum "$expected" "$file.part"
    mv "$file.part" "$file"
}

weights="$seminar_dir/models"
roberta="https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/resolve/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445"
download 'https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-nms-640.onnx' \
    "$weights/yolov7-nms-640.onnx" db605e553548408ba4bfb9db636e47551ac73bedd0c86537d0afc3590c64e85f
download "$roberta/config.json" "$weights/sentiment/config.json" \
    cdf2b36e0066bd9996e3b9fb3f7c095dc656a0e62c6e3a7327d4ff5541e55b51
download "$roberta/tokenizer.json" "$weights/sentiment/tokenizer.json" \
    1e6506713f00e34406a757acb80f9f3233c1c3950857d32bbc41bcd419d5d8b6
download "$roberta/onnx/model_quantized.onnx" "$weights/sentiment/model_quantized.onnx" \
    046f7e4cc46b399558fa9b2de966f6b0d42c69e4b01f582bfb4099b01a0bb5d7
