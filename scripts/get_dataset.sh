#!/usr/bin/env bash
# Descarga MNIST en build/train y build/test (mismo mirror que prac3_knn/get_dataset.sh).
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
base="https://storage.googleapis.com/cvdf-datasets/mnist"
mkdir -p build/train build/test
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    case "$name" in train-*) dir=build/train ;; *) dir=build/test ;; esac
    [ -s "$dir/$name" ] && { echo "ya existe $dir/$name"; continue; }
    echo "descargando $name"
    if command -v wget >/dev/null 2>&1; then
        wget -q --tries=8 -O "$dir/$name.gz" "$base/$name.gz"
    else
        curl -sSL --retry 8 -o "$dir/$name.gz" "$base/$name.gz"
    fi
    gzip -df "$dir/$name.gz"
done
echo "MNIST listo en build/train y build/test"
