#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "${1:-ascend}" in
    ascend) bash kernels/ascend/build.sh "${2:-}" ;;
    cuda) bash kernels/host/build.sh && bash kernels/cuda/build.sh ;;
    mps) bash kernels/host/build.sh && python3 -c 'from kernels.reader import metal; metal()' ;;
    *) echo 'usage: bash build.sh [ascend [experiments]|cuda|mps]' >&2; exit 2 ;;
esac
