#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ASCEND_HOME_PATH:?Load the Ascend CANN environment before building}"
gcc -O3 -fPIC -shared block33/io33.c -o block33/libio33.so
for v in 35 44 45 46 47 53 57; do
    bash "block$v/ascend/build.sh"
done
bash kernels/ascend/train/build.sh
bash block35/ascend/queue.sh
bash block57/ascend/queue.sh
bash block53/serve/build.sh
bash block54/dma.sh
flags=(-std=c++17 -O3 -fPIC -shared -mcpu=native -pthread)
for lib in ordinal rank53 tapeops; do
    g++ "${flags[@]}" "block53/$lib.cpp" -o "block53/lib$lib.so"
done
g++ "${flags[@]}" block54/queue.cpp -o block54/lib54.so
g++ "${flags[@]}" block56/rows.cpp -o block56/librows56.so
cd kernels/ascend
for script in io/build reader/build reader/queue ssd/build ssd/native ssd/scan ssd/rank; do
    bash "$script.sh"
done
if [[ ${1:-} == experiments ]]; then
    for script in resident/build directory/build directory/native directory/coarse codec/build codec/native; do
        bash "$script.sh"
    done
fi
