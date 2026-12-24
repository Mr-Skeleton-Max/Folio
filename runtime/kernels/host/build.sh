#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -DFOLIO_POSIX -O3 -ffp-contract=off -fPIC -shared \
    -Wall -Wextra index.cpp posix.cpp -o index.so.new
mv index.so.new index.so
if [[ $(uname -s) == Linux ]]; then
    "${CC:-cc}" -O3 -fPIC -c ../ascend/io/aio.c -o aio.o
    "${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared index.cpp aio.o -o direct.so.new
    mv direct.so.new direct.so
fi
