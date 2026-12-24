#!/bin/bash
set -eu
cd "$(dirname "$0")"
gcc -Wall -Wextra -Werror -std=c11 -O3 -fPIC -shared snapshot.c aio.c -o snapshot.so.tmp
mv snapshot.so.tmp snapshot.so
