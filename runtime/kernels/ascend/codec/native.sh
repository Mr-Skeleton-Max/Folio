set -eu
cd "$(dirname "$0")"
arch=-mcpu=native
if [[ $(uname -m) == x86_64 ]]; then arch=-march=native; fi
for bits in 8 4;do
    bytes=$((1024+256*bits))
    sed "s/BYTES = 4096/BYTES = $bytes/" ../io/aio.c > aio73.c
    grep -q "BYTES = $bytes" aio73.c
    gcc -O3 -fPIC -c aio73.c -o aio73.o
    g++ -DBITS=$bits -std=c++17 -Wall -Wextra -O3 "$arch" -fPIC -shared io73.cpp aio73.o -o libio73.tmp
    mv libio73.tmp "libio73_${bits}.so"
done
