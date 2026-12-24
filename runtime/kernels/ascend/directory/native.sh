set -eu
cd "$(dirname "$0")"
arch=-mcpu=native
if [[ $(uname -m) == x86_64 ]]; then arch=-march=native; fi
sed 's/BYTES = 4096/BYTES = 5120/' ../io/aio.c >aio71.c
grep -q 'BYTES = 5120' aio71.c
gcc -O3 -fPIC -c aio71.c -o aio71.o
g++ -std=c++17 -Wall -Wextra -O3 "$arch" -fPIC -shared io71.cpp aio71.o -o libio71.tmp
mv libio71.tmp libio71.so
