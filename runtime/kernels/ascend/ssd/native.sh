set -eu
cd "$(dirname "$0")"
arch=-mcpu=native
if [[ $(uname -m) == x86_64 ]]; then arch=-march=native; fi
gcc -O3 -fPIC -c ../io/aio.c -o aio69.o
g++ -std=c++17 -O3 -fno-math-errno -ffp-contract=off "$arch" -fPIC -shared -Wall -Wextra ../../host/index.cpp aio69.o -o libindex69.tmp
mv libindex69.tmp libindex69.so
