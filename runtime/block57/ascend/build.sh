set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger57-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger57.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger57.new
mv ./libledger57.new ./libledger57.so
