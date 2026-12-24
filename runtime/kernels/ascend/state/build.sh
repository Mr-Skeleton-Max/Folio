set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger45-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger45.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger45.new
mv ./libledger45.new ./libledger45.so
