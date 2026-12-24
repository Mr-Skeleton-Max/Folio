set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger44-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger44.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger44.new
mv ./libledger44.new ./libledger44.so
