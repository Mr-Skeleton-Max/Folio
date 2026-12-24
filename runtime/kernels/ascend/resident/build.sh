set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger70-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger70.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger70.new
mv ./libledger70.new ./libledger70.so
