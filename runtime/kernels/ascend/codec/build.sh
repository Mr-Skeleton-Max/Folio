set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger73-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger73.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger73.new
mv ./libledger73.new ./libledger73.so
