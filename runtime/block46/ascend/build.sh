set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger46-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger46.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger46.new
mv ./libledger46.new ./libledger46.so
