set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger67-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger67.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger67.new
mv ./libledger67.new ./libledger67.so
