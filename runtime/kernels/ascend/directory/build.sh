set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger71-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger71.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger71.new
mv ./libledger71.new ./libledger71.so
