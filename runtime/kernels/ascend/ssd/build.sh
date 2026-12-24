set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger69-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger69.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger69.new
mv ./libledger69.new ./libledger69.so
