set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger53-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libledger53.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libledger53.new
mv ./libledger53.new ./libledger53.so
