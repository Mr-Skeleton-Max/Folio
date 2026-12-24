set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/ledger35-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libalign35.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libalign35.new
mv ./libalign35.new ./libalign35.so
