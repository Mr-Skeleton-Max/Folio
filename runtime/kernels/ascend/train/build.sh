set -eu
cd "$(dirname "$0")"
build=$(mktemp -d /tmp/folio_train-cmake.XXXXXXXX)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
lib=$(find "$build" -name 'libfolio_train.so' |head -1)
test -s "$lib"
nm -D "$lib"|grep aclrtlaunch
cp "$lib" ./libfolio_train.new
mv ./libfolio_train.new ./libfolio_train.so
bash block_queue.sh
