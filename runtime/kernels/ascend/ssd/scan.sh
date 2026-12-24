set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d /tmp/folio69-scan.XXXXXXXX)
cp build.sh CMakeLists.txt "$tmp/"
cp scan69.cpp "$tmp/ledger69.cpp"
bash "$tmp/build.sh"
mv "$tmp/libledger69.so" libscan69.so
