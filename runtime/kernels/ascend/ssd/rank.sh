set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d /tmp/folio69-rank.XXXXXXXX)
cp build.sh CMakeLists.txt "$tmp/"
cp rank69.cpp "$tmp/ledger69.cpp"
bash "$tmp/build.sh"
mv "$tmp/libledger69.so" librank69.so
