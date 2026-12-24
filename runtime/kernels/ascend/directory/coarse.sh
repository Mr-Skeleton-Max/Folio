set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d /tmp/folio71-coarse.XXXXXXXX)
cp build.sh CMakeLists.txt "$tmp/"
sed '/^\/\/ One query per task/,$d' ../ssd/rank69.cpp >"$tmp/rank_helpers.h"
sed -n '/        quantize(k,q,t,96/,/        Add(scores,scores,h,64)/p' ../ssd/rank69.cpp >"$tmp/mix.h"
grep -q 'Add(scores' "$tmp/mix.h"
cp coarse71.cpp "$tmp/ledger71.cpp"
bash "$tmp/build.sh"
mv "$tmp/libledger71.so" libcoarse71.so
