set -eu
cd "$(dirname "$0")"
sp=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
abi=$(sed -n 's/^.*D_GLIBCXX_USE_CXX11_ABI=\([01]\).*$/\1/p' "$sp/torch/share/cmake/Torch/TorchConfig.cmake" | head -1)
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="${abi:-1}" \
 -I"$sp/torch/include" -I"$sp/torch/include/torch/csrc/api/include" \
 -I"$sp/torch_npu/include" -I"$sp/torch_npu/include/third_party/acl/inc" -I"$ASCEND_HOME_PATH/include" \
 -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
 block_queue.cpp -L"$sp/torch_npu/lib" -L"$sp/torch/lib" -ltorch_npu -ltorch_cpu -lc10 -L"$ASCEND_HOME_PATH/lib64" -lopapi -lnnopbase -lascendcl -o libblock_queue.new
mv libblock_queue.new libblock_queue.so
