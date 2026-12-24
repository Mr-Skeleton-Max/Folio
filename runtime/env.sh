export PYTHONPATH="$PWD:$PWD/block74:$PWD/block65:$PWD/block63:$PWD/block62:$PWD/block59:$PWD/block64:$PWD/block61:$PWD/block60:$PWD/block57:$PWD/block56:$PWD/block55:$PWD/block54:$PWD/block53:$PWD/block51:$PWD/block50:$PWD/block48:$PWD/block47:$PWD/block46:$PWD/block45:$PWD/block44:$PWD/block42:$PWD/block40:$PWD/block38:$PWD/block36:$PWD/block35:$PWD/block33:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
for part in io reader ssd resident directory codec; do
    export PYTHONPATH="$PWD/kernels/ascend/$part:$PYTHONPATH"
done
unset part
