# usage: build_ext.sh <python-bin-dir> <cuda_home> <dcvc-rt dir>
set -e
E=$1; export CUDA_HOME=$2; export PATH=$E:$CUDA_HOME/bin:$PATH
if [ -x $E/x86_64-conda-linux-gnu-g++ ]; then export CC=$E/x86_64-conda-linux-gnu-gcc CXX=$E/x86_64-conda-linux-gnu-g++; fi
cd $3/src/cpp && $E/pip install --no-build-isolation . 2>&1 | tail -2
cd ../layers/extensions/inference && $E/pip install --no-build-isolation . 2>&1 | tail -2
cd $3 && $E/python -c "import MLCodec_extensions_cpp, inference_extensions_cuda; print('ext ok')"
