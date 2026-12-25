#!/usr/bin/env bash
# Build the documentation site from the current source: ./docs/build.sh
#
# Run it after adding a method or changing a signature. The API reference is
# generated from the compiled module, so there is nothing else to update.
#
# Uses the repo's venv/ if there is one, otherwise the Python on PATH. Tempest is
# compiled into docs/_build, so the copy installed in the venv is left alone.
# Needs a C++17 compiler with OpenMP, and TBB.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x venv/bin/python ]; then
    export PATH="$PWD/venv/bin:$PATH"
fi
out="$PWD/docs/_build"
mkdir -p "$out"

echo "==> Installing requirements.txt"
python -m pip install --quiet --disable-pip-version-check -r requirements.txt

echo "==> Compiling Tempest (CPU only)"
cmake -S . -B "$out/ext" -DCMAKE_BUILD_TYPE=Release \
    -DHAS_CUDA=OFF -DBUILD_TESTS=OFF \
    -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$out/lib" > "$out/cmake.log"
cmake --build "$out/ext" --target _tempest --parallel 4
export PYTHONPATH="$out/lib:$PWD"

echo "==> Generating the API reference"
python docs/generate_api.py

echo "==> Running the examples"
python docs/check_examples.py

echo "==> Building the site"
rm -rf "$out/html"
python -m sphinx -q -E -W --keep-going -b html -d "$out/doctrees" docs "$out/html"

echo "Done: $out/html/index.html"
