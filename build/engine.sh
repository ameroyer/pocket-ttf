#!/bin/sh
# needs: pip install ziglang
cd "$(dirname "$0")" && python -m ziglang cc -target wasm32-freestanding -O3 -ffast-math -msimd128 -mbulk-memory -nostdlib -Wl,--no-entry -Wl,--strip-all -Wl,-z,stack-size=65536 -o engine.wasm engine.c
