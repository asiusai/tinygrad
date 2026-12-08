#!/bin/bash
# build.sh [SOURCE.c OUT.dsp]: build the DSP program. Needs clang 18 with the Hexagon target, lld, and the headers of the Hexagon SDK (HEXAGON_SDK).
set -eu
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
source=${1:-model.c}; out=${2:-model.dsp}; object=$(mktemp -d)/model.o
# The Hexagon compiler orders instructions by memory address. Fixed addresses make the build reproducible.
setarch -R "${CC:-clang-18}" --target=hexagon -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -O3 -fno-builtin -ffreestanding -fno-stack-protector -fPIC -Wall \
  -Wno-unused-function -Iinclude -I"${HEXAGON_SDK:?}/incs" -I"$HEXAGON_SDK/incs/stddef" -c "$source" -o "$object"
"${LLD:-ld.lld-18}" -shared --hash-style=sysv -T dsp.ld "$object" -o "$out"
