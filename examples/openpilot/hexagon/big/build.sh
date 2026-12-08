#!/bin/bash
# build.sh [OUT.dsp]: build the DSP program of the big driving model, with the driver monitoring model of ../dsp. Needs the same tools as ../dsp/build.sh.
set -eu
out=$(realpath "${1:-$(dirname "$0")/big.dsp}"); cd "$(dirname "$0")"; objects=$(mktemp -d)
# The Hexagon compiler orders instructions by memory address. Fixed addresses make the build reproducible.
compile() {
  setarch -R "${CC:-clang-18}" --target=hexagon -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -O3 -fno-builtin -ffreestanding -fno-stack-protector -fPIC -Wall \
    -Wno-unused-function -I../dsp -I../dsp/include -I"${HEXAGON_SDK:?}/incs" -I"$HEXAGON_SDK/incs/stddef" "$@"
}
compile -ffp-contract=off -c big.c -o "$objects/big.o"
compile -DSHARED -c ../dsp/model.c -o "$objects/model.o"
"${LLD:-ld.lld-18}" -shared --hash-style=sysv -T ../dsp/dsp.ld "$objects/big.o" "$objects/model.o" -o "$out"
rm -r "$objects"
