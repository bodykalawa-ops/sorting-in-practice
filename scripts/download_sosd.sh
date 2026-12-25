#!/bin/sh
# Real SOSD keys (several GB; needs wget, zstd). Run from the project root. NOT tested by the draft's author.
set -e
[ -d third_party/SOSD ] || git clone -q https://github.com/learnedsystems/SOSD third_party/SOSD
(cd third_party/SOSD && ./scripts/download.sh)
mkdir -p data && mv third_party/SOSD/data/*_uint32 third_party/SOSD/data/*_uint64 data/
