#!/bin/sh
# One command: build, test, tune, measure, analyse, build the paper.
set -e
sh scripts/setup.sh
g++ -std=c++17 -O3 -march=native -DNDEBUG -Iinclude -Ithird_party/pdqsort -Ithird_party/ips4o/include src/bench.cpp -o bench -latomic -ltbb
g++ -std=c++17 -O3 -march=haswell -DNDEBUG -Iinclude -Ithird_party/pdqsort -Ithird_party/ips4o/include src/bench.cpp -o bench_cg -latomic -ltbb   # valgrind has no AVX-512
./bench test
python3 scripts/prepare_flights.py
python3 scripts/run.py
python3 scripts/analyze.py
cd paper && pdflatex -interaction=batchmode main.tex && pdflatex -interaction=batchmode main.tex
