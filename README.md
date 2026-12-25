# Sorting in Practice

Team: Abdelrahman Ahmed Helmy Mohamed Qalawa, Amr Mostafa Mohamed Draz

## Run everything (Ubuntu 24.04)
    sudo apt-get install g++ git libboost-dev libtbb-dev valgrind python3-scipy python3-matplotlib python3-pandas python3-pip texlive-full
    pip install --break-system-packages pyarrow
    sh run_all.sh

`run_all.sh` builds, tests, tunes, measures, and rebuilds `paper/main.pdf`.
Measurements go to `results/`. The run is resumable: delete `results/` to measure from scratch.
`results_reference/` holds the raw numbers behind the draft paper (our Google Colab run).

Real keys: `scripts/prepare_flights.py` (run automatically) downloads 3M flight records.
Optional SOSD data: `sh scripts/download_sosd.sh`, then delete `results/` and run again.

## Layout
- `include/algos.hpp`  our quicksort and LSD radix sort
- `src/bench.cpp`      inputs, correctness tests, timing
- `scripts/`           setup, experiment driver, analysis
- `paper/`             LIPIcs source; tables and plots in `paper/generated/`

Note: tables and plots update automatically, but numbers written in the paper's text do not.
