#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results
exe="$(mktemp)"
trap 'rm -f "$exe"' EXIT
g++ -std=c++17 -O3 -march=native src/enumerate.cpp -o "$exe"
for s in "3 3 3" "9 3 1" "27 1 1"; do set -- $s; "$exe" "$1" "$2" "$3" > "results/exact_${1}x${2}x${3}.csv"; done
g++ -std=c++17 -O3 -march=native src/bounded.cpp -o "$exe"
"$exe" > results/bounded.csv
