#!/bin/sh
# Ubuntu 24.04:  sudo apt-get install g++ libboost-dev libtbb-dev valgrind python3-scipy python3-matplotlib python3-pandas texlive-full git
set -e
mkdir -p third_party && cd third_party
get() { [ -d "$2" ] || { git clone -q "$1" "$2" && git -C "$2" checkout -q "$3"; }; }
get https://github.com/orlp/pdqsort pdqsort b1ef26a55cdb60d236a5cb199c4234c704f46726
get https://github.com/ips4o/ips4o ips4o 1ceaeda624fb098b0be499a26412af1654cdc8e6
