#!/bin/sh
# Build the optional C refinement accelerator next to this script.
# Works on Linux and in Termux (clang). Without it, VisionGraph uses
# the identical Python refinement.
set -e
cd "$(dirname "$0")"
cc -O2 -shared -fPIC -o librefine.so refine.c -lm
echo "built native/librefine.so"
