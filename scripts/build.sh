#!/bin/sh
# Direct compiler build for machines where CMake is not wanted.
# usage: scripts/build.sh [release|san] [output directory]
set -eu
cd "$(dirname "$0")/.."
mode=${1:-release}
out=${2:-build/$mode}
CXX=${CXX:-c++}
flags="-std=c++20 -ffp-contract=off -Wall -Wextra -Wshadow -Iinclude -Isrc -pthread"
case $mode in
  release) flags="$flags -O2" ;;
  san) flags="$flags -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
link=""
[ "$(uname)" = Darwin ] && link="-Wl,-adhoc_codesign"
mkdir -p "$out"
stamp() { find include src tests -newer "$1" \( -name '*.hpp' -o -name '*.inc' \) -type f | head -1; }
compile() {
  obj="$out/$(echo "$1" | tr / _).o"
  if [ ! -e "$obj" ] || [ "$1" -nt "$obj" ] || [ -n "$(stamp "$obj")" ]; then
    $CXX $flags -c "$1" -o "$obj" || { rm -f "$obj"; exit 1; }
  fi
}
n=0
pids=""
for f in src/*.cpp cli/*.cpp tests/*.cpp; do
  compile "$f" & pids="$pids $!"
  n=$((n + 1))
  if [ $((n % ${JOBS:-4})) -eq 0 ]; then
    for p in $pids; do wait "$p"; done
    pids=""
  fi
done
for p in $pids; do wait "$p"; done
$CXX $flags $link -o "$out/orbitalis" "$out"/src_*.o "$out"/cli_*.o
for t in tests/test_*.cpp tests/bench.cpp; do
  [ -e "$t" ] || continue
  name=$(basename "$t" .cpp)
  $CXX $flags $link -o "$out/$name" "$out"/src_*.o "$out/tests_$name.cpp.o"
done
