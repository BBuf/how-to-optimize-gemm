#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(uname -m)" in
  x86_64) arch=x86; versions=(6 8 10 11 12 13) ;;
  arm64|aarch64) arch=armv8a; versions=(6 8 10 11 13) ;;
  *) echo "Supported hosts: x86-64 and AArch64." >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for version in "${versions[@]}"; do
  name=MMult_4x4_$version
  "${CC:-cc}" -O2 -std=gnu11 -I"$arch/src" "-DKERNEL_HEADER=\"$name.h\"" \
    "-DKERNEL=MY_$name" tests/blocked_strides.c -o "$tmp/check"
  "$tmp/check"
  echo "Passed $arch/$name"
done
