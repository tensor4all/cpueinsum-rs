#!/usr/bin/env bash
# The dtype-trim guard (#104, #108), shared by CI (`trim` in ci.yml) and a local run.
#
#   .github/scripts/check-dtype-trim.sh [--build] [dtype-f64 dtype-c64 ...]
#
# For each consumer crate (`cpueinsum`, `cpueinsum-blas`) and each requested dtype
# (default: dtype-f64 dtype-c64) it writes a scratch consumer *outside* the workspace
# that depends on that crate with `default-features = false, features = [dtype]`. Only
# its own requests are resolution roots, so `-capi`/`-bench`/`-replay` cannot unify the
# other families back on: this is the graph a downstream user gets. Then, from
# `cargo tree`:
#
#   1. `cpueinsum` (and `cpueinsum-blas`) select exactly the requested `dtype-*`;
#      `tcontract` and `tcontract-kernel` select it plus its implied real family
#      (their `dtype-c64` implies `dtype-f64`, `dtype-c32` implies `dtype-f32`).
#   2. No package in the graph has a feature of the foreign families enabled
#      (`dtype-f32`/`dtype-c32` for an f64/c64 build, and the reverse).
#   3. No package of the foreign families (`*-f32`/`*-c32`, ...) is in the graph
#      outside `colmat`. `colmat` 0.35 (faer, a non-optional dependency of tcontract
#      0.21 and tcontract-exec 0.16) depends unconditionally on `t4a-gemm` and
#      `nano-gemm`, which pull every per-dtype GEMM crate and offer no feature to
#      drop one. That residue is printed as a warning, not a failure, until colmat
#      gates it; any other foreign-family package fails the check.
#
# `--build` also builds each consumer (into the workspace `target/`).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cargo=${CARGO:-cargo}
build=0
dtypes=()
for arg in "$@"; do
  case "$arg" in
    --build) build=1 ;;
    dtype-f64 | dtype-f32 | dtype-c64 | dtype-c32) dtypes+=("$arg") ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
[ ${#dtypes[@]} -gt 0 ] || dtypes=(dtype-f64 dtype-c64)

# Annotations GitHub renders; plain prefixes elsewhere.
if [ -n "${GITHUB_ACTIONS:-}" ]; then err='::error::'; warn='::warning::'; else err='error: '; warn='warning: '; fi

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0

for dtype in "${dtypes[@]}"; do
  case "$dtype" in
    dtype-f64) implied="dtype-f64"; foreign='f32|c32' ;;
    dtype-c64) implied="dtype-c64 dtype-f64"; foreign='f32|c32' ;;
    dtype-f32) implied="dtype-f32"; foreign='f64|c64' ;;
    dtype-c32) implied="dtype-c32 dtype-f32"; foreign='f64|c64' ;;
  esac
  implied=$(tr ' ' '\n' <<<"$implied" | sort | tr '\n' ' ')

  for consumer in cpueinsum cpueinsum-blas; do
    dir="$scratch/$consumer-$dtype"
    mkdir -p "$dir/src"
    : >"$dir/src/lib.rs"
    cat >"$dir/Cargo.toml" <<EOF
[package]
name = "trim-check"
version = "0.0.0"
edition = "2021"

[dependencies]
$consumer = { path = "$root/crates/$consumer", default-features = false, features = ["$dtype"] }
EOF
    # The workspace lock, so the check sees the versions the workspace pins.
    cp "$root/Cargo.lock" "$dir/Cargo.lock"
    tree() { "$cargo" tree --manifest-path "$dir/Cargo.toml" --prefix none "$@"; }
    label="$consumer[$dtype]"

    if [ "$build" = 1 ]; then
      "$cargo" build --manifest-path "$dir/Cargo.toml" --target-dir "$root/target"
    fi

    # "<package> feature \"<feature>\"" pairs: every enabled feature node is
    # printed at least once in the forward tree.
    features=$(tree -e features | sed -n 's/^\([^ ]*\) feature "\([^"]*\)".*/\1 \2/p' | sort -u)

    # 1. The dtype each tcontract-stack crate selects.
    for crate in cpueinsum cpueinsum-blas tcontract tcontract-kernel; do
      case "$crate" in
        cpueinsum-blas) [ "$consumer" = cpueinsum-blas ] || continue; expected="$dtype " ;;
        cpueinsum) expected="$dtype " ;;
        *) expected="$implied" ;;
      esac
      selected=$(awk -v c="$crate" '$1 == c && $2 ~ /^dtype-/ { print $2 }' <<<"$features" | sort | tr '\n' ' ')
      echo "$label: $crate selects ${selected:-<none>}"
      if [ "$selected" != "$expected" ]; then
        echo "${err}$label: $crate selects '${selected:-<none>}', expected '${expected% }'"
        fail=1
      fi
    done

    # 2. No foreign-family feature anywhere in the graph.
    leaked=$(grep -E "[ _-]($foreign)\$" <<<"$features" || true)
    if [ -n "$leaked" ]; then
      echo "${err}$label: foreign-family features enabled: $(tr '\n' ';' <<<"$leaked")"
      fail=1
    else
      echo "$label: no ($foreign) feature enabled anywhere"
    fi

    # 3. No foreign-family package outside colmat; colmat's residue is reported.
    packages() { tree -e normal,build "$@" | sed 's/ (\*)$//; s/ (proc-macro)$//' | awk '{ print $1 }' | sort -u; }
    outside=$(packages --prune colmat | grep -E "[_-]($foreign)\$" || true)
    if [ -n "$outside" ]; then
      echo "${err}$label: foreign-family packages outside colmat: $(tr '\n' ' ' <<<"$outside")"
      fail=1
    else
      echo "$label: no ($foreign) package outside colmat"
    fi
    # What is left is, by construction, reachable only through colmat (the pruned
    # graph above has none of it). Name it and the chain, once per label.
    residue=$(comm -13 <(sort -u <<<"$(packages --prune colmat)") <(sort -u <<<"$(packages)") | grep -E "[_-]($foreign)\$" || true)
    if [ -n "$residue" ]; then
      echo "${warn}$label: not trimmed, $(tr '\n' ' ' <<<"$residue")stay in the graph only via colmat -> t4a-gemm/nano-gemm (no dtype features there); their ${foreign//|/\/} kernels are still compiled"
    fi
  done
done

exit "$fail"
