#!/bin/bash
# Fetch the authors' public HHMARL code at the commit we reproduced and apply our changes.
# usage: bash hhmarl_patch/setup_hhmarl.sh [target dir, default: HHMARL_AirCombat next to sim2sim_jax]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dst="${1:-$here/../HHMARL_AirCombat}"
sha=b300fab22ca6b30312c5e59029841434ae9dec04
if [ -e "$dst" ]; then echo "$dst already exists; remove it first" >&2; exit 1; fi
tmp="$(mktemp -d)"
curl -sSL "https://codeload.github.com/IDSIA-papers/HHMARL_AirCombat/tar.gz/$sha" | tar -xz -C "$tmp"
mv "$tmp"/HHMARL_AirCombat-* "$dst"
rmdir "$tmp"
(cd "$dst" && patch -p1 -s < "$here/hhmarl_b300fab_repro.patch")
echo "ready: $dst (IDSIA-papers/HHMARL_AirCombat $sha + our changes)"
