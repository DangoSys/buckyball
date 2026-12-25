#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [ -z "${IN_NIX_SHELL:-}" ]; then
  exec nix develop --command bash "$PWD/install.sh"
fi

# The Nix setup initializes all direct submodules, including Berth.
./scripts/nix/build-all.sh
./service/install.sh
