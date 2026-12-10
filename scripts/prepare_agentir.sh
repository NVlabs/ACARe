#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Apply the reviewed AgentIR adaptations to the pinned public checkout.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/.." && pwd)
AGENTIR="${1:-${ACAR_AGENTIR:-$REPO/external/AgentIR}}"
BASE=9102796661c0cbc4e6c8c0a9d9bcaca667a8345b
[ "$(git -C "$AGENTIR" rev-parse HEAD)" = "$BASE" ] || {
    echo "AgentIR must be at the pinned public commit $BASE; preserve other checkouts separately." >&2
    exit 1
}
PATCHES=("$REPO/patches/agentir/0001-faiss-runtime.patch"
         "$REPO/patches/agentir/0002-retrieved-docids.patch"
         "$REPO/patches/agentir/0003-import-dense-model.patch")
if git -C "$AGENTIR" apply --reverse --check "${PATCHES[@]}" 2>/dev/null; then
    echo "AgentIR patches are already applied."
    exit 0
fi
git -C "$AGENTIR" diff --quiet HEAD -- || {
    echo "AgentIR has local changes; refusing to modify it. Preserve them before preparing a clean checkout." >&2
    exit 1
}
# Check the complete patch set before writing; no download or model execution is involved.
git -C "$AGENTIR" apply --check "${PATCHES[@]}"
git -C "$AGENTIR" apply "${PATCHES[@]}"
echo "Applied the AgentIR adaptations. The submodule is intentionally modified."
