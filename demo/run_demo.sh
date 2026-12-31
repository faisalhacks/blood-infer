#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DEMO_DIR/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Build and run against the live blood-infer library sources without altering
# the root library package (keeps root `blood lint` in strict library mode).
cp "$ROOT_DIR/lib.blood" "$ROOT_DIR/quant.blood" "$ROOT_DIR/ops.blood" "$ROOT_DIR/transformer.blood" "$ROOT_DIR/package.lock" "$TMP_DIR/"
cp "$DEMO_DIR/main.blood" "$TMP_DIR/demo_main.blood"

cat > "$TMP_DIR/package.blood" <<'EOF'
Package {
    name: "blood_infer"
    version: "0.1.0"
    entry: "blood_infer.main"
    deps: [Dep { name: "verify", source: .Blood }]
}
EOF

# Keep demo_main inside the blood_infer namespace in the temp build dir.
sed -i 's/^namespace blood_infer_demo/namespace blood_infer/' "$TMP_DIR/demo_main.blood"
sed -i 's/blood_infer\.//g' "$TMP_DIR/demo_main.blood"

export PATH="$HOME/.blood/bin:$PATH"
(cd "$TMP_DIR" && blood run --release)
