#!/usr/bin/env bash
set -euo pipefail
unset -f cargo 2>/dev/null || true
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fixture="$tmp/repo with spaces"; fake_bin="$tmp/bin"
mkdir -p "$fixture/scripts/lib" "$fake_bin"
cp "$repo_root/scripts/install_release.sh" "$fixture/scripts/"
printf '%s\n' 'jcode_configure_path() { :; }' > "$fixture/scripts/lib/configure_path.sh"
printf '%s\n' '[workspace]' > "$fixture/Cargo.toml"
cat > "$fake_bin/git" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  *"rev-parse --show-toplevel"*) printf '%s\n' "$TEST_REPO" ;;
  *"rev-parse --git-dir"*) printf '%s\n' .git ;;
  *"rev-parse --short HEAD"*) printf '%s\n' abc123def ;;
  *"log -1 --format=%ci"*) printf '%s\n' '2026-08-09 20:00:00 +0000' ;;
  *"status --porcelain"*) [[ "${TEST_DIRTY:-0}" == 1 ]] && printf '%s\n' ' M file' ;;
  *) exit 1 ;;
esac
EOF
cat > "$fake_bin/cargo" <<'EOF'
#!/usr/bin/env bash
test "${JCODE_BUILD_GIT_HASH:-}" = abc123def
test "${JCODE_BUILD_GIT_DATE:-}" = '2026-08-09 20:00:00 +0000'
test "${JCODE_BUILD_GIT_DIRTY:-}" = "${TEST_DIRTY:-0}"
mkdir -p "$TEST_REPO/target/release"
cat > "$TEST_REPO/target/release/jcode" <<BIN
#!/usr/bin/env bash
if [[ "\${1:-}" == --version ]]; then printf '%s\\n' 'jcode v0.0.0-dev (${TEST_BINARY_HASH:-$JCODE_BUILD_GIT_HASH}, dirty)'; fi
BIN
chmod +x "$TEST_REPO/target/release/jcode"
EOF
chmod +x "$fake_bin/git" "$fake_bin/cargo"
run_install() {
  # Self-dev sessions export a `cargo` shell function that reroutes to the real
  # scripts/dev_cargo.sh. Unset it so the fixture's fake cargo on PATH is the
  # binary the installer actually runs.
  env -u 'BASH_FUNC_cargo%%' \
    HOME="$tmp/home" PATH="$fake_bin:/usr/bin:/bin" TEST_REPO="$fixture" JCODE_RELEASE_PROFILE=release \
    JCODE_INSTALL_DIR="$tmp/launcher" JCODE_SKIP_SERVER_RELOAD=1 "$fixture/scripts/install_release.sh"
}
TEST_DIRTY=1 run_install >/dev/null
test -x "$tmp/home/.jcode/builds/versions/abc123def-dirty/jcode"
test "$(cat "$tmp/home/.jcode/builds/current-version")" = abc123def-dirty
rm -rf "$tmp/home" "$tmp/launcher"
if TEST_BINARY_HASH=stale999 TEST_DIRTY=0 run_install >"$tmp/out" 2>"$tmp/err"; then
  echo "installer accepted a binary with stale metadata" >&2; exit 1
fi
grep -Fq 'does not report expected git identity: (abc123def)' "$tmp/err"
test ! -e "$tmp/home/.jcode/builds/current-version"

# The installer must route the build through scripts/dev_cargo.sh when the
# checkout provides it. Plain `cargo build` uses one job per core and lets a
# cold build exceed available memory on small machines, where the kernel then
# SIGKILLs rustc.
wrapper_repo="$tmp/wrapper-repo"
mkdir -p "$wrapper_repo/scripts/lib"
cp "$repo_root/scripts/install_release.sh" "$wrapper_repo/scripts/"
printf '%s\n' 'jcode_configure_path() { :; }' > "$wrapper_repo/scripts/lib/configure_path.sh"
printf '%s\n' '[workspace]' > "$wrapper_repo/Cargo.toml"
cat > "$wrapper_repo/scripts/dev_cargo.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" > "$TEST_WRAPPER_ARGS"
test "${JCODE_BUILD_GIT_HASH:-}" = abc123def
test "${JCODE_BUILD_GIT_DIRTY:-}" = 0
mkdir -p "$TEST_REPO/target/release"
cat > "$TEST_REPO/target/release/jcode" <<BIN
#!/usr/bin/env bash
if [[ "\${1:-}" == --version ]]; then printf '%s\\n' 'jcode v0.0.0-dev (abc123def)'; fi
BIN
chmod +x "$TEST_REPO/target/release/jcode"
EOF
chmod +x "$wrapper_repo/scripts/dev_cargo.sh"
env -u 'BASH_FUNC_cargo%%' HOME="$tmp/wrapper-home" PATH="$fake_bin:/usr/bin:/bin" \
  TEST_REPO="$wrapper_repo" TEST_WRAPPER_ARGS="$tmp/wrapper-args" \
  JCODE_RELEASE_PROFILE=release JCODE_INSTALL_DIR="$tmp/wrapper-launcher" \
  JCODE_SKIP_SERVER_RELOAD=1 "$wrapper_repo/scripts/install_release.sh" >/dev/null
grep -Fq "build --profile release --manifest-path $wrapper_repo/Cargo.toml" "$tmp/wrapper-args"
test -x "$tmp/wrapper-home/.jcode/builds/versions/abc123def/jcode"
echo "install_release metadata regression test passed"
