#!/bin/bash
#
# Tests for tizen-metrics-app/get_tv_duid.sh and the TV address it shares with deploy.sh (TD-607).
#
# Never touches a real TV, the real certs/tv_duid.txt or the real Tizen tools: each case copies the
# scripts into a temp dir, points HOME at a fake home holding stub `sdb` and `tizen`, and puts stub
# `sleep`, `ping`, `ip`, `arp` and `curl` first on PATH. The stub sdb's answers come from STUB_*
# variables; it logs its arguments to sdb.log.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
APP="${REPO_ROOT}/tizen-metrics-app"
source "${SCRIPT_DIR}/harness.sh"

THIS_TV="2DCIFS3MMTRFM"
HEX40="0123456789ABCDEF0123456789abcdef01234567"

setup() {
    W="$(mktemp -d)"
    mkdir -p "$W/app/certs" "$W/bin" "$W/home/.tizen-extension-platform/server/sdktools/data/tools" \
             "$W/home/tizen-studio/tools/ide/bin"
    cp "$APP/get_tv_duid.sh" "$APP/deploy.sh" "$APP/config.xml" "$APP/index.html" "$APP/icon.png" "$W/app/"
    cp -r "$APP/css" "$APP/js" "$W/app/"
    cp "$APP/tv_target.sh" "$W/app/" 2>/dev/null || true
    printf 'PREVIOUS' > "$W/app/certs/tv_duid.txt"
    cat > "$W/home/.tizen-extension-platform/server/sdktools/data/tools/sdb" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$W/sdb.log"
case "\$1" in
    connect) printf '%s' "\$2" > "$W/connected"; echo "connected to \$2" ;;
    devices) echo "List of devices attached"; echo "\$(cat "$W/connected" 2>/dev/null)    device    UN55DU7200DXZA" ;;
    version) echo "Smart Development Bridge version 4.2.25" ;;
    -s)
        shift 2
        case "\$1" in
            duid) printf '%b\n' "\${STUB_DUID_OUT:-error: unknown command \"duid\"}" ;;
            pull) [[ -n "\${STUB_PROBE_OUT:-}" ]] || exit 1; printf '%b\n' "\$STUB_PROBE_OUT" > "\$3" ;;
        esac ;;
esac
exit 0
STUB
    cat > "$W/home/tizen-studio/tools/ide/bin/tizen" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$W/tizen.log"
if [[ "\$1" == "package" ]]; then
    out=""; while [[ \$# -gt 0 ]]; do [[ "\$1" == "-o" ]] && out="\$2"; shift; done
    touch "\$out/ADAI Training Metrics.wgt"
fi
exit 0
STUB
    printf '#!/bin/bash\nexit 0\n' > "$W/bin/sleep"
    printf '#!/bin/bash\nexit 0\n' > "$W/bin/ping"
    printf '#!/bin/bash\nexit 0\n' > "$W/bin/arp"
    printf '#!/bin/bash\nexit 0\n' > "$W/bin/curl"
    printf '#!/bin/bash\n[[ "$1" == "neigh" && -n "${STUB_NEIGH:-}" ]] && echo "$STUB_NEIGH"\nexit 0\n' > "$W/bin/ip"
    chmod +x "$W/bin/"* "$W/home/.tizen-extension-platform/server/sdktools/data/tools/sdb" \
             "$W/home/tizen-studio/tools/ide/bin/tizen"
}
duid() {  # duid [VAR=value ...] -- [args]
    local vars=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do vars+=("$1"); shift; done
    [[ $# -gt 0 ]] && shift
    run env -u TV_IP -u TV_PORT HOME="$W/home" PATH="$W/bin:$PATH" "${vars[@]}" bash "$W/app/get_tv_duid.sh" "$@"
}
saved() { cat "$W/app/certs/tv_duid.txt"; }

t "syntax check"
run bash -n "$APP/get_tv_duid.sh"
assert_exit 0

t "this TV's 13-character DUID from sdb duid is accepted and saved"
setup
duid STUB_DUID_OUT="$THIS_TV" -- 10.1.2.3
assert_exit 0
assert_eq "$THIS_TV" "$(saved)" "tv_duid.txt holds the TV's DUID"
rm -rf "$W"

t "a 40-hex-digit DUID after a DUID: label is still accepted"
setup
duid STUB_DUID_OUT="DUID: $HEX40" -- 10.1.2.3
assert_exit 0
assert_eq "$HEX40" "$(saved)" "tv_duid.txt holds the 40-digit DUID"
rm -rf "$W"

t "the probe script's 13-character DUID is accepted when sdb duid isn't supported"
setup
duid STUB_PROBE_OUT="$THIS_TV\n    link/ether 8c:ea:48:12:34:56 brd ff:ff:ff:ff:ff:ff" -- 10.1.2.3
assert_exit 0
assert_eq "$THIS_TV" "$(saved)" "tv_duid.txt holds the probed DUID"
rm -rf "$W"

t "sdb's error text isn't taken for a DUID"
setup
duid STUB_DUID_OUT="error: unknown command duid\nclosed" -- 10.1.2.3
assert_eq "PREVIOUS" "$(saved)" "tv_duid.txt is unchanged"
assert_ne 0 "$RUN_CODE" "no DUID found exits non-zero"
rm -rf "$W"

t "a MAC-derived guess is printed but never saved"
setup
duid STUB_NEIGH="10.1.2.3 dev eth0 lladdr 8c:ea:48:12:34:56 REACHABLE" -- 10.1.2.3
assert_ne 0 "$RUN_CODE" "only a guess exits non-zero"
assert_eq "PREVIOUS" "$(saved)" "tv_duid.txt is unchanged"
assert_contains "guess"
assert_not_contains "Written to"
rm -rf "$W"

t "the TV address comes from TV_IP when no argument is given"
setup
duid TV_IP=10.9.8.7 STUB_DUID_OUT="$THIS_TV" --
assert_exit 0
grep -q "^connect 10.9.8.7$" "$W/sdb.log" && pass || fail "sdb connected to $(head -1 "$W/sdb.log")"
rm -rf "$W"

t "get_tv_duid.sh and deploy.sh default to the same TV"
setup
duid STUB_DUID_OUT="$THIS_TV" --
DUID_TARGET="$(cat "$W/connected" 2>/dev/null)"
rm -f "$W/connected"
run env -u TV_IP -u TV_PORT HOME="$W/home" PATH="$W/bin:$PATH" ADAI_STAGE_DIR="$W/stage" ADAI_WGT_DIR="$W/wgt" \
    bash "$W/app/deploy.sh" --no-launch
assert_exit 0
DEPLOY_TARGET="$(cat "$W/connected" 2>/dev/null)"
assert_ne "" "$DEPLOY_TARGET" "deploy.sh connected somewhere"
assert_eq "${DEPLOY_TARGET%%:*}" "${DUID_TARGET%%:*}" "both scripts' default address"
rm -rf "$W"

t "deploy.sh takes the TV address from TV_IP"
setup
run env HOME="$W/home" PATH="$W/bin:$PATH" ADAI_STAGE_DIR="$W/stage" ADAI_WGT_DIR="$W/wgt" TV_IP=10.9.8.7 \
    bash "$W/app/deploy.sh" --no-launch
assert_exit 0
assert_eq "10.9.8.7:26101" "$(cat "$W/connected" 2>/dev/null)" "deploy.sh's sdb target"
grep -q "^install -s 10.9.8.7:26101 " "$W/tizen.log" && pass || fail "tizen install: $(grep install "$W/tizen.log")"
rm -rf "$W"

harness_report
