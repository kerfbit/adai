#!/bin/bash
#
# Tests for roku-metrics-app/deploy.sh (TD-608).
#
# Never touches a real Roku or the real roku-metrics-app/.roku_dev_password: each case copies the app into a
# temp dir and puts a stub `curl` first on PATH. The stub logs its arguments (curl.log, one call per line) and
# what it read on standard input (curl.stdin), keeps a copy of the uploaded archive (uploaded.zip), and answers
# from STUB_* variables: the installer's HTTP status and body, and ECP's launch status. Every case sets
# ADAI_ROKU_STAGE_DIR, so nothing is written under /tmp's default staging directory.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
APP="${REPO_ROOT}/roku-metrics-app"
source "${SCRIPT_DIR}/harness.sh"

PW='s3cr3t-Pa55'
PW_ODD='a"b\c d'          # a quote, a backslash and a space: curl's config syntax must escape them

setup() {
    W="$(mktemp_dir)"
    mkdir -p "$W/bin" "$W/stage"
    cp -r "$APP" "$W/app"
    rm -f "$W/app/.roku_dev_password"
    cat > "$W/bin/curl" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$W/curl.log"
url=""; for a in "\$@"; do case "\$a" in http://*) url="\$a" ;; archive=@*) cp "\${a#archive=@}" "$W/uploaded.zip" ;; esac; done
if [[ " \$* " == *" --config - "* || " \$* " == *" -K - "* ]]; then cat >> "$W/curl.stdin"; fi
case "\$url" in
    *plugin_install*) printf '%s\n%s' "\${STUB_INSTALL_BODY:-<font color=\"red\">Install Success.</font>}" "\${STUB_INSTALL_CODE:-200}" ;;
    *:8060/launch/dev) printf '%s' "\${STUB_LAUNCH_CODE:-200}" ;;
    *) printf '000'; exit 7 ;;
esac
exit 0
STUB
    chmod +x "$W/bin/curl"
}
deploy() {  # deploy [VAR=value ...] -- [args]
    local vars=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do vars+=("$1"); shift; done
    [[ $# -gt 0 ]] && shift
    run env -u ROKU_IP -u ROKU_DEV_PASSWORD PATH="$W/bin:$PATH" ADAI_ROKU_STAGE_DIR="$W/stage" "${vars[@]}" \
        bash "$W/app/deploy.sh" "$@"
}
calls() { [[ -f "$W/curl.log" ]] && wc -l < "$W/curl.log" | tr -d ' ' || echo 0; }
log_has() { grep -qF -- "$1" "$W/curl.log" 2>/dev/null; }
check() {  # check DESCRIPTION COMMAND... -- passes when COMMAND succeeds
    local what="$1"; shift
    if "$@"; then pass; else fail "$what"; fi
}

t "syntax check"
run bash -n "$APP/deploy.sh"
assert_exit 0
run bash -n "$APP/roku_target.sh"
assert_exit 0

t "the default Roku is the owner's TV, and the environment overrides it"
run env -u ROKU_IP bash -c "source '$APP/roku_target.sh'; echo \$ROKU_IP"
assert_eq "192.168.1.35" "$RUN_OUT"
run env ROKU_IP=10.9.8.7 bash -c "source '$APP/roku_target.sh'; echo \$ROKU_IP"
assert_eq "10.9.8.7" "$RUN_OUT"

t "no password: refuses before any request, and says where to put one"
setup
deploy
assert_exit 2
assert_contains "ROKU_DEV_PASSWORD"
assert_contains ".roku_dev_password"
assert_eq 0 "$(calls)" "curl was not called"

t "a password file others can read is refused"
setup
printf '%s\n' "$PW" > "$W/app/.roku_dev_password"
chmod 644 "$W/app/.roku_dev_password"
deploy
assert_exit 2
assert_contains "chmod 600"
assert_eq 0 "$(calls)" "curl was not called"
assert_not_contains "$PW"

t "installs with the password from the environment, then launches over ECP"
setup
deploy ROKU_DEV_PASSWORD="$PW"
assert_exit 0
assert_contains "Install Success"
assert_contains "Launched"
check "the installer was called at the default address" log_has "http://192.168.1.35/plugin_install"
check "it used digest auth" log_has "--digest"
check "the app was launched over ECP" log_has "http://192.168.1.35:8060/launch/dev"
assert_eq 2 "$(calls)" "one install and one launch"
check "the password is not in curl's arguments" bash -c "! grep -qF -- '$PW' '$W/curl.log'"
check "the password reached curl on standard input" grep -qF -- "rokudev:$PW" "$W/curl.stdin"
assert_not_contains "$PW"

t "the uploaded zip holds the app and nothing else"
check "an archive was uploaded" test -s "$W/uploaded.zip"
listing="$(unzip -Z1 "$W/uploaded.zip" 2>/dev/null | grep -v '/$' | sort)"
expected="$(cd "$W/app" && find manifest source components images -type f | sort)"
assert_eq "$expected" "$listing" "zip contents"
check "the manifest is at the zip's root" bash -c "unzip -Z1 '$W/uploaded.zip' | grep -qx manifest"
check "no password file, script or README in it" bash -c "! unzip -Z1 '$W/uploaded.zip' | grep -qE 'roku_dev_password|deploy\.sh|roku_target\.sh|README'"
check "the zip was built in ADAI_ROKU_STAGE_DIR" bash -c "ls '$W/stage'/*.zip >/dev/null 2>&1"

t "the password file (mode 600) is used, and its newline isn't part of the password"
setup
printf '%s\n' "$PW" > "$W/app/.roku_dev_password"
chmod 600 "$W/app/.roku_dev_password"
deploy
assert_exit 0
check "the password from the file reached curl" grep -qxF -- "user = \"rokudev:$PW\"" "$W/curl.stdin"

t "a password with a quote, a backslash and a space is escaped for curl's config"
setup
deploy ROKU_DEV_PASSWORD="$PW_ODD"
assert_exit 0
check "escaped in the config line" grep -qxF -- 'user = "rokudev:a\"b\\c d"' "$W/curl.stdin"

t "a wrong password (401) fails without launching"
setup
deploy ROKU_DEV_PASSWORD="$PW" STUB_INSTALL_CODE=401 STUB_INSTALL_BODY="Unauthorized"
assert_exit 1
assert_contains "password"
check "no launch after a failed install" bash -c "! grep -qF ':8060/launch' '$W/curl.log'"

t "an installer reply that isn't a success fails without launching"
setup
deploy ROKU_DEV_PASSWORD="$PW" STUB_INSTALL_BODY="Install Failure: Compilation Failed."
assert_exit 1
assert_contains "Install Failure: Compilation Failed."
check "no launch after a failed install" bash -c "! grep -qF ':8060/launch' '$W/curl.log'"

t "the same package again counts as installed"
setup
deploy ROKU_DEV_PASSWORD="$PW" STUB_INSTALL_BODY="Identical to previous version -- not replacing."
assert_exit 0
check "it still launches" log_has ":8060/launch/dev"

t "--no-launch installs only"
setup
deploy ROKU_DEV_PASSWORD="$PW" -- --no-launch
assert_exit 0
assert_eq 1 "$(calls)" "only the install request"

t "ROKU_IP from the environment is the address used"
setup
deploy ROKU_DEV_PASSWORD="$PW" ROKU_IP=10.9.8.7
assert_exit 0
check "installer at the override" log_has "http://10.9.8.7/plugin_install"
check "launch at the override" log_has "http://10.9.8.7:8060/launch/dev"

t "ECP refusing the launch (limited mode) is explained, and the install still counts"
setup
deploy ROKU_DEV_PASSWORD="$PW" STUB_LAUNCH_CODE=403
assert_exit 0
assert_contains "Control by mobile apps"

t "an unknown option is refused"
setup
deploy ROKU_DEV_PASSWORD="$PW" -- --bogus
assert_exit 2
assert_eq 0 "$(calls)" "curl was not called"

harness_report
exit $?
