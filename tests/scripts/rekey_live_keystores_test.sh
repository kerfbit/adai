#!/bin/bash
#
# Tests for tizen-metrics-app/certs/rekey_live_keystores.sh (TD-602).
#
# Never touches real keystores or the real Tizen profile: each case makes throwaway PKCS#12
# keystores (legacy encryption, a test password) in a temp dir, a fake profiles.xml, and a stub
# `tizen` that records its arguments and fakes `package`.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TARGET="${REPO_ROOT}/tizen-metrics-app/certs/rekey_live_keystores.sh"
source "${SCRIPT_DIR}/harness.sh"

OLD="old-test-password"

make_p12() {  # make_p12 <path> <password> <cn>
    local d; d="$(mktemp -d)"
    openssl req -x509 -newkey rsa:2048 -nodes -keyout "$d/k" -out "$d/c" -days 2 -subj "/CN=$3" 2>/dev/null
    PW="$2" openssl pkcs12 -export -legacy -keypbe PBE-SHA1-3DES -certpbe PBE-SHA1-3DES -macalg sha1 \
        -inkey "$d/k" -in "$d/c" -name "$3" -passout env:PW -out "$1"
    rm -rf "$d"
}
opens() { PW="$2" openssl pkcs12 -legacy -in "$1" -noout -passin env:PW 2>/dev/null; }
pubkey() {
    PW="$2" openssl pkcs12 -legacy -in "$1" -clcerts -nokeys -passin env:PW 2>/dev/null \
        | openssl x509 -noout -pubkey | openssl pkey -pubin -outform DER | sha256sum | cut -d' ' -f1
}

# setup [active|inactive] [package-ok|package-fails] [dist password]
setup() {
    W="$(mktemp -d)"
    mkdir -p "$W/author" "$W/dist" "$W/bin"
    make_p12 "$W/author/auth.p12" "$OLD" "Test Author"
    make_p12 "$W/dist/distributor.p12" "${3:-$OLD}" "Test Distributor"
    if [[ "$1" == "active" ]]; then
        echo '<profiles active="ADAI Samsung"><profile name="ADAI Samsung"/></profiles>' > "$W/profiles.xml"
    else
        echo '<profiles active="Other"><profile name="ADAI Samsung"/></profiles>' > "$W/profiles.xml"
    fi
    cat > "$W/bin/tizen" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$W/tizen.log"
if [[ "\$1" == "package" ]]; then
    [[ "$2" == "package-fails" ]] && exit 1
    out=""; while [[ \$# -gt 0 ]]; do [[ "\$1" == "-o" ]] && out="\$2"; shift; done
    touch "\$out/test.wgt"
fi
exit 0
STUB
    chmod +x "$W/bin/tizen"
    AUTHOR_KEY="$(pubkey "$W/author/auth.p12" "$OLD")"
    DIST_KEY="$(pubkey "$W/dist/distributor.p12" "${3:-$OLD}")"
    SUM_BEFORE="$(cat "$W/author/auth.p12" "$W/dist/distributor.p12" "$W/profiles.xml" | sha256sum)"
}
rekey() {  # rekey <stdin text>
    run bash -c "printf '$1' | AUTHOR_P12='$W/author/auth.p12' DIST_P12='$W/dist/distributor.p12' \
        PROFILES_XML='$W/profiles.xml' TIZEN='$W/bin/tizen' bash '$TARGET'"
}

t "syntax check"
run bash -n "$TARGET"
assert_exit 0

t "re-encrypts both keystores under one new password, same keys, and re-adds the active profile"
setup active package-ok
rekey "$OLD\n"
assert_exit 0
NEW="$(cat "$W/author/auth.pwd" 2>/dev/null)"
assert_eq "24" "${#NEW}" "a 24-character password in auth.pwd"
assert_eq "$NEW" "$(cat "$W/dist/distributor.pwd" 2>/dev/null)" "the same password in distributor.pwd"
opens "$W/author/auth.p12" "$OLD" && assert_eq "no" "yes" "the old password must no longer open the author keystore"
opens "$W/author/auth.p12" "$NEW" || assert_eq "opens" "no" "the new password opens the author keystore"
opens "$W/dist/distributor.p12" "$NEW" || assert_eq "opens" "no" "the new password opens the distributor keystore"
assert_eq "$AUTHOR_KEY" "$(pubkey "$W/author/auth.p12" "$NEW")" "the author key is unchanged"
assert_eq "$DIST_KEY" "$(pubkey "$W/dist/distributor.p12" "$NEW")" "the distributor key is unchanged"
assert_eq "600" "$(stat -c %a "$W/author/auth.pwd")" "the password file is mode 600"
case "$RUN_OUT" in *"$NEW"*) assert_eq "not printed" "printed" "the new password must never be printed" ;; esac
grep -q -- "security-profiles add -n ADAI Samsung -A -a $W/author/auth.p12" "$W/tizen.log" \
    || assert_eq "add with -A" "$(grep 'security-profiles add' "$W/tizen.log")" "the profile is re-added, active"
grep -q -- "-d $W/dist/distributor.p12" "$W/tizen.log" || assert_eq "with -d" "missing" "with the distributor keystore"
grep -q "^package -t wgt -s ADAI Samsung" "$W/tizen.log" || assert_eq "package check" "missing" "a test package is signed"
assert_eq "0" "$(find "$W" -name '*.bak-*' | wc -l)" "no backups left (they open with the old password)"
rm -rf "$W"

t "a profile that wasn't active isn't made active"
setup inactive package-ok
rekey "$OLD\n"
assert_exit 0
grep -q -- " -A " "$W/tizen.log" && assert_eq "no -A" "-A" "the profile must not be made active"
rm -rf "$W"

t "a distributor keystore with its own password asks for it"
setup active package-ok "dist-other-pw"
rekey "$OLD\ndist-other-pw\n"
assert_exit 0
opens "$W/dist/distributor.p12" "$(cat "$W/dist/distributor.pwd")" || assert_eq "opens" "no" "re-encrypted with the new password"
rm -rf "$W"

t "a keystore's CA chain is kept"
setup active package-ok
d="$(mktemp -d)"
openssl req -x509 -newkey rsa:2048 -nodes -keyout "$d/cak" -out "$d/ca" -days 2 -subj "/CN=Test CA" 2>/dev/null
PW="$OLD" openssl pkcs12 -legacy -in "$W/dist/distributor.p12" -nodes -passin env:PW -out "$d/p.pem" 2>/dev/null
PW="$OLD" openssl pkcs12 -export -legacy -keypbe PBE-SHA1-3DES -certpbe PBE-SHA1-3DES -macalg sha1 \
    -in "$d/p.pem" -certfile "$d/ca" -passout env:PW -out "$W/dist/distributor.p12"
rm -rf "$d"
rekey "$OLD\n"
assert_exit 0
certs="$(PW="$(cat "$W/dist/distributor.pwd")" openssl pkcs12 -legacy -in "$W/dist/distributor.p12" -nokeys -passin env:PW 2>/dev/null | grep -c 'BEGIN CERTIFICATE')"
assert_eq "2" "$certs" "the distributor certificate and its CA"
rm -rf "$W"

t "a wrong password changes nothing"
setup active package-ok
rekey "wrong-password\n"
assert_contains "doesn't open the author keystore"
[[ "$RUN_CODE" -ne 0 ]] || assert_eq "non-zero" "0" "exit status"
assert_eq "$SUM_BEFORE" "$(cat "$W/author/auth.p12" "$W/dist/distributor.p12" "$W/profiles.xml" | sha256sum)" "files unchanged"
[[ -e "$W/author/auth.pwd" ]] && assert_eq "no pwd file" "pwd file" "no password file written"
rm -rf "$W"

t "a failed packaging check restores the keystores, the profile file and the password files"
setup active package-fails
rekey "$OLD\n"
assert_contains "restoring the backups"
[[ "$RUN_CODE" -ne 0 ]] || assert_eq "non-zero" "0" "exit status"
assert_eq "$SUM_BEFORE" "$(cat "$W/author/auth.p12" "$W/dist/distributor.p12" "$W/profiles.xml" | sha256sum)" "restored"
[[ -e "$W/author/auth.pwd" ]] && assert_eq "no pwd file" "pwd file" "the new password file is removed"
opens "$W/author/auth.p12" "$OLD" || assert_eq "opens" "no" "the old password still opens the restored keystore"
rm -rf "$W"

harness_report
