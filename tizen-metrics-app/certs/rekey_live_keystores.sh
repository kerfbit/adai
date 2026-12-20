#!/usr/bin/env bash
# =============================================================
# rekey_live_keystores.sh — TD-602: put the live Tizen signing
# keystores under a new password.
#
# The keys that sign the TV app (the author keystore in the Samsung
# Tizen extension, and the Samsung-issued distributor keystore) were
# never committed, but their password was (get_samsung_dist_cert.py).
# This re-encrypts both keystores, with the SAME keys, under a new
# random password, and re-adds the security profile with it. The
# installed app keeps working and upgrades normally: the author
# certificate doesn't change.
#
# Run it yourself, in a terminal:
#   ./certs/rekey_live_keystores.sh
# It asks for the current password (hidden), never prints a password,
# and stores the new one only in two mode-600 .pwd files next to the
# keystores, outside the repository.
#
# Overridable: AUTHOR_P12, DIST_P12, PROFILE_NAME, TIZEN, PROFILES_XML, KEEP_BACKUPS=1
# (tests/scripts/rekey_live_keystores_test.sh runs it against throwaway keystores and a stub tizen).
# =============================================================

# @adai-status: experimental
# @adai-version: 0.1.0
# @adai-reviewed: 2026-12-20

set -euo pipefail
umask 077

AUTHOR_P12="${AUTHOR_P12:-$HOME/.tizen-extension-platform/server/sdktools/sdk-data/keystore/author/ADAI Dashboard_auth.p12}"
DIST_P12="${DIST_P12:-$HOME/SamsungCertificate/AdaiDashboard/distributor.p12}"
PROFILE_NAME="${PROFILE_NAME:-ADAI Samsung}"
TIZEN="${TIZEN:-$HOME/tizen-studio/tools/ide/bin/tizen}"
PROFILES_XML="${PROFILES_XML:-$HOME/.tizen-extension-platform/server/sdktools/sdk-data/profile/profiles.xml}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d-%H%M%S)"

AUTHOR_PWD_FILE="${AUTHOR_P12%.p12}.pwd"
DIST_PWD_FILE="${DIST_P12%.p12}.pwd"

say()  { echo "==> $*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }

for f in "$AUTHOR_P12" "$DIST_P12" "$TIZEN" "$PROFILES_XML"; do
    [[ -e "$f" ]] || die "not found: $f"
done
command -v openssl >/dev/null || die "openssl not found"

# The keystores use the legacy PKCS#12 encryption (3DES, SHA-1 MAC) the Tizen tools read.
opens() {  # opens <p12> <env var holding the password>
    openssl pkcs12 -legacy -in "$1" -noout -passin "env:$2" 2>/dev/null
}
pubkey_sha256() {  # of the certificate that goes with the key in <p12>
    openssl pkcs12 -legacy -in "$1" -clcerts -nokeys -passin "env:$2" 2>/dev/null \
        | openssl x509 -noout -pubkey | openssl pkey -pubin -outform DER | sha256sum | cut -d' ' -f1
}

# ── 1. Current password ───────────────────────────────────────
read -rsp "Current keystore password (input hidden): " OLD_PW; echo
export OLD_PW
opens "$AUTHOR_P12" OLD_PW || die "that password doesn't open the author keystore"
export OLD_DIST_PW="$OLD_PW"
if ! opens "$DIST_P12" OLD_DIST_PW; then
    read -rsp "The distributor keystore needs a different password (input hidden): " OLD_DIST_PW; echo
fi
export OLD_DIST_PW
opens "$DIST_P12" OLD_DIST_PW || die "that password doesn't open the distributor keystore"

AUTHOR_KEY_BEFORE="$(pubkey_sha256 "$AUTHOR_P12" OLD_PW)"
DIST_KEY_BEFORE="$(pubkey_sha256 "$DIST_P12" OLD_DIST_PW)"

# ── 2. New password (never printed) ───────────────────────────
NEW_PW="$(openssl rand -base64 32 | tr -dc 'A-Za-z0-9' | head -c 24)"
[[ ${#NEW_PW} -eq 24 ]] || die "couldn't generate a password"
export NEW_PW

# ── 3. Backups ────────────────────────────────────────────────
say "Backing up the keystores and the profile file (.bak-$STAMP)"
cp -p "$AUTHOR_P12" "$AUTHOR_P12.bak-$STAMP"
cp -p "$DIST_P12" "$DIST_P12.bak-$STAMP"
cp -p "$PROFILES_XML" "$PROFILES_XML.bak-$STAMP"
for f in "$AUTHOR_PWD_FILE" "$DIST_PWD_FILE"; do
    if [[ -e "$f" ]]; then cp -p "$f" "$f.bak-$STAMP"; fi
done

# Any failure from here on (die, or a command failing under set -e) restores everything.
COMPLETED=0
restore() {
    [[ "$COMPLETED" == "1" ]] && return 0
    echo "Failed: restoring the backups..." >&2
    cp -p "$AUTHOR_P12.bak-$STAMP" "$AUTHOR_P12"
    cp -p "$DIST_P12.bak-$STAMP" "$DIST_P12"
    cp -p "$PROFILES_XML.bak-$STAMP" "$PROFILES_XML"
    for f in "$AUTHOR_PWD_FILE" "$DIST_PWD_FILE"; do
        if [[ -e "$f.bak-$STAMP" ]]; then cp -p "$f.bak-$STAMP" "$f"; else rm -f "$f"; fi
    done
    echo "Restored; nothing changed. Backups left in place (.bak-$STAMP)." >&2
}
trap 'restore' EXIT

# ── 4. Re-encrypt, same key and certificates ──────────────────
reencrypt() {  # reencrypt <p12> <env var with the old password>
    local p12="$1" oldvar="$2" name tmp work
    # OpenSSL 3.0's -export reads the key and the certificates in two passes, so the decrypted
    # PEM goes to a file (not a pipe) in a private directory, removed straight after.
    work="$(mktemp -d)"
    openssl pkcs12 -legacy -in "$p12" -nodes -passin "env:$oldvar" -out "$work/p.pem" 2>/dev/null \
        || { rm -rf "$work"; die "couldn't read $p12"; }
    name="$(sed -n 's/^ *friendlyName: //p' "$work/p.pem" | head -1)"
    tmp="$(mktemp "${p12}.new-XXXXXX")"
    if ! openssl pkcs12 -export -legacy -in "$work/p.pem" \
            -keypbe PBE-SHA1-3DES -certpbe PBE-SHA1-3DES -macalg sha1 \
            ${name:+-name "$name"} -passout env:NEW_PW -out "$tmp"; then
        rm -rf "$work" "$tmp"; die "couldn't re-encrypt $p12"
    fi
    rm -rf "$work"
    opens "$tmp" NEW_PW || { rm -f "$tmp"; die "the re-encrypted $p12 doesn't open"; }
    mv "$tmp" "$p12"
}
say "Re-encrypting the author keystore"
reencrypt "$AUTHOR_P12" OLD_PW
say "Re-encrypting the distributor keystore"
reencrypt "$DIST_P12" OLD_DIST_PW

[[ "$(pubkey_sha256 "$AUTHOR_P12" NEW_PW)" == "$AUTHOR_KEY_BEFORE" ]] || die "author key changed"
[[ "$(pubkey_sha256 "$DIST_P12" NEW_PW)" == "$DIST_KEY_BEFORE" ]] || die "distributor key changed"
say "Same keys, new password"

printf '%s\n' "$NEW_PW" > "$AUTHOR_PWD_FILE"
printf '%s\n' "$NEW_PW" > "$DIST_PWD_FILE"
chmod 600 "$AUTHOR_PWD_FILE" "$DIST_PWD_FILE" "$AUTHOR_P12" "$DIST_P12"

# ── 5. Re-add the security profile ────────────────────────────
# The tizen CLI takes passwords only as arguments, so the new one is briefly visible to local `ps`.
say "Re-adding the '$PROFILE_NAME' security profile"
ACTIVE=()
if grep -q "active=\"$PROFILE_NAME\"" "$PROFILES_XML"; then ACTIVE=(-A); fi
"$TIZEN" security-profiles remove -n "$PROFILE_NAME" >/dev/null 2>&1 || true
"$TIZEN" security-profiles add -n "$PROFILE_NAME" "${ACTIVE[@]}" \
    -a "$AUTHOR_P12" -p "$NEW_PW" \
    -d "$DIST_P12" -dp "$NEW_PW" >/dev/null

# ── 6. Check: package the app with the profile ────────────────
say "Checking: signing a package with the profile"
CHECK_DIR="$(mktemp -d)"
mkdir -p "$CHECK_DIR/stage" "$CHECK_DIR/out"
cp "$APP_DIR/config.xml" "$APP_DIR/index.html" "$APP_DIR/icon.png" "$CHECK_DIR/stage/"
cp -r "$APP_DIR/css" "$APP_DIR/js" "$CHECK_DIR/stage/"
"$TIZEN" package -t wgt -s "$PROFILE_NAME" -o "$CHECK_DIR/out" -- "$CHECK_DIR/stage" >/dev/null 2>&1 \
    || die "packaging with the new profile failed"
ls "$CHECK_DIR/out"/*.wgt >/dev/null 2>&1 || die "no package produced"
rm -rf "$CHECK_DIR"

COMPLETED=1
if [[ "${KEEP_BACKUPS:-0}" != "1" ]]; then
    # The backups open with the old, public password: don't keep them around.
    rm -f "$AUTHOR_P12.bak-$STAMP" "$DIST_P12.bak-$STAMP" "$PROFILES_XML.bak-$STAMP" \
          "$AUTHOR_PWD_FILE.bak-$STAMP" "$DIST_PWD_FILE.bak-$STAMP"
fi
unset OLD_PW OLD_DIST_PW NEW_PW

say "Done. Both keystores have a new password, kept only in:"
echo "    $AUTHOR_PWD_FILE"
echo "    $DIST_PWD_FILE"
echo "The '$PROFILE_NAME' profile uses it, and a test package signed. deploy.sh works unchanged."
echo "Other profiles that used these keystores (e.g. 'ADAI Dashboard') need re-adding before use."
