#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 APP_PATH REPORT_PATH" >&2
    exit 1
fi

app_executable="$1/Contents/MacOS/VisualNovelTextToSpeech"
profile=$(mktemp -d "${TMPDIR:-/tmp}/vntts-ocr-profile.XXXXXXXX")
trap 'rm -rf "$profile"' EXIT

# Preserve local worker IPC. Deny internet sockets and developer-installed OCR libraries.
policy='(version 1) (allow default)
    (deny network-outbound (remote ip "*:*"))
    (deny file-read* (subpath "/opt/homebrew") (subpath "/usr/local"))'
env -i \
    HOME="$profile" CFFIXED_USER_HOME="$profile" \
    PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR="${TMPDIR:-/tmp}" \
    /usr/bin/sandbox-exec -p "$policy" \
    "$app_executable" --package-self-test ocr --package-self-test-report "$2"
