#!/usr/bin/env bash
# Builds dist/Unblurify.zip from app/ (the zip contains a single "Unblurify" folder).
set -euo pipefail
cd "$(dirname "$0")"
rm -rf dist/stage && mkdir -p dist/stage/Unblurify
cp -r app/. dist/stage/Unblurify/
rm -f dist/Unblurify.zip
(cd dist/stage && zip -qr -9 ../Unblurify.zip Unblurify)
rm -rf dist/stage
ls -la dist/Unblurify.zip
