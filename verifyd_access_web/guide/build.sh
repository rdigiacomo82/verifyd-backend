#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${ESBUILD:-esbuild}" index.mjs --bundle --loader:.css=text --format=iife --target=safari15,chrome96 --charset=utf8 --outfile=vera.js
node --check vera.js
openssl dgst -sha384 -binary vera.js | openssl base64 -A
echo
