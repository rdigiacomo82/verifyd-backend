#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
workdir="$(mktemp -d "${TMPDIR:-/tmp}/verifyd-handle.XXXXXXXX")"
xcodebuild -project Handle.xcodeproj -scheme Handle -configuration Release -destination 'generic/platform=iOS' -archivePath "$workdir/Handle.xcarchive" -allowProvisioningUpdates archive
python3 verify-orientations.py "$workdir/Handle.xcarchive/Products/Applications/Handle.app/Info.plist"
xcodebuild -exportArchive -archivePath "$workdir/Handle.xcarchive" -exportOptionsPlist ExportOptions.plist -exportPath "$workdir/export" -allowProvisioningUpdates
