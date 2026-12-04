#!/bin/sh
# Builds "XT5 Develop.app" in this folder: the Rust core, the SwiftUI window, the bundle.
set -e
cd "$(dirname "$0")"
(cd ../.. && cargo build --release --lib)
# SwiftPM does not notice that libxt5.a changed: without this it keeps the window linked to the old core
rm -f .build/release/XT5Develop
swift build -c release
app="XT5 Develop.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp .build/release/XT5Develop "$app/Contents/MacOS/"
cp AppIcon.icns "$app/Contents/Resources/"     # drawn by ../icon.ps1
cat > "$app/Contents/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>XT5 Develop</string>
<key>CFBundleIdentifier</key><string>local.xt5-raf-develop</string>
<key>CFBundleExecutable</key><string>XT5Develop</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
P
echo "built $PWD/$app"
