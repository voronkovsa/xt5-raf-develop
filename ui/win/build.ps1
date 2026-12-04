# Builds the folder "XT5 Develop" here: the Rust core (xt5.dll), the WPF window, DirectML.
# Needs Rust with Visual Studio 2022 17.14 or newer (C++ build tools) and the .NET 10 SDK.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# The core as a DLL. Not a crate type in Cargo.toml: on macOS the linker would then pick libxt5.dylib over libxt5.a.
cargo rustc --release --lib --crate-type cdylib --manifest-path ..\..\Cargo.toml
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$app = 'XT5 Develop'
if (Test-Path $app) { Remove-Item -Recurse -Force $app }
dotnet publish -c Release -o $app --nologo -v quiet
if ($LASTEXITCODE) { exit $LASTEXITCODE }
"built $PSScriptRoot\$app\XT5Develop.exe"
