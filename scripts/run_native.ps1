param([Parameter(ValueFromRemainingArguments=$true)][string[]]$NativeArgs)
$root=Split-Path $PSScriptRoot -Parent
$runtime=Get-Content -LiteralPath "$root/work/runtime-path.txt" -Raw
$oldPath=$env:PATH
try {
    $env:PATH="$runtime;$oldPath"
    & "$root/build/industrialvision.exe" @NativeArgs
    exit $LASTEXITCODE
} finally { $env:PATH=$oldPath }
