param([string]$Configuration='Release')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    if (!(Test-Path '.tools/msvc/setup_x64.bat')) { throw 'MSVC SDK missing: install MSVC x64 and configure its developer environment first.' }
    $envLines = & cmd.exe /d /c 'call .tools\msvc\setup_x64.bat && set'
    foreach ($line in $envLines) { if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2],'Process') } }
    $env:PATH="$root\.venv\Scripts;$root\.tools\cuda\Library\bin;$root\.tools\native\Library\bin;$env:PATH"
    $env:CUDA_PATH="$root\.tools\cuda\Library"
    & '.venv/Scripts/python.exe' 'scripts/assemble_local_sdk.py'
    if ($LASTEXITCODE -ne 0) { throw 'Import library creation failed' }
    cmake -S . -B build -G Ninja "-DCMAKE_BUILD_TYPE=$Configuration" "-DCMAKE_CUDA_COMPILER=$root/.tools/cuda/Library/bin/nvcc.exe" "-DCUDAToolkit_ROOT=$root/.tools/cuda/Library" "-DOpenCV_DIR=$root/.tools/native/Library/cmake" "-DTENSORRT_ROOT=$root/.tools/trt" "-DONNXRUNTIME_ROOT=$root/.tools/ort"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
    cmake --build build -j 6
    if ($LASTEXITCODE -ne 0) { throw 'Native compilation failed' }
    ctest --test-dir build --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw 'Native tests failed' }
} finally { Pop-Location }
