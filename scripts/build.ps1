param([switch]$Cuda)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    New-Item -Type Directory -Force build | Out-Null
    $compiler = Get-Command g++.exe -ErrorAction SilentlyContinue
    if (!$compiler -and (Test-Path 'C:\msys64\ucrt64\bin\g++.exe')) {
        $compiler = Get-Command 'C:\msys64\ucrt64\bin\g++.exe'
    }
    if (!$compiler) { throw "Install the MSYS2 UCRT64 GCC toolchain and put its bin directory on PATH." }
    $env:Path = (Split-Path $compiler.Source) + ';' + $env:Path
    $flags = @('-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fopenmp','-shared','-Wl,--no-insert-timestamp')
    $version = & $compiler.Source --version | Select-Object -First 1
    $target = & $compiler.Source -dumpmachine
    $metadata = [ordered]@{ compiler=$version; target=$target; cpu_and_host_flags=$flags }
    Write-Host $version
    Write-Host "g++ $flags native/cpu.cpp -o build/hpc_cpu.dll"
    & $compiler.Source @flags native/cpu.cpp -o build/hpc_cpu.dll
    if ($LASTEXITCODE) { throw "CPU build failed" }
    (Split-Path $compiler.Source) | Set-Content -Encoding UTF8 build/compiler_dir.txt
    if ($Cuda) {
        # Standard CUDA installations, then CUDA toolkits present in MATLAB for Windows.
        $roots = @($env:CUDA_PATH)
        $roots += @(Get-Item 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object FullName)
        $roots += @(Get-Item 'C:\Program Files\MATLAB\R*\sys\cuda\win64\cuda' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | ForEach-Object FullName)
        $toolkit = $roots | Where-Object { $_ -and (Test-Path "$_\include\cuda_runtime_api.h") } | Select-Object -First 1
        if (!$toolkit) { throw "CUDA toolkit 12.6+ headers are required. Set CUDA_PATH to its root." }
        $binDirs = @("$toolkit\bin\x64", "$toolkit\bin", "$toolkit\..\..\..\..\bin\win64")
        $runtime = $binDirs | ForEach-Object { Get-Item "$_\cudart64*.dll" -ErrorAction SilentlyContinue } | Select-Object -First 1
        $nvrtc = $binDirs | ForEach-Object { Get-Item "$_\nvrtc64*.dll" -ErrorAction SilentlyContinue } | Select-Object -First 1
        if (!$runtime -or !$nvrtc) { throw "CUDA runtime and NVRTC DLLs are required." }
        $python = if (Test-Path '.venv\Scripts\python.exe') { '.venv\Scripts\python.exe' } else { 'python.exe' }
        $caps = @(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
        if ($LASTEXITCODE -or !$caps) { throw "Could not query GPU compute capability with nvidia-smi" }
        $capability = $caps[0].Trim().Replace('.','')
        & $python scripts/compile_ptx.py $nvrtc.FullName native/logistic.cu build/logistic.ptx $capability $runtime.FullName build/cuda_build.json
        if ($LASTEXITCODE) { throw "CUDA C++ kernel compilation failed" }
        Write-Host "g++ $flags (CUDA toolkit headers) native/gpu.cpp $($runtime.Name) -o build/hpc_gpu.dll"
        & $compiler.Source @flags "-I$toolkit\include" native/gpu.cpp $runtime.FullName -o build/hpc_gpu.dll
        if ($LASTEXITCODE) { throw "CUDA host library build failed" }
        $runtime.DirectoryName | Set-Content -Encoding UTF8 build/cuda_runtime_dir.txt
        $metadata.cuda = Get-Content -Raw build/cuda_build.json | ConvertFrom-Json
        $nvcc = Get-Item "$toolkit\bin\nvcc.exe" -ErrorAction SilentlyContinue
        if ($nvcc) { $metadata.toolkit_release = (& $nvcc.FullName --version | Select-Object -Last 2) -join ' ' }
    }
    $metadata | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 build/toolchain.json
} finally {
    Pop-Location
}
