param(
    [string]$Run = ('evidence/' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')),
    [ValidateRange(30, 10000)][int]$Trials = 100
)
$ErrorActionPreference = 'Stop'
$runRoot = Split-Path -Parent $PSScriptRoot
Push-Location $runRoot
try {
    $py = '.\.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $py)) { throw 'Create the project environment as described in README.md.' }
    if (!(Test-Path -LiteralPath 'build/toolchain.json')) { throw 'First run scripts/build.ps1 -Cuda.' }
    if (!(Test-Path -LiteralPath 'artifacts/manifest.json')) { throw 'First run python -m hpc.data prepare.' }
    if ([IO.Path]::IsPathRooted($Run)) { throw 'Supply a repository-relative evidence directory.' }
    $Run = $Run.Replace('\','/')
    $null = New-Item -Force -ItemType Directory $Run
    Copy-Item -LiteralPath 'build/toolchain.json' -Destination "$Run/toolchain.json"
    $env:PYTHONUNBUFFERED = '1'
    $env:OMP_DYNAMIC = 'FALSE'
    $env:OMP_WAIT_POLICY = 'PASSIVE'
    foreach ($variable in 'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS') {
        [Environment]::SetEnvironmentVariable($variable, '1', 'Process')
    }
    $commands = @(
        'powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download.ps1',
        'powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Cuda',
        "$py -m hpc.data prepare",
        "$py -m pytest -q --disable-warnings tests",
        "$py -m hpc.benchmark --run $Run --trials $Trials",
        "$py -m hpc.evidence --run $Run --package"
    )
    $commands | Set-Content -Encoding utf8 "$Run/commands.txt"
    & $py -m pip freeze | Set-Content -Encoding utf8 "$Run/requirements-lock.txt"
    if ($LASTEXITCODE) { throw 'Could not inventory installed packages.' }
    & $py -m pytest -q --disable-warnings tests | Tee-Object -FilePath "$Run/tests.log"
    if ($LASTEXITCODE) { throw 'Verification failed before timing. See tests.log.' }
    & $py -m hpc.benchmark --run $Run --trials $Trials | Tee-Object -FilePath "$Run/benchmark.log" -Append
    if ($LASTEXITCODE) { throw "Benchmark interrupted. Resume with the same -Run $Run and -Trials $Trials." }
    & $py -m hpc.evidence --run $Run --package
    if ($LASTEXITCODE) { throw 'Could not verify or package the evidence.' }
} finally {
    Pop-Location
}
