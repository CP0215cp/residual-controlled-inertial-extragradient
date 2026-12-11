param(
    [ValidateSet('regression', 'synthetic', 'traffic', 'validate')]
    [string]$Mode = 'regression',
    [switch]$Setup,
    [string]$OutputDir = ''
)
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv-optimized\Scripts\python.exe'
Push-Location $PSScriptRoot
try {
    if ($Setup) {
        if (-not (Test-Path -LiteralPath $pythonPath)) {
            py -3.12 -m venv .venv-optimized
            if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
        }
        & $pythonPath -m pip install -r requirements-optimized.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        throw 'Prepare the environment using -Setup or follow 代码优化说明.md.'
    }
    if ($Mode -eq 'regression') {
        & $pythonPath tests/run_regression.py
    } elseif ($Mode -eq 'validate') {
        if ($OutputDir) { & $pythonPath src/validate_optimized.py --output-dir $OutputDir }
        else { & $pythonPath src/validate_optimized.py }
    } else {
        if (-not $OutputDir) {
            $OutputDir = if ($Mode -eq 'traffic') { 'outputs_optimized_traffic' } else { 'outputs_optimized' }
        }
        & $pythonPath src/run_optimized.py --suite $Mode --output-dir $OutputDir
    }
    if ($LASTEXITCODE -ne 0) { throw 'The selected check or execution failed; inspect its saved status or log.' }
} finally {
    Pop-Location
}
