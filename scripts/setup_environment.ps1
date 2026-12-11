param([string] $Python = 'python')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if (!(Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        & $Python -c "import sys; assert sys.version_info[:2] == (3, 12), 'Python 3.12 required'"
        if ($LASTEXITCODE) { throw 'Provide the path to a working Python 3.12 interpreter.' }
        & $Python -m venv .venv
        if ($LASTEXITCODE) { throw 'Could not create .venv' }
    }
    $venv = '.\.venv\Scripts\python.exe'
    & $venv -c "import sys; assert sys.version_info[:2] == (3,12) and sys.prefix != sys.base_prefix"
    if ($LASTEXITCODE) { throw 'The project requires an isolated Python 3.12 .venv.' }
    & $venv -m pip install --only-binary=:all: --require-hashes -r requirements-lock.txt
    if ($LASTEXITCODE) { throw 'Locked dependency installation failed.' }
    & $venv scripts/verify_environment.py
    if ($LASTEXITCODE) { throw 'Environment verification failed.' }
} finally {
    Pop-Location
}
