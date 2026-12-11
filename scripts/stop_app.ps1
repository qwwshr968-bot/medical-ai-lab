$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Project Python is missing.' }
& $python (Join-Path $PSScriptRoot 'serve.py') --stop
exit $LASTEXITCODE
