$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot
& ".\.venv\Scripts\python.exe" src\predict.py
