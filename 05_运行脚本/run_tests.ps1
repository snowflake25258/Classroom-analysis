# 离线测试
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root "01_项目源码\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "请先运行 setup.ps1 安装环境。" -ForegroundColor Red
    exit 1
}

& $python -m unittest discover -s "06_测试" -p "test_*.py" -v
