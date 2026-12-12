# 端到端示例（需要 API Key 和测试视频）
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $root "01_项目源码")

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "请先运行 setup.ps1。" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "test.mp4")) {
    Write-Host "请把测试视频放到 01_项目源码/test.mp4。" -ForegroundColor Yellow
    exit 1
}

& $python main.py test.mp4 --force
& $python audio_to_data.py --role-type 1
& $python llm_repair.py --input output/test_dialogue_role.json --level paragraphs
& $python build_discourse_report.py
& $python discourse_analyzer.py
& $python comprehensive_assessment.py

Write-Host "全部完成，结果在 01_项目源码/output/。" -ForegroundColor Green
