# PowerShell 测试脚本
Write-Host "开始测试 Qwen3-0.6B-Q8_0.gguf 模型..."
Write-Host "当前目录: $(Get-Location)"

# 运行主程序并捕获所有输出
Write-Host "正在运行主程序..."
python main.py --preview-cycle *> model_test_log.txt

Write-Host "测试完成！"
Write-Host "查看日志文件内容:"
Get-Content model_test_log.txt