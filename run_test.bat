@echo off
cd /d d:\use\Trae\work4\Tiemu
echo 开始运行测试脚本...
python test_cpu_llm.py > test_output.txt 2>&1
if %errorlevel% equ 0 (
    echo 测试脚本执行成功！
) else (
    echo 测试脚本执行失败！
)
echo 查看完整输出: type test_output.txt
type test_output.txt