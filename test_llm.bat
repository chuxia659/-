@echo off
cd /d d:\use\Trae\work4\Tiemu
echo 正在运行测试...
python -u main.py --preview-cycle > test_log.txt 2>&1
echo 测试完成！
echo 请查看 test_log.txt 文件获取详细日志。
type test_log.txt