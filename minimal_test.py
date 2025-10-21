import os
import sys

# 测试基本功能
print("测试基本Python功能...")
print(f"Python版本: {sys.version}")
print(f"当前目录: {os.getcwd()}")

# 测试文件访问
model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")
print(f"\n检查模型文件: {model_path}")

if os.path.exists(model_path):
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"✓ 模型文件存在")
    print(f"  文件大小: {file_size:.2f} MB")
else:
    print(f"✗ 模型文件不存在")

# 测试导入llama_cpp
try:
    import llama_cpp
    print(f"\n✓ 成功导入 llama_cpp")
    print(f"  版本: {llama_cpp.__version__ if hasattr(llama_cpp, '__version__') else '未知'}")
except Exception as e:
    print(f"\n✗ 导入 llama_cpp 失败: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n测试完成")