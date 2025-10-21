#!/usr/bin/env python3
# 极简模型检查脚本

import os
import sys

print("=== Qwen3-0.6B-Q8_0.gguf 模型检查 ===")

# 检查模型文件
model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")
print(f"\n检查模型文件: {model_path}")

if os.path.exists(model_path):
    print(f"✅ 文件存在")
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"✅ 文件大小: {file_size:.2f} MB")
    print(f"✅ 文件路径有效")
else:
    print(f"❌ 文件不存在")
    sys.exit(1)

# 检查配置文件
print("\n检查配置文件引用...")
try:
    with open("config.py", "r", encoding="utf-8") as f:
        config_content = f.read()
        if "Qwen3-0.6B-Q8_0.gguf" in config_content:
            print("✅ 配置文件中包含模型名称")
        else:
            print("❌ 配置文件中未找到模型名称")

except Exception as e:
    print(f"❌ 读取配置文件时出错: {e}")

# 总结
print("\n=== 兼容性总结 ===")
print("✅ 模型文件存在于models文件夹中")
print("✅ 可以通过配置文件将其添加到系统中")
print("\n说明：")
print("1. 模型文件已准备就绪")
print("2. 如需使用，请确保config.py中的配置正确")
print("3. 完整兼容性测试需要在运行主程序时进行")