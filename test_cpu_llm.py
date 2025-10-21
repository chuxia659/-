import os
import sys
import time

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 简单的日志输出函数
def print_log(message):
    print(f"[TEST] {message}")

print_log("开始测试 CpuLlmInterface 和 Qwen3-0.6B-Q8_0.gguf 模型")
print_log("=" * 50)

# 步骤1: 检查配置文件中的模型设置
print_log("\n步骤1: 检查配置文件")
try:
    from config import config
    model_name = config['llm']['model_name']
    enable_llm = config['llm']['enable_llm']
    gpu_count = config['llm']['gpu_max_count']
    
    print_log(f"✓ 配置文件加载成功")
    print_log(f"  model_name: {model_name}")
    print_log(f"  enable_llm: {enable_llm}")
    print_log(f"  gpu_max_count: {gpu_count}")
    
    if model_name != "Qwen3-0.6B-Q8_0.gguf":
        print_log(f"⚠️  警告: 配置中的模型名称不是 Qwen3-0.6B-Q8_0.gguf")
    
    if not enable_llm:
        print_log(f"⚠️  警告: LLM功能未启用")
        
except Exception as e:
    print_log(f"✗ 配置文件加载失败: {str(e)}")
    sys.exit(1)

# 步骤2: 检查模型文件
print_log("\n步骤2: 检查模型文件")
model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")

if os.path.exists(model_path):
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    print_log(f"✓ 模型文件存在: {model_path}")
    print_log(f"  文件大小: {file_size:.2f} MB")
else:
    print_log(f"✗ 模型文件不存在: {model_path}")
    sys.exit(1)

# 步骤3: 初始化 CpuLlmInterface
print_log("\n步骤3: 初始化 CpuLlmInterface")
try:
    from cpu_llm_interface import CpuLlmInterface
    
    print_log("正在加载模型...")
    start_time = time.time()
    llm_interface = CpuLlmInterface()
    load_time = time.time() - start_time
    
    if hasattr(llm_interface, 'llm') and llm_interface.llm is not None:
        print_log(f"✓ 模型加载成功! 耗时: {load_time:.2f} 秒")
    else:
        print_log("✗ 模型加载失败: llm对象为None")
        sys.exit(1)
        
except Exception as e:
    print_log(f"✗ 初始化 CpuLlmInterface 失败: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 步骤4: 测试文本生成
print_log("\n步骤4: 测试文本生成")
try:
    # 测试提示
    test_prompts = [
        "请简要介绍自己。",
        "解释什么是机器学习。",
        "生成一句关于未来的思考。"
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print_log(f"\n测试提示{i}: {prompt}")
        start_time = time.time()
        response = llm_interface.generate_response(prompt, max_tokens=100)
        generate_time = time.time() - start_time
        
        print_log(f"✓ 生成成功! 耗时: {generate_time:.2f} 秒")
        print_log(f"  响应: {response}")
    
    print_log("\n🎉 所有测试通过! Qwen3-0.6B-Q8_0.gguf 模型可以作为主要模型正常使用。")
    sys.exit(0)
    
except Exception as e:
    print_log(f"✗ 文本生成失败: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)