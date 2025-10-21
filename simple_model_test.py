import os
import sys
import traceback
import time

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 简单的日志函数
def log(message):
    print(f"[INFO] {message}")

def log_error(message):
    print(f"[ERROR] {message}")

# 测试目标模型
TARGET_MODEL = "Qwen3-0.6B-Q8_0.gguf"

# 步骤1: 检查模型文件
log("步骤1: 检查模型文件")
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", TARGET_MODEL)

if os.path.exists(model_path):
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    log(f"✓ 模型文件存在: {TARGET_MODEL}")
    log(f"  文件大小: {file_size:.2f} MB")
else:
    log_error(f"模型文件不存在: {model_path}")
    sys.exit(1)

# 步骤2: 尝试导入必要的模块
log("\n步骤2: 导入必要模块")
try:
    import llama_cpp
    log(f"✓ 成功导入 llama_cpp 版本: {llama_cpp.__version__}")
except Exception as e:
    log_error(f"导入 llama_cpp 失败: {str(e)}")
    traceback.print_exc()
    sys.exit(1)

# 步骤3: 尝试直接使用llama_cpp加载模型
log("\n步骤3: 直接使用llama_cpp加载模型")
try:
    log(f"正在加载模型: {model_path}")
    start_time = time.time()
    
    # 设置较低的n_ctx以减少内存使用
    llm = llama_cpp.Llama(
        model_path=model_path,
        n_ctx=1024,  # 降低上下文窗口大小以减少内存使用
        n_threads=4,
        verbose=True
    )
    
    load_time = time.time() - start_time
    log(f"✓ 模型加载成功! 耗时: {load_time:.2f} 秒")
    
    # 步骤4: 测试简单生成
    log("\n步骤4: 测试简单生成")
    prompt = "请简要介绍自己。"
    log(f"测试提示: {prompt}")
    
    start_time = time.time()
    output = llm(prompt, max_tokens=50, temperature=0.7, echo=True)
    generate_time = time.time() - start_time
    
    log(f"✓ 生成成功! 耗时: {generate_time:.2f} 秒")
    log(f"生成输出: {output['choices'][0]['text']}")
    
    # 步骤5: 测试另一个提示
    log("\n步骤5: 测试第二个提示")
    prompt2 = "解释什么是人工智能。"
    log(f"测试提示: {prompt2}")
    
    start_time = time.time()
    output2 = llm(prompt2, max_tokens=70, temperature=0.7)
    generate_time = time.time() - start_time
    
    log(f"✓ 生成成功! 耗时: {generate_time:.2f} 秒")
    log(f"生成输出: {output2['choices'][0]['text']}")
    
    log("\n🎉 所有测试通过! Qwen3-0.6B-Q8_0.gguf 模型可以正常使用。")
    sys.exit(0)
    
except Exception as e:
    log_error(f"模型加载或生成失败: {str(e)}")
    traceback.print_exc()
    sys.exit(1)