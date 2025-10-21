import os
import sys

# 确保当前目录在Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    print("[1] 导入配置...")
    from config import config
    print(f"模型名称: {config['llm']['model_name']}")
    print(f"LLM启用: {config['llm']['enable_llm']}")
    
    print("\n[2] 检查模型文件...")
    model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")
    if os.path.exists(model_path):
        print(f"✓ 模型文件存在: {model_path}")
        print(f"文件大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    else:
        print(f"✗ 模型文件不存在: {model_path}")
        sys.exit(1)
    
    print("\n[3] 测试 llama_cpp 导入...")
    try:
        from llama_cpp import Llama
        print("✓ llama_cpp 导入成功")
        
        print("\n[4] 直接测试模型加载...")
        print("正在加载模型，请稍候...")
        llm = Llama(
            model_path=model_path,
            n_ctx=1024,
            n_gpu_layers=0,
            verbose=True
        )
        print("✓ 模型加载成功！")
        
        print("\n[5] 生成测试响应...")
        response = llm.create_chat_completion(
            messages=[
                {"role": "user", "content": "你好，请简要介绍自己。"}
            ],
            max_tokens=50
        )
        print(f"✓ 生成成功！")
        print(f"响应: {response['choices'][0]['message']['content']}")
        
        print("\n🎉 测试成功完成！Qwen3-0.6B-Q8_0.gguf 可以作为主要模型正常使用。")
        
    except ImportError:
        print("✗ llama_cpp 导入失败，请运行 pip install llama-cpp-python")
    except Exception as e:
        print(f"✗ 模型加载或生成失败: {str(e)}")
        import traceback
        traceback.print_exc()
        
    # 清理
    if 'llm' in locals():
        del llm
        
    sys.exit(0)
    
except Exception as e:
    print(f"测试失败: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)