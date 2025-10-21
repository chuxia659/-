# cpu_llm_interface.py

import os
import sys
from config import config

print("[CPU_LLM_INTERFACE] 模块被导入")

import logging 
logger = logging.getLogger("OmphalosLogger") 

class CpuLlmInterface:
    def __init__(self, model_folder="models"):
        """
        初始化并加载GGUF模型。
        """
        print("\n[CPU_LLM_INTERFACE] 初始化 CpuLlmInterface 开始")
        print(f"[CPU_LLM_INTERFACE] 模型文件夹: {model_folder}")
        print(f"[CPU_LLM_INTERFACE] 配置: enable_llm={config['llm']['enable_llm']}, model_name={config['llm']['model_name']}")
        
        if not config['llm']['enable_llm']:
            print("[CPU_LLM_INTERFACE] 警告: 大模型功能已禁用")
            logger.info("\033[93m大模型功能已禁用。请在配置文件或命令行中启用。\033[0m")
            self.llm = None
            return

        # 只有在LLM启用时才尝试导入 llama_cpp
        print("[CPU_LLM_INTERFACE] 尝试导入 llama_cpp...")
        try:
            from llama_cpp import Llama
            print("[CPU_LLM_INTERFACE] 成功: llama_cpp 导入成功")
        except ImportError as e:
            print(f"[CPU_LLM_INTERFACE] 错误: llama_cpp 导入失败 - {str(e)}")
            logger.info("\n\033[91m错误：未安装 llama_cpp 库。请运行 'pip install llama-cpp-python' 或使用 --disable-llm 参数。\033[0m")
            self.llm = None
            return

        model_name = config['llm']['model_name']
        model_path = os.path.join(model_folder, model_name)
        print(f"[CPU_LLM_INTERFACE] 模型路径: {model_path}")

        if not os.path.exists(model_path):
            print(f"[CPU_LLM_INTERFACE] 错误: 模型文件不存在 - {model_path}")
            logger.info(f"\n\033[91m错误：找不到模型文件！\033[0m")
            logger.info(f"请确保你已经下载了 '{model_name}'")
            logger.info(f"并将其放置在项目的 '{model_folder}' 文件夹中。")
            # 确保始终定义 llm 属性
            self.llm = None
            return
        else:
            file_size = os.path.getsize(model_path) / (1024 * 1024)
            print(f"[CPU_LLM_INTERFACE] 成功: 模型文件存在，大小={file_size:.2f} MB")

        try:
            # 初始化Llama实例
            print("[CPU_LLM_INTERFACE] 开始加载模型...")
            print(f"[CPU_LLM_INTERFACE] 加载参数: n_ctx=1024, n_gpu_layers={config['llm']['gpu_max_count']}")
            
            # 使用较小的n_ctx以减少内存使用
            self.llm = Llama(
                model_path=model_path,
                n_ctx=1024,  # 降低上下文窗口以适应小模型
                n_gpu_layers=config['llm']['gpu_max_count'],  # GPU核心数量
                verbose=True,  # 启用详细输出以诊断问题
                # 移除enable_thinking参数，因为某些版本的llama_cpp可能不支持
            )
            
            print("[CPU_LLM_INTERFACE] 成功: 模型加载成功！")
            logger.info("\033[92m模型加载成功！翁法罗斯拥有了新的低语者。\033[0m")
            
            # 测试基本功能
            print("[CPU_LLM_INTERFACE] 测试模型基本功能...")
            try:
                # 简单的嵌入测试，使用更简单的英文文本
                test_text = "Hello world"
                test_tokens = self.llm.tokenize(test_text.encode('utf-8'))
                print(f"[CPU_LLM_INTERFACE] 成功: 模型tokenize测试通过，text='{test_text}', tokens_count={len(test_tokens)}")
            except Exception as test_e:
                print(f"[CPU_LLM_INTERFACE] 警告: 模型功能测试失败 - {str(test_e)}")
                
        except Exception as e:
            print(f"[CPU_LLM_INTERFACE] 错误: 模型加载时发生致命错误 - {str(e)}")
            print(f"[CPU_LLM_INTERFACE] 错误类型: {type(e).__name__}")
            import traceback
            print(f"[CPU_LLM_INTERFACE] 错误堆栈:")
            traceback.print_exc()
            
            logger.info(f"\n\033[91m模型加载时发生致命错误: {e}\033[0m")
            logger.info("这可能是由于文件损坏或库安装不正确。")
            # 加载失败时明确置空，避免属性不存在
            self.llm = None
        
        print(f"[CPU_LLM_INTERFACE] 初始化完成，llm对象状态: {'已加载' if self.llm else '未加载'}")

    def generate_response(self, prompt, max_tokens=120):
        """
        使用加载的模型生成响应。
        """
        print(f"[CPU_LLM_INTERFACE] 生成响应请求，prompt={prompt[:30]}...")
        
        # 统一防御：如果属性不存在或为空，都视为不可用
        if not hasattr(self, 'llm') or self.llm is None:
            print("[CPU_LLM_INTERFACE] 错误: 模型未加载，无法生成响应")
            return "错误：模型未能成功加载，无法生成响应。"

        try:
            # 使用更简单的generate方法，兼容性更好
            print("[CPU_LLM_INTERFACE] 调用 generate...")
            # 直接使用generate方法，更适合小模型
            output = self.llm.generate(
                prompt.encode('utf-8'),  # 确保输入是字节
                max_tokens=min(max_tokens, 50),  # 限制生成长度以适应小模型
                temperature=0.7,
                stop_tokens=[b"\n", b"<|endoftext|>"]
            )
            
            # 解码生成的token
            response = self.llm.detokenize(output).decode('utf-8', errors='ignore').strip()
            print(f"[CPU_LLM_INTERFACE] 成功: 生成响应完成，长度={len(response)}字符")
            return response
        except Exception as e:
            print(f"[CPU_LLM_INTERFACE] 错误: 生成响应失败 - {str(e)}")
            print(f"[CPU_LLM_INTERFACE] 错误类型: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            return f"生成失败: {str(e)}"
