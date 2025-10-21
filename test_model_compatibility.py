#!/usr/bin/env python3
# 测试模型兼容性脚本

import os
import sys
from cpu_llm_interface import CpuLlmInterface
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ModelCompatibilityTest")


def test_model_compatibility():
    """
    测试Qwen3-0.6B-Q8_0.gguf模型的兼容性
    """
    print("=" * 60)
    print("开始测试 Qwen3-0.6B-Q8_0.gguf 模型兼容性")
    print("=" * 60)
    
    # 检查模型文件是否存在
    model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")
    if not os.path.exists(model_path):
        logger.error(f"错误：找不到模型文件 {model_path}")
        return False
    
    logger.info(f"✓ 模型文件存在: {model_path}")
    logger.info(f"✓ 文件大小: {os.path.getsize(model_path) / (1024 * 1024):.2f} MB")
    
    print("\n正在加载模型...")
    # 初始化LLM接口
    llm_interface = CpuLlmInterface()
    
    # 检查模型是否成功加载
    if llm_interface.llm is None:
        logger.error("❌ 模型加载失败，请检查错误信息")
        return False
    
    logger.info("✓ 模型加载成功")
    
    print("\n正在测试生成功能...")
    try:
        # 测试生成响应
        test_prompt = "请简要介绍一下你自己"
        response = llm_interface.generate_response(test_prompt, max_tokens=50)
        
        if response and len(response.strip()) > 0:
            logger.info("✓ 生成功能测试通过")
            print("\n生成的响应示例:")
            print("-" * 40)
            print(response)
            print("-" * 40)
            return True
        else:
            logger.error("❌ 生成的响应为空或无效")
            return False
    
    except Exception as e:
        logger.error(f"❌ 生成测试时出错: {str(e)}")
        return False


def add_model_to_system():
    """
    将模型添加到系统（检查配置文件）
    """
    print("\n" + "=" * 60)
    print("检查模型在系统中的配置")
    print("=" * 60)
    
    try:
        # 导入配置
        from config import config
        
        # 检查配置中的模型名称
        current_model = config['llm']['model_name']
        logger.info(f"当前配置的模型: {current_model}")
        
        if current_model == "Qwen3-0.6B-Q8_0.gguf":
            logger.info("✓ 模型已正确配置在系统中")
            return True
        else:
            logger.warning(f"注意：当前配置的模型是 {current_model}，不是 Qwen3-0.6B-Q8_0.gguf")
            logger.info("如需使用此模型，请在config.py中修改llm.model_name配置")
            return False
    
    except Exception as e:
        logger.error(f"❌ 检查配置时出错: {str(e)}")
        return False


if __name__ == "__main__":
    print("模型兼容性检测工具\n")
    
    # 测试兼容性
    compatibility_ok = test_model_compatibility()
    
    # 检查系统配置
    config_ok = add_model_to_system()
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    if compatibility_ok and config_ok:
        print("🎉 成功！Qwen3-0.6B-Q8_0.gguf 模型已兼容并正确配置在系统中")
        sys.exit(0)
    elif compatibility_ok:
        print("⚠️  模型兼容但配置不正确")
        print("请在config.py中确保以下配置正确:")
        print("1. config['llm']['enable_llm'] = True")
        print("2. config['llm']['model_name'] = 'Qwen3-0.6B-Q8_0.gguf'")
        sys.exit(1)
    else:
        print("❌ 模型兼容性测试失败")
        print("请检查错误信息并确保:")
        print("1. llama-cpp-python库已正确安装")
        print("2. 模型文件未损坏")
        print("3. 系统有足够的内存")
        sys.exit(1)