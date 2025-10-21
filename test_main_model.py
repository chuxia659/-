import os
import sys
import json
import logging
import time

# 设置基本日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ModelTester")

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 测试目标模型
TARGET_MODEL = "Qwen3-0.6B-Q8_0.gguf"

# 步骤1: 检查配置文件设置
def check_config():
    logger.info("=== 步骤1: 检查配置文件 ===")
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.py")
    
    if not os.path.exists(config_path):
        logger.error(f"配置文件不存在: {config_path}")
        return False
    
    # 读取配置文件内容
    with open(config_path, 'r', encoding='utf-8') as f:
        config_content = f.read()
    
    # 检查模型名称设置
    if f'"model_name": "{TARGET_MODEL}"' in config_content:
        logger.info(f"✓ 配置文件中model_name已设置为: {TARGET_MODEL}")
    else:
        logger.warning(f"配置文件中model_name未设置为{TARGET_MODEL}")
    
    # 检查LLM启用状态
    if '"enable_llm": True' in config_content:
        logger.info("✓ LLM功能已启用")
    else:
        logger.warning("LLM功能未启用")
    
    # 检查白厄LLM启用状态
    if '"baie_llm_enabled": True' in config_content:
        logger.info("✓ 白厄LLM功能已启用")
    else:
        logger.warning("白厄LLM功能未启用")
    
    return True

# 步骤2: 检查模型文件是否存在
def check_model_file():
    logger.info("\n=== 步骤2: 检查模型文件 ===")
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", TARGET_MODEL)
    
    if not os.path.exists(model_path):
        logger.error(f"模型文件不存在: {model_path}")
        return False
    
    # 检查文件大小
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    logger.info(f"✓ 模型文件存在: {TARGET_MODEL}")
    logger.info(f"  文件大小: {file_size:.2f} MB")
    
    return True

# 步骤3: 测试模型加载
def test_model_loading():
    logger.info("\n=== 步骤3: 测试模型加载 ===")
    
    try:
        from cpu_llm_interface import CpuLlmInterface
        
        start_time = time.time()
        logger.info("正在加载模型...")
        llm_interface = CpuLlmInterface()
        
        if hasattr(llm_interface, 'llm') and llm_interface.llm is not None:
            load_time = time.time() - start_time
            logger.info(f"✓ 模型加载成功! 耗时: {load_time:.2f} 秒")
            return llm_interface
        else:
            logger.error("模型加载失败: llm对象为None")
            return None
    except Exception as e:
        logger.error(f"模型加载异常: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# 步骤4: 测试文本生成功能
def test_text_generation(llm_interface):
    logger.info("\n=== 步骤4: 测试文本生成功能 ===")
    
    if not llm_interface or not hasattr(llm_interface, 'generate_response'):
        logger.error("无法测试文本生成: llm_interface无效")
        return False
    
    # 测试提示
    test_prompts = [
        "请简要介绍翁法罗斯系统的核心功能。",
        "生成一句关于命运与选择的哲学思考。",
        "解释什么是'图的势场'。"
    ]
    
    all_success = True
    
    for i, prompt in enumerate(test_prompts, 1):
        try:
            logger.info(f"\n测试提示{i}: {prompt}")
            start_time = time.time()
            response = llm_interface.generate_response(prompt, max_tokens=100)
            generate_time = time.time() - start_time
            
            if response and response.strip():
                logger.info(f"✓ 生成成功! 耗时: {generate_time:.2f} 秒")
                logger.info(f"  响应: {response.strip()}")
            else:
                logger.error("生成失败: 响应为空")
                all_success = False
        except Exception as e:
            logger.error(f"生成异常: {str(e)}")
            all_success = False
    
    return all_success

# 步骤5: 测试元对话生成
def test_meta_dialogue():
    logger.info("\n=== 步骤5: 测试元对话生成 ===")
    
    try:
        from baie_llm_interface import BaieLlmInterface
        import config
        
        # 加载配置
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.py"), 'r', encoding='utf-8') as f:
            config_content = f.read()
            # 简单解析配置（实际项目中可能有更复杂的配置加载逻辑）
            config_dict = {}
            exec(config_content, {}, config_dict)
            config = config_dict.get('config', {})
        
        # 初始化白厄LLM接口
        baie_llm = BaieLlmInterface(config)
        
        # 准备测试上下文
        test_context = {
            'raw_lines': [
                "图感知已载入。熵=2.15，主导思潮='秩序'。",
                "生态多样性(H')=0.78；停滞=3/10。",
                "议会主导：秩序派(65/100)。"
            ]
        }
        
        # 生成元对话
        logger.info("正在生成元对话...")
        start_time = time.time()
        lines = baie_llm.generate_lines('test_phase', test_context)
        generate_time = time.time() - start_time
        
        if lines and len(lines) > 0:
            logger.info(f"✓ 元对话生成成功! 耗时: {generate_time:.2f} 秒")
            logger.info("生成的对白:")
            for i, line in enumerate(lines, 1):
                logger.info(f"  {i}. {line}")
            return True
        else:
            logger.error("元对话生成失败: 对白为空")
            return False
    except Exception as e:
        logger.error(f"元对话生成异常: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

# 主测试函数
def run_tests():
    logger.info("开始测试 Qwen3-0.6B-Q8_0.gguf 作为主要模型")
    logger.info("=" * 60)
    
    results = {
        'config_check': False,
        'model_file_check': False,
        'model_loading': False,
        'text_generation': False,
        'meta_dialogue': False
    }
    
    # 运行所有测试步骤
    results['config_check'] = check_config()
    results['model_file_check'] = check_model_file()
    
    llm_interface = None
    if results['model_file_check']:
        llm_interface = test_model_loading()
        results['model_loading'] = llm_interface is not None
    
    if llm_interface:
        results['text_generation'] = test_text_generation(llm_interface)
    
    # 测试元对话（即使模型加载失败也尝试，因为可能有后备机制）
    results['meta_dialogue'] = test_meta_dialogue()
    
    # 输出测试摘要
    logger.info("\n" + "=" * 60)
    logger.info("测试摘要:")
    logger.info(f"✓ 配置检查: {'通过' if results['config_check'] else '失败'}")
    logger.info(f"✓ 模型文件检查: {'通过' if results['model_file_check'] else '失败'}")
    logger.info(f"✓ 模型加载: {'通过' if results['model_loading'] else '失败'}")
    logger.info(f"✓ 文本生成: {'通过' if results['text_generation'] else '失败'}")
    logger.info(f"✓ 元对话生成: {'通过' if results['meta_dialogue'] else '失败'}")
    
    # 计算通过率
    passed_count = sum(results.values())
    total_count = len(results)
    pass_rate = (passed_count / total_count) * 100
    
    logger.info(f"\n通过率: {passed_count}/{total_count} ({pass_rate:.1f}%)")
    
    if passed_count == total_count:
        logger.info("🎉 所有测试通过! Qwen3-0.6B-Q8_0.gguf 模型可以作为主要模型正常使用。")
        return 0
    else:
        logger.warning("⚠️ 部分测试失败，请检查上述日志获取详细信息。")
        return 1

if __name__ == "__main__":
    sys.exit(run_tests())