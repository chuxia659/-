# main.py

import os
import sys
import traceback
try:
    import colorama
    colorama.init(autoreset=True)
except Exception:
    colorama = None
# 延迟导入以便助手CLI无需依赖重型库
# from simulation import AeonEvolution
import logging
from config import config
from datetime import datetime
import argparse 
# 尝试导入 pyclog；失败则占位并走回退逻辑
try:
    from pyclog import ClogFileHandler, constants  # 导入 pyclog
except Exception:
    ClogFileHandler = None
    class _Dummy:
        COMPRESSION_GZIP = None
    constants = _Dummy()
import re # 导入 re 模块
from assistant_orchestrator import AssistantOrchestrator

colorama.init(autoreset=True) # 确保在sys.stdout重定向前初始化colorama

# 创建一个 logger 实例
logger = logging.getLogger("OmphalosLogger")
logger.setLevel(logging.INFO)

# 兼容：若 pyclog 不可用，回退到普通 FileHandler
if config['log']['enable']:
    try:
        clog_handler = ClogFileHandler(config['log']['file_name'], compression_code=constants.COMPRESSION_GZIP)
        file_formatter = logging.Formatter('%(message)s')
        clog_handler.setFormatter(file_formatter)
        logger.addHandler(clog_handler)
    except Exception:
        fh = logging.FileHandler(config['log']['file_name'], encoding='utf-8')
        fh.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(fh)

# 终端输出仍然使用 StreamHandler
class CustomConsoleFormatter(logging.Formatter):
    def format(self, record):
        # 获取完整的格式化日志行
        log_line = super().format(record)
        
        # 查找消息部分的起始位置
        # 格式字符串是 '[%(asctime)s][%(levelname)s] %(message)s'
        # 我们需要找到 ']' 之后的第一个空格，作为消息的起始
        match = re.match(r'\[.*?\]\[.*?\]\s*', log_line)
        if match:
            prefix_length = match.end()
        else:
            prefix_length = 0 # 如果没有匹配到，则不缩进

        # 将日志行按换行符分割
        lines = log_line.splitlines()
        
        # 对除第一行以外的每一行添加缩进
        if len(lines) > 1:
            indented_lines = [lines[0]]
            for line in lines[1:]:
                indented_lines.append(' ' * prefix_length + line)
            return '\n'.join(indented_lines)
        else:
            return log_line

# 终端输出仍然使用 StreamHandler
console_handler = logging.StreamHandler(sys.stdout)
console_formatter = CustomConsoleFormatter('[%(asctime)s][%(levelname)s] %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)

# 移除 LoggerWriter 和 sys.stdout/sys.stderr 重定向
# if config['log']['enable']:
#     sys.stdout = LoggerWriter(logger.info)
#     sys.stderr = LoggerWriter(logger.error)

def run_simple(load_save_path=None):
    from simulation import AeonEvolution
    """ 以简单的控制台模式运行模拟 """
    
    sim = None
    try:
        # --- 帝皇权柄默认值与AI文库回退 ---
        enable_emperor_opt = (args.enable_emperor if 'args' in locals() and hasattr(args, 'enable_emperor') else config['simulation'].get('emperor_authority_enabled', False))
        ai_library_path_opt = (args.ai_library_path if 'args' in locals() and hasattr(args, 'ai_library_path') and args.ai_library_path else None)
        if enable_emperor_opt and not ai_library_path_opt:
            default_lib = os.path.join('data', 'opharos_characters_sample.json')
            if os.path.exists(default_lib):
                ai_library_path_opt = default_lib
                logger.info(f"帝皇权柄：未提供AI文库，已使用默认示例：{default_lib}")
            else:
                logger.warning(f"启用帝皇权柄但未提供AI文库；默认示例未找到：{default_lib}")

        sim = AeonEvolution(
            # --- LLM ---
            bard_frequency=config['simulation']['bard_frequency'],         
            laertes_frequency=config['simulation']['laertes_frequency'],      
            kaoselanna_llm_enabled=config['llm']['kaoselanna_llm_enabled'],

            fast_forward=args.fast_forward if 'args' in locals() and hasattr(args, 'fast_forward') else False,
            # --- 其他模拟参数 ---
            num_initial_entities=config['simulation']['num_initial_entities'], 
            golden_one_cap=config['simulation']['golden_one_cap'], 
            population_soft_cap=config['simulation']['population_soft_cap'],
            population_hard_cap=config['simulation']['population_hard_cap'], 
            growth_factor=config['simulation']['growth_factor'], 
            mutation_rate=config['simulation']['mutation_rate'],
            culling_strength=config['simulation']['culling_strength'], 
            encounter_similarity=config['simulation']['encounter_similarity'], 
            purity_factor=config['simulation']['purity_factor'],
            initial_rl_lr=config['simulation']['initial_rl_lr'], 
            golden_one_reversion_prob=config['simulation']['golden_one_reversion_prob'],
            elite_selection_percentile=config['simulation']['elite_selection_percentile'], 
            aeonic_event_prob=config['simulation']['aeonic_event_prob'],
            initial_max_affinity_norm=config['simulation']['initial_max_affinity_norm'], 
            target_avg_score=config['simulation']['target_avg_score'],
            norm_adjustment_strength=config['simulation']['norm_adjustment_strength'],
            # --- 帝皇权柄参数 ---
            enable_emperor=enable_emperor_opt,
            ai_library_path=ai_library_path_opt,
            emperor_hotkey=args.emperor_hotkey if hasattr(args, 'emperor_hotkey') else 'ctrl+e',
            # --- 轮回参数 ---
            bulk_cycles_target=args.bulk_cycles_target if hasattr(args, 'bulk_cycles_target') else 1
        )
        if load_save_path:
            sim.load_simulation_state(load_save_path)

        logger.info("=== 翁法罗斯 v10.4 (Dev) 启动 ===")
        sim.start(
            num_generations=config['simulation_phases']['TOTAL_SIMULATION_END']
        )

    except KeyboardInterrupt:
        logger.info("\n\n模拟被用户中断。正在退出...")
        

    except Exception:
        traceback.print_exc()

    finally:
        if sim and hasattr(sim, 'policy_saver'):
            logger.info("\n正在尝试保存策略模型...")
            sim.policy_saver.save_policy_models()
            logger.info("\n正在尝试保存clog...")
            logging.shutdown()
        # 关闭帝皇权柄控制器
        try:
            pass
        except Exception:
            pass
        
        print("\n模拟已结束。")
        try:
            if os.name == 'nt' and sys.stdin and sys.stdin.isatty():
                print("按任意键退出。")
                os.system('pause')
        except Exception:
            pass
        sys.exit(0) 


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="翁法罗斯")
    parser.add_argument('--disable-llm', action='store_true', 
                        help='彻底禁用LLM参与演算，无需安装llama_cpp。')
    parser.add_argument('--load-save', type=str, default=None,
                        help='从指定的存档文件加载并开始模拟。')
    parser.add_argument('--fast-forward', action='store_true',
                        help='快速演化模式，仅显示进度条和周期性报告。')
    parser.add_argument('--preview-cycle', action='store_true',
                        help='快速预览永劫轮回与情绪彩色输出（缩短阶段与人口规模）。')
    parser.add_argument('--bulk-cycles-target', type=int, default=1,
                        help='在永劫轮回中连续运行指定轮回数（默认1）。')
    # --- 帝皇权柄参数 ---
    parser.add_argument('--enable-emperor', action='store_true',
                        help='启用帝皇权柄（图情绪学习），通过热键打开面板。')
    parser.add_argument('--ai-library-path', type=str, default=None,
                        help='AI文库JSON路径（含角色traits/behaviors/relations）。')
    parser.add_argument('--emperor-hotkey', type=str, default='e',
                        help='帝皇权柄打开/关闭热键（默认ctrl+e）。')
    # --- 阶段拉伸参数 ---
    parser.add_argument('--phase-multiplier', type=float, default=None,
                        help='按比例拉伸各阶段结束代数（例如 10 表示延长为原来的10倍）。')
    parser.add_argument('--assistant-cli', action='store_true',
                        help='启动白厄助手命令行模式（工具+对白）。')
    parser.add_argument('--assistant-role', choices=['baie','laigushi'], default='baie',
                        help='助手角色：baie（白厄，伙伴化口吻）或 laigushi（来古士，崇敬与典仪）。')
    parser.add_argument('--assistant-once', type=str, default=None,
                        help='助手一次性模式：直接处理给定文本并退出。')
 
    args = parser.parse_args() # 定义为模块变量以便run_simple访问
 
    # 根据参数更配
    if args.disable_llm:
        config['llm']['enable_llm'] = False
        logger.info("\033[93m命令行参数 --disable-llm 已启用，LLM功能已彻底禁用。\033[0m")
    
    if args.fast_forward:
        # 找到控制台处理器并抑制其输出，以实现快速模式
        found_handler = False
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stdout:
                logger.info("\033[93m快速演化模式已启用。控制台输出将受到抑制。\033[0m")
                handler.setLevel(logging.CRITICAL + 1) # 将等级设为极高，使其忽略所有常规日志
                found_handler = True
        if not found_handler:
             logger.warning("警告：无法找到控制台日志处理器，--fast-forward可能无法完全生效。")

    if args.preview_cycle:
        # 缩短阶段与人口规模，快速进入永劫轮回以预览彩色情绪输出
        config['simulation_phases']['INORGANIC_PHASE_END'] = 5
        config['simulation_phases']['ORGANIC_PHASE_END'] = 8
        config['simulation_phases']['HUMAN_PHASE_END'] = 12
        config['simulation_phases']['TOTAL_SIMULATION_END'] = 20
        config['simulation']['num_initial_entities'] = 60
        config['simulation']['population_soft_cap'] = 120
        config['simulation']['population_hard_cap'] = 200
        logger.info("\033[92m预览模式已启用：阶段与人口已缩短，将快速进入永劫轮回。\033[0m")

    # 新增：助手CLI模式，优先于模拟运行
    if args.assistant_cli or args.assistant_once:
        try:
            ao = AssistantOrchestrator(role=args.assistant_role)
            if args.assistant_once:
                out = ao.handle_user_input(args.assistant_once)
                if out.get("mode") == "dialogue":
                    for ln in out.get("lines", []):
                        print(ln)
                else:
                    res = out.get("result", {})
                    text = res.get("text") or str(res)
                    print(text)
            else:
                print(f"助手({args.assistant_role})已启动。输入内容，输入 exit/quit 退出。")
                while True:
                    try:
                        q = input("> ").strip()
                    except EOFError:
                        break
                    if not q or q.lower() in ("exit", "quit"):
                        break
                    out = ao.handle_user_input(q)
                    if out.get("mode") == "dialogue":
                        for ln in out.get("lines", []):
                            print(ln)
                    else:
                        res = out.get("result", {})
                        text = res.get("text") or str(res)
                        print(text)
        except Exception as e:
            logger.warning(f"assistant CLI failed: {e}")
        sys.exit(0)

    # 在所有覆写之后应用阶段拉伸
    if args.phase_multiplier is not None:
        try:
            factor = float(args.phase_multiplier)
            if factor <= 0:
                logger.warning("阶段拉伸系数无效（需>0），忽略 --phase-multiplier。")
            else:
                for k in ['INORGANIC_PHASE_END','ORGANIC_PHASE_END','HUMAN_PHASE_END','TOTAL_SIMULATION_END']:
                    config['simulation_phases'][k] = int(config['simulation_phases'][k] * factor)
                logger.info(f"\033[92m已按系数 {factor} 拉伸阶段长度。\033[0m")
        except Exception as _e:
            logger.warning(f"应用阶段拉伸失败: {_e}")

    run_simple(args.load_save)
