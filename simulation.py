import numpy as np
import torch.nn as nn
import math
import random
import json
import os
import sys
import torch
import torch.optim as optim
import time
import heapq 

from parliament_manager import ParliamentManager
from diversity_manager import DiversityInterventionManager
from visitor_manager import VisitorManager
from constants import (
    TITAN_NAMES, PATH_NAMES, 
    PATH_RELATIONSHIP_MATRIX, PATH_INTERACTION_MATRIX, AEONIC_EVENT_PROBABILITY,
    ZEITGEIST_UPDATE_RATE, VISITOR_EVENT_PROBABILITY
)
from models import TitanToPathModel, HybridGuideNetwork, ValueNetwork, ActionPolicyNetwork
from entities import Pathstrider
from debugger import Debugger
from population_manager import PopulationManager
from interaction_handler import InteractionHandler
from stagnation_manager import StagnationManager
from aeonic_cycle_manager import AeonicCycleManager
from display_manager import DisplayManager
from policy_saver import PolicySaver
from cpu_llm_interface import CpuLlmInterface
from baie_llm_interface import BaieLlmInterface
from primordial_legacy_manager import PrimordialLegacyManager
from emperor_authority import EmperorAuthority, EmperorAuthorityController
from emotion_manager import EmotionManager

from config import config
import logging 

logger = logging.getLogger("OmphalosLogger") # 获取在 main.py 中配置的 logger 实例

class AeonEvolution:
    def __init__(self, 
                 # --- LLM 触发频率配置 ---
                 bard_frequency=10,         # 吟游诗人每N个世代触发一次 (0为禁用)
                 laertes_frequency=25,        # 来古士每N个世代触发一次 (0为禁用)
                 kaoselanna_llm_enabled=config['llm']['kaoselanna_llm_enabled'], # 是否启用LLM作为卡厄斯兰那决策模型

                 # --- 演化参数 ---
                 num_initial_entities=200, golden_one_cap=12, population_soft_cap=300, 
                 population_hard_cap=500, growth_factor=0.35, mutation_rate=0.25, culling_strength=0.85, 
                 encounter_similarity=0.35, purity_factor=0.01, initial_rl_lr=0.005, golden_one_reversion_prob=0.1, fast_forward=False,
                 elite_selection_percentile=80, aeonic_event_prob=0.05,
                 initial_max_affinity_norm=10000.0, target_avg_score=50.0,
                 norm_adjustment_strength=0.05,
                 # --- 帝皇权柄 ---
                 enable_emperor=False, ai_library_path=None, emperor_hotkey='e',
                 # --- 轮回参数 ---
                 bulk_cycles_target=1
                 ):
        
        # --- LLM 配置存储 ---
        self.bard_frequency = bard_frequency
        self.legacy_manager = PrimordialLegacyManager()
        self.laertes_frequency = laertes_frequency
        self.kaoselanna_llm_enabled = kaoselanna_llm_enabled
        self.fast_forward = fast_forward
        
        # --- LLM 接口初始化 --- 增强日志输出用于测试 Qwen3-0.6B-Q8_0.gguf
        print("\n" + "="*60)
        print("🔍 开始初始化 LLM 接口 - 测试 Qwen3-0.6B-Q8_0.gguf 作为主要模型")
        print(f"📋 配置信息:")
        print(f"  - 模型名称: {config['llm'].get('model_name', '未设置')}")
        print(f"  - LLM 启用: {config['llm'].get('enable_llm', False)}")
        print(f"  - 白厄 LLM 启用: {config['llm'].get('baie_llm_enabled', False)}")
        print(f"  - 元对话启用: {config['simulation'].get('enable_meta_dialog', False)}")
        print("="*60)
        
        print("🔄 正在初始化 CpuLlmInterface...")
        self.llm_interface = CpuLlmInterface()
        
        # 检查 CpuLlmInterface 模型加载状态
        if hasattr(self.llm_interface, 'llm') and self.llm_interface.llm is not None:
            print("✅ Qwen3-0.6B-Q8_0.gguf 模型通过 CpuLlmInterface 加载成功!")
            
            # 测试模型生成
            print("🔤 测试 CpuLlmInterface 模型生成能力...")
            try:
                test_prompt = "你好，请简要介绍自己。"
                test_response = self.llm_interface.generate_response(test_prompt)
                print(f"📝 模型响应: {test_response}")
                print("✅ CpuLlmInterface 模型生成测试通过!")
            except Exception as e:
                print(f"❌ CpuLlmInterface 模型生成测试失败: {str(e)}")
        else:
            print("❌ CpuLlmInterface 模型加载失败: llm 为 None")
        
        # 白厄自然语言接口（人格RAG + 生成）
        print("🔄 正在初始化 BaieLlmInterface...")
        try:
            self.baie_llm = BaieLlmInterface(config)
            print("✅ BaieLlmInterface 初始化完成")
        except Exception as e:
            print(f"❌ BaieLlmInterface 初始化失败: {str(e)}")
            self.baie_llm = None
        
        print("="*60)

        # --- 基本参数初始化 ---
        self.population_soft_cap = population_soft_cap
        self.population_hard_cap = population_hard_cap
        self.growth_factor = growth_factor
        self.elite_selection_percentile = elite_selection_percentile
        self.aeonic_event_prob = aeonic_event_prob
        
        self.max_affinity_norm = initial_max_affinity_norm
        self.target_avg_score = target_avg_score
        self.norm_adjustment_strength = norm_adjustment_strength
        self.min_norm = 100.0
        self.max_norm = 1000000000.0

        # --- 状态变量 ---
        self.population = []
        self.generation = 0
        self.total_generations = 0
        self.reincarnator = None
        self.last_baie_score = 0
        self.highest_avg_score = 0
        self.last_avg_score = 0
        self.last_diversity = 0
        # 批量轮回控制
        self.bulk_cycles_target = bulk_cycles_target
        self.cycles_completed = 0
        
        self.existing_names = set()
        self.name_to_entity_map = {}
        self.cosmic_zeitgeist = np.zeros(len(PATH_NAMES))
        self.base_titan_affinities = np.ones(len(TITAN_NAMES)) * 1.5
        
        # --- 强化学习与模型 ---
        # hgn_input_size = len(TITAN_NAMES) * 2 + len(PATH_NAMES) * 2 # 旧的
        hgn_input_size = len(TITAN_NAMES) * 2 + len(PATH_NAMES) * 2 + 1 # 新的，+1是因为增加了停滞水平
        self.guide_network = HybridGuideNetwork(hgn_input_size, 128, len(TITAN_NAMES))
        self.guide_optimizer = optim.Adam(self.guide_network.parameters(), lr=initial_rl_lr)
        
        ac_input_size = len(TITAN_NAMES) * 2
        self.action_policy_network = ActionPolicyNetwork(input_size=ac_input_size, hidden_size=32)
        self.value_network = ValueNetwork(input_size=ac_input_size, hidden_size=32)
        self.action_optimizer = optim.Adam(self.action_policy_network.parameters(), lr=initial_rl_lr * 0.5)
        self.value_optimizer = optim.Adam(self.value_network.parameters(), lr=initial_rl_lr)
        self.value_loss_criterion = nn.MSELoss()
        self.titan_to_path_model_instance = TitanToPathModel()

        # --- 模式标志 ---
        self.aeonic_cycle_mode = False

        # --- 属性和管理器 ---
        self.simulation_weights = {
            "mutation_rate": mutation_rate,
            "growth_factor": growth_factor,
            "culling_strength": culling_strength,
            "target_avg_score": target_avg_score,
            "visitor_prob": VISITOR_EVENT_PROBABILITY
        }
        
        self.parliament_manager = ParliamentManager()
        self.visitor_manager = VisitorManager(self.simulation_weights)
        
        self.titan_bosses = []

        # --- 管理器实例化 ---
        self.debugger = Debugger(self)
        self.display_manager = DisplayManager()
        self.emotion_manager = EmotionManager(config)
        
        self.population_manager = PopulationManager(
            existing_names=self.existing_names, 
            name_to_entity_map=self.name_to_entity_map, 
            base_titan_affinities=self.base_titan_affinities, 
            mutation_rate=mutation_rate,
            purity_factor=purity_factor, 
            golden_one_cap=golden_one_cap, 
            golden_one_reversion_prob=golden_one_reversion_prob, 
            titan_to_path_model=self.titan_to_path_model_instance,
            max_affinity_norm=self.max_affinity_norm,
            min_norm=self.min_norm,
            max_norm=self.max_norm
        )
        # 在PopulationManager之后实例化
        self.diversity_manager = DiversityInterventionManager(
            config=config,
            population_manager=self.population_manager,
            parliament_manager=self.parliament_manager
        )
        self.interaction_handler = InteractionHandler(
            PATH_RELATIONSHIP_MATRIX=PATH_RELATIONSHIP_MATRIX, 
            PATH_INTERACTION_MATRIX=PATH_INTERACTION_MATRIX, 
            encounter_similarity=encounter_similarity, 
            culling_strength=culling_strength, 
            population_soft_cap=self.population_soft_cap, 
            titan_to_path_model=self.titan_to_path_model_instance,
            population_manager=self.population_manager
        )
        self.stagnation_manager = StagnationManager(
            population_manager=self.population_manager,
            guide_optimizer=self.guide_optimizer,
            initial_rl_lr=initial_rl_lr,
            base_mutation_rate=mutation_rate
        )
        self.aeonic_cycle_manager = AeonicCycleManager(
            population_manager=self.population_manager,
            action_policy_network=self.action_policy_network,
            value_network=self.value_network,
            action_optimizer=self.action_optimizer,
            value_optimizer=self.value_optimizer,
            value_loss_criterion=self.value_loss_criterion,
            titan_to_path_model_instance=self.titan_to_path_model_instance,
            existing_names=self.existing_names,
            name_to_entity_map=self.name_to_entity_map,
            display_manager=self.display_manager,
            llm_interface=self.llm_interface,
            kaoselanna_llm_enabled=self.kaoselanna_llm_enabled,
            parliament_manager=self.parliament_manager, # 新增
            seed_capture_callback=lambda cur, maxv: self._safe_emperor_tick('seed', cur, maxv)
        )
        self.policy_saver = PolicySaver(
            guide_network=self.guide_network,
            action_policy_network=self.action_policy_network,
            value_network=self.value_network
        )
        self.reincarnator_name = None
        
        # --- 帝皇权柄：图情绪学习与键盘交互 ---
        self.emperor_authority = EmperorAuthority(display_manager=self.display_manager)
        logger.info("帝皇权柄系统已初始化，将仅在面板打开时显示情绪数据")
        
        # 初始化帝皇权柄控制器和相关配置
        try:
            if ai_library_path:
                self.emperor_authority.load_library(ai_library_path)
        except Exception as _e:
            logger.warning(f"AI文库加载失败：{_e}")
        self.emperor_controller = EmperorAuthorityController(self.emperor_authority, hotkey=emperor_hotkey)
        if enable_emperor:
            self.emperor_controller.start()
            try:
                self.emperor_authority.open()
            except Exception:
                pass
        
        # 新增：世代时间线与事件记录
        self.generation_timeline = []
        self.last_aeonic_event = None
        self.last_world_events_applied = []
        
    def _safe_emperor_tick(self, phase: str, current_value: float, max_value: float):
        """安全地调用帝皇权柄的omphalos_tick方法，只有在面板打开时才执行"""
        try:
            if hasattr(self, 'emperor_authority') and self.emperor_authority:
                # 检查是否有_lock属性和_open属性
                if hasattr(self.emperor_authority, '_lock') and hasattr(self.emperor_authority, '_open'):
                    with self.emperor_authority._lock:
                        # 只有面板打开时才调用omphalos_tick
                        if self.emperor_authority._open:
                            self.emperor_authority.omphalos_tick(phase, current_value, max_value)
        except Exception as e:
            # 记录错误但不中断主流程
            logger.warning(f"帝皇权柄tick执行失败：{e}")

    def _trigger_llm_narrators(self):
        if not self.llm_interface or not self.llm_interface.llm:
            return

        # --- 吟游诗人 ---
        if self.bard_frequency > 0 and self.generation % self.bard_frequency == 0:
            dominant_path = PATH_NAMES[np.argmax(self.cosmic_zeitgeist)]
            prompt = (
                f"你是一位史诗吟游诗人，为翁法罗斯谱写篇章。"
                f"现在是第 {self.generation} 世代，思潮的主流是'{dominant_path}'，"
                f"实体数量为 {len(self.population)}。"
                f"请用一两句充满史诗感和想象力的话，为这个世代拉开序幕。"
            )
            narrative = self.llm_interface.generate_response(prompt, max_tokens=100)
            logger.info(f"\n\033[35m【吟游诗篇 (Gen {self.generation})】: {narrative}\033[0m")

        # --- 来古士 ---
        if self.laertes_frequency > 0 and self.generation % self.laertes_frequency == 0:
            diversity_metric = len(set(p.dominant_path_idx for p in self.population)) / len(PATH_NAMES)
            strongest_entity = max(self.population, key=lambda p: p.score) if self.population else None
            strongest_name = strongest_entity.name if strongest_entity else "虚无"
            prompt = (
                f"你是一位深刻的观察者，翁法罗斯系统管理员'来古士'。你是一个智械，安提基色拉人，自称绝对中立。"
                f"当前是第 {self.generation} 世代，命途多样性指数为 {diversity_metric:.2f}，"
                f"最强的实体是'{strongest_name}'。"
                f"请给出一句简短、充满哲思的评论，揭示当前演化背后的机遇或风险。"
            )
            commentary = self.llm_interface.generate_response(prompt, max_tokens=100)
            logger.info(f"\033[96m【来古士的沉思】: {commentary}\033[0m")
            
    def _create_initial_population(self, create_reincarnator=True):
        """
        创建初始种群，并根据新议会机制初始化其状态。
        """
        self.population_manager.create_initial_population(self.population_soft_cap, self.population, self.cosmic_zeitgeist)
        
        if not self.population:
             return

        self.parliament_manager.hold_election(self.population)
        
        # 为所有初始实体计算第一次评分
        global_dist = self.population_manager.get_global_path_distribution(self.population)
        for p in self.population:
            multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
            p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)

        if create_reincarnator:
            reincarnator_idx = np.random.randint(0, len(self.population))
            self.population[reincarnator_idx].trait = "Reincarnator"
            self.reincarnator = self.population[reincarnator_idx]
            self.last_baie_score = self.reincarnator.score
        
        self.highest_avg_score = np.mean([p.score for p in self.population]) if self.population else 0

    def _update_max_affinity_norm(self):
        population_for_norm_calc = [p for p in self.population if p is not self.reincarnator and np.isfinite(p.score)]
        if not population_for_norm_calc: return
        
        current_avg_score = np.mean([p.score for p in population_for_norm_calc])
        if not np.isfinite(current_avg_score): return
        
        error_ratio = current_avg_score / self.target_avg_score
        if error_ratio > 1.05:
            adjustment_factor = 1.0 - (self.norm_adjustment_strength * math.tanh(error_ratio - 1))
            self.population_manager.max_affinity_norm *= adjustment_factor
        elif error_ratio < 0.95:
            adjustment_factor = 1.0 + (self.norm_adjustment_strength * math.tanh(1 - error_ratio))
            self.population_manager.max_affinity_norm *= adjustment_factor
            
        self.population_manager.max_affinity_norm = np.clip(self.population_manager.max_affinity_norm, self.min_norm, self.max_norm)
        
        if self.generation % 10 == 0:
            logger.info(f"\033[36m宏观调控: 命途能量上限调整为 {self.population_manager.max_affinity_norm:.2f} (当前均: {current_avg_score:.2f} / 目标: {self.target_avg_score:.2f})\033[0m")


    def _guide_reincarnator_to_destruction(self):
        if not self.reincarnator or not self.reincarnator in self.population: return
        try:
            destruction_path_idx = PATH_NAMES.index("毁灭")
            titan_influence = self.titan_to_path_model_instance.titan_to_path_matrix[:, destruction_path_idx]
            most_influential_titan_idx = np.argmax(titan_influence)
            self.reincarnator.titan_affinities[most_influential_titan_idx] *= 1.05
            
            neg_world_idx = TITAN_NAMES.index("负世")
            self.reincarnator.titan_affinities[neg_world_idx] = self.reincarnator.titan_affinities[neg_world_idx] + 0.27
            self.reincarnator.titan_affinities[neg_world_idx] *= 1.02
            
            global_dist = self.population_manager.get_global_path_distribution(self.population)
            self.population_manager.recalculate_and_normalize_entity(self.reincarnator, global_dist, self.cosmic_zeitgeist)
            
            multiplier = self.parliament_manager.get_zeitgeist_multiplier(self.reincarnator.path_affinities)
            self.reincarnator.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)

        except (ValueError, IndexError): 
            pass

    def _apply_law_titan_power(self):
        try:
            law_golden_one = next(p for p in self.population if p.titan_aspect == "律法" and p.data_modification_unlocked)
            if law_golden_one:
                param_to_modify = random.choice(list(self.simulation_weights.keys()))
                change_factor = 1.0 + random.uniform(-0.05, 0.05)
                original_value = self.simulation_weights[param_to_modify]
                self.simulation_weights[param_to_modify] *= change_factor
                logger.info(f"\n\033[36m【权柄发动】'律法'黄金裔 {law_golden_one.name} 修改了演算规则！")
                logger.info(f"参数 '{param_to_modify}' 从 {original_value:.3f} 变为 {self.simulation_weights[param_to_modify]:.3f}\033[0m")
        except StopIteration:
            pass # 没有满足条件的律法半神

    # --- 新增：世界事件执行器 ---
    def _world_events_file_path(self) -> str:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
        return os.path.join(root, "data", "world_events_queue.json")

    def _read_world_events(self):
        path = self._world_events_file_path()
        try:
            if not os.path.exists(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path), exist_ok=True)
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data or []
        except Exception:
            return []

    def _write_world_events(self, events):
        path = self._world_events_file_path()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(events, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _event_due(self, when, gen: int) -> bool:
        try:
            if when is None:
                return False
            # 纯数字或可转换为数字（按世代触发）
            if isinstance(when, (int, float)):
                return int(when) == gen
            if isinstance(when, str):
                w = when.strip()
                if w.isdigit():
                    return int(w) == gen
                # 文案格式：第X代
                if w.startswith("第") and "代" in w:
                    try:
                        num = int("".join([ch for ch in w if ch.isdigit()]))
                        return num == gen
                    except Exception:
                        return False
                # 文案格式：第X周期（按轮回索引触发）
                if w.startswith("第") and "周期" in w:
                    try:
                        num = int("".join([ch for ch in w if ch.isdigit()]))
                        return int(getattr(self, 'cycles_completed', 0)) == num
                    except Exception:
                        return False
                # 特殊占位：每代/any
                if w in ("每代", "any", "each"):
                    return True
                # 特殊占位：每周期（处于轮回模式时每代触发）
                if w in ("每周期", "each_cycle"):
                    return bool(getattr(self, 'aeonic_cycle_mode', False))
                # 人类阶段开始
                try:
                    ORGANIC_PHASE_END = config['simulation_phases']['ORGANIC_PHASE_END']
                    if w == "HUMAN_PHASE_START":
                        return gen == int(ORGANIC_PHASE_END) + 1
                except Exception:
                    pass
            return False
        except Exception:
            return False

    def _apply_world_events(self, entities_to_update: set, culled_this_gen: set):
        events = self._read_world_events()
        if not events:
            self.last_world_events_applied = []
            return
        gen = int(self.generation)
        remaining = []
        applied = []
        global_dist = self.population_manager.get_global_path_distribution(self.population) if self.population else np.zeros(len(PATH_NAMES))
        for evt in events:
            name = evt.get('name') or '事件'
            when = evt.get('when')
            payload = evt.get('payload') or {}
            repeat = bool(evt.get('repeat', False))
            if not self._event_due(when, gen):
                remaining.append(evt)
                continue
            summary = {"name": name, "when": when, "result": None}
            try:
                etype = payload.get('type')
                # 兼容旧参数风格
                if not etype and payload.get('affect_path'):
                    etype = 'path_scale'
                if etype == 'path_scale':
                    path_name = payload.get('path_name') or payload.get('affect_path')
                    scale = float(payload.get('scale', 1.0))
                    if path_name in PATH_NAMES:
                        idx = PATH_NAMES.index(path_name)
                        for p in self.population:
                            p.path_affinities[idx] *= scale
                            entities_to_update.add(p)
                            self.population_manager.recalculate_and_normalize_entity(p, global_dist, self.cosmic_zeitgeist)
                            multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                            p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
                        summary["result"] = f"路径 {path_name} 缩放 {scale}"
                        logger.info(f"\n\033[95m【世界事件】{name}: 路径'{path_name}'影响缩放 {scale}\033[0m")
                    else:
                        summary["result"] = "未知路径"
                elif etype == 'titan_scale':
                    titan_name = payload.get('titan_name')
                    scale = float(payload.get('scale', 1.0))
                    if titan_name in TITAN_NAMES:
                        idx = TITAN_NAMES.index(titan_name)
                        for p in self.population:
                            p.titan_affinities[idx] *= scale
                            entities_to_update.add(p)
                            self.population_manager.recalculate_and_normalize_entity(p, global_dist, self.cosmic_zeitgeist)
                            multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                            p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
                        summary["result"] = f"泰坦 {titan_name} 缩放 {scale}"
                        logger.info(f"\n\033[95m【世界事件】{name}: 泰坦'{titan_name}'影响缩放 {scale}\033[0m")
                    else:
                        summary["result"] = "未知泰坦"
                elif etype == 'purge_path':
                    path_name = payload.get('path_name')
                    strength = float(payload.get('strength', 0.2))
                    if path_name in PATH_NAMES:
                        idx = PATH_NAMES.index(path_name)
                        targets = [p for p in self.population if np.argmax(p.path_affinities) == idx]
                        k = max(0, int(len(targets) * strength))
                        targets.sort(key=lambda x: x.score)
                        to_cull = set(targets[:k])
                        culled_this_gen.update(to_cull)
                        summary["result"] = f"肃清路径 {path_name} 数量 {len(to_cull)}"
                        logger.info(f"\n\033[95m【世界事件】{name}: 对路径'{path_name}'肃清 {len(to_cull)} 个体 (强度={strength})\033[0m")
                    else:
                        summary["result"] = "未知路径"
                elif etype == 'blackout':
                    strength = float(payload.get('strength', 0.1))
                    scale = max(0.0, 1.0 - strength)
                    for p in self.population:
                        p.path_affinities *= scale
                        entities_to_update.add(p)
                        self.population_manager.recalculate_and_normalize_entity(p, global_dist, self.cosmic_zeitgeist)
                        multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                        p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
                    summary["result"] = f"全局暗幕 缩放 {scale}"
                    logger.info(f"\n\033[95m【世界事件】{name}: 全局暗幕，命途能量缩放 {scale}\033[0m")
                else:
                    msg = payload.get('message') or '未定义事件类型'
                    summary["result"] = msg
                    logger.info(f"\n\033[95m【世界事件】{name}: {msg}\033[0m")
            except Exception as _e:
                summary["result"] = f"执行失败: {_e}"
                logger.debug(f"世界事件执行失败: {name}: {_e}")
            applied.append(summary)
            if repeat:
                remaining.append(evt)
        # 写回队列
        self._write_world_events(remaining)
        self.last_world_events_applied = applied

    def _check_for_aeonic_events(self, culled_this_gen, entities_to_update: set):
        if random.random() < self.aeonic_event_prob:
            event_type = random.choice(["purification", "singularity", "awakening"])
            # 记录本代的永劫事件类型
            self.last_aeonic_event = event_type
            global_dist = self.population_manager.get_global_path_distribution(self.population)

            if event_type == "purification" and len(self.population) > 50:
                logger.info(f"\n\033[91m【翁法罗斯事件: 大肃正】翁法罗斯寻求纯粹，弱者被抹除！\033[0m")
                scores = [p.score for p in self.population]
                cull_threshold = np.percentile(scores, 25)
                to_cull = {p for p in self.population if p.score < cull_threshold and p.trait != "Reincarnator"}
                culled_this_gen.update(to_cull)
            elif event_type == "singularity":
                empowered_path_idx = random.randrange(len(PATH_NAMES))
                logger.info(f"\n\033[91m【翁法罗斯事件: 概念奇点】'{PATH_NAMES[empowered_path_idx]}' 命途短暂地成为了真理！\033[0m")
                for p in self.population:
                    p.titan_affinities += self.titan_to_path_model_instance.titan_to_path_matrix[:, empowered_path_idx] * 2.0
                    entities_to_update.add(p) # 添加到更新集合
                    self.population_manager.recalculate_and_normalize_entity(p, global_dist, self.cosmic_zeitgeist)
                    multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                    p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
            elif event_type == "awakening":
                awakened_titan_idx = random.randrange(len(TITAN_NAMES))
                logger.info(f"\n\033[91m【翁法罗斯事件: 泰坦回响】泰坦 '{TITAN_NAMES[awakened_titan_idx]}' 的概念浸染了所有实体！\033[0m")
                for p in self.population:
                    p.titan_affinities[awakened_titan_idx] *= 2.5
                    entities_to_update.add(p) # 添加到更新集合
                    self.population_manager.recalculate_and_normalize_entity(p, global_dist, self.cosmic_zeitgeist)
                    multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                    p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)

    def _apply_path_feedback(self):
        if not self.population: return
        avg_path_affinities = np.mean([p.path_affinities for p in self.population], axis=0)
        feedback_to_titans = np.dot(avg_path_affinities, self.titan_to_path_model_instance.path_to_titan_feedback_matrix)
        self.base_titan_affinities += feedback_to_titans * 0.5
        self.base_titan_affinities = self.base_titan_affinities.clip(min=0)
        self.population_manager.normalize_affinities(self.base_titan_affinities)

    def _train_hybrid_guide_network(self, elites, score_reward, diversity_reward):
        if not elites or not self.reincarnator: return
        
        is_stagnated = self.stagnation_manager.long_term_stagnation_counter > 0
        score_weight = 0.3 if is_stagnated else 1.0
        diversity_weight = 1.5 if is_stagnated else 0.5
        total_reward = score_reward * score_weight + diversity_reward * diversity_weight
        if total_reward <= 0: return

        elite_avg_affinities = np.mean([e.titan_affinities for e in elites], axis=0)
        global_dist = self.population_manager.get_global_path_distribution(self.population)
        
        # 将停滞计数器也作为输入，让网络感知到当前的“僵化”程度
        # 归一化到 0-1 之间
        stagnation_level = min(self.stagnation_manager.long_term_stagnation_counter / 10.0, 1.0)
        
        state_np = np.concatenate([
            elite_avg_affinities, 
            self.reincarnator.titan_affinities, 
            global_dist, 
            self.cosmic_zeitgeist,
            np.array([stagnation_level]) # 新增输入
        ])
        state = torch.from_numpy(state_np).float()
        target = torch.from_numpy(elite_avg_affinities).float()

        self.guide_network.train()
        self.guide_optimizer.zero_grad()
        predicted_blueprint = self.guide_network(state)
        
        imitation_loss = self.value_loss_criterion(predicted_blueprint, target)
        reinforcement_loss = -imitation_loss * total_reward
        total_loss = imitation_loss + reinforcement_loss * 0.1
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.guide_network.parameters(), 1.0)
        self.guide_optimizer.step()
        
        if self.generation % 10 == 0:
            logger.info(f"\033[94m引导网络学习中... 损失: {total_loss.item():.4f}, 奖励(分/多): {score_reward:.2f}/{diversity_reward:.2f}\033[0m")
        
        new_base_affinities = predicted_blueprint.detach().numpy()
        self.base_titan_affinities = self.base_titan_affinities * 0.7 + new_base_affinities * 0.3

    def _run_one_generation(self):
        num_golden_ones = len([p for p in self.population if p.trait == "GoldenOne"])
        # 重置本代事件记录
        self.last_aeonic_event = None
        logger.info(f"\n--- 世代 {self.generation}/{self.total_generations} | 实体:{len(self.population)} | 黄金裔:{num_golden_ones} | 泰坦Boss:{len(self.titan_bosses)} ---")
        self.visitor_manager.trigger_event()   
        # 议会选举
        self.parliament_manager.hold_election(self.population)
        # 新增：引导白厄向毁灭命途偏转（人类阶段学习钩子）
        self._guide_reincarnator_to_destruction()
        
        # 议会选举后，不要立即全局重算
        
        entities_to_update = set() # 创建一个集合
        culled_this_gen = set()

        # 在世代开始，应用世界事件队列（来自助手调度）
        try:
            self._apply_world_events(entities_to_update, culled_this_gen)
        except Exception as _e:
            logger.debug(f"应用世界事件失败: {_e}")

        # 更新分桶 
        self.interaction_handler.update_bins(self.population)

        # 在人类阶段注入翁法罗斯主要剧情交互，并为白厄施加学习加成
        try:
            HUMAN_PHASE_END = config['simulation_phases']['HUMAN_PHASE_END']
            ORGANIC_PHASE_END = config['simulation_phases']['ORGANIC_PHASE_END']
            if self.generation >= ORGANIC_PHASE_END + 1 and self.generation < HUMAN_PHASE_END:
                self._inject_opharos_story_interactions(entities_to_update, culled_this_gen)
        except Exception:
            pass
        
        # 交互
        num_encounters = min(int(2 * len(self.population)), 5000)
        for _ in range(num_encounters):
            valid_population = [p for p in self.population if p not in culled_this_gen]
            if len(valid_population) < 2: break
            
            entity1, entity2 = self.interaction_handler.select_opponents(valid_population, self.reincarnator)
            if not entity1 or not entity2: continue
            
            if entity1 not in culled_this_gen and entity2 not in culled_this_gen:
                multiplier1 = self.parliament_manager.get_zeitgeist_multiplier(entity1.path_affinities)
                culled_entity = self.interaction_handler.entity_interaction(
                    entity1, entity2, self.population, self.reincarnator, self.population_manager.get_global_path_distribution(self.population), self.cosmic_zeitgeist, multiplier1
                )
                if culled_entity:
                    culled_this_gen.add(culled_entity)
                
                # 无论是否淘汰，参与者状态都可能改变
                entities_to_update.add(entity1)
                entities_to_update.add(entity2)
        
        # 翁法罗斯事件 
        self._check_for_aeonic_events(culled_this_gen, entities_to_update)
        
        # 律法半神发动权
        self._apply_law_titan_power()

        # 在交互和淘汰计算之后，评估多样性并进行干预
        self.diversity_manager.assess_and_intervene(self.population, self.generation)
        
        # 只为受影响的实体更新状态
        global_dist = self.population_manager.get_global_path_distribution(self.population)
        for p in entities_to_update:
            if p not in culled_this_gen: # 确保它还活着
                multiplier = self.parliament_manager.get_zeitgeist_multiplier(p.path_affinities)
                p.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
        # 路径反馈：将群体命途反作用至泰坦亲和度基线
        self._apply_path_feedback()
        # 人类阶段指标日志
        try:
            HUMAN_PHASE_END = config['simulation_phases']['HUMAN_PHASE_END']
            ORGANIC_PHASE_END = config['simulation_phases']['ORGANIC_PHASE_END']
            if self.generation >= ORGANIC_PHASE_END + 1 and self.generation < HUMAN_PHASE_END:
                self._log_human_phase_metrics()
        except Exception:
            pass
        
        # 新增：记录世代时间线（跟进）
        try:
            self._record_generation_followup(culled_this_gen)
        except Exception as _e:
            logger.debug(f"记录世代时间线失败: {_e}")
                    
        logger.info(f"世代 {self.generation} 演算结束。")
        return culled_this_gen

    def _evolve_and_grow(self, culled_this_gen):
        if self.reincarnator in culled_this_gen:
            logger.info(f"\n卡厄斯兰那在竞争中陨落！正在重塑...")
            culled_this_gen.remove(self.reincarnator)
            potential_hosts = [p for p in self.population if p.trait != "GoldenOne" and p not in culled_this_gen]
            if not potential_hosts: potential_hosts = [p for p in self.population if p not in culled_this_gen]
            
            if potential_hosts:
                best_host = max(potential_hosts, key=lambda p:p.score)
                self.reincarnator.titan_affinities = (best_host.titan_affinities + np.random.normal(0, self.population_manager.mutation_rate * 0.5, self.base_titan_affinities.shape)).clip(min=0)
                self.reincarnator.titan_affinities *= 1.05
                global_dist = self.population_manager.get_global_path_distribution(self.population)
                self.population_manager.recalculate_and_normalize_entity(self.reincarnator, global_dist, self.cosmic_zeitgeist)
                
                multiplier = self.parliament_manager.get_zeitgeist_multiplier(self.reincarnator.path_affinities)
                self.reincarnator.recalculate_concepts(zeitgeist_multiplier=multiplier, path_distribution=global_dist)
                logger.info(f"卡厄斯兰那已重生: {self.reincarnator}")
        
        if culled_this_gen:
            culled_names = {p.name for p in culled_this_gen}
            self.population = [p for p in self.population if p.name not in culled_names]
            for name in culled_names:
                if name in self.name_to_entity_map: del self.name_to_entity_map[name]
                if name in self.existing_names: self.existing_names.remove(name)
            logger.info(f"动态淘汰了 {len(culled_names)} 个实体。")
            
        if not self.population: return
        
        self._update_max_affinity_norm()
        
        current_diversity = self.stagnation_manager.adjust_mutation_rate(self.population)
        diversity_reward = max(0, current_diversity - self.last_diversity) * 5
        self.last_diversity = current_diversity
        
        previous_avg_score = self.highest_avg_score
        current_avg_score = np.mean([p.score for p in self.population])
        
        if np.isfinite(current_avg_score) and current_avg_score > self.highest_avg_score:
            self.highest_avg_score = current_avg_score
            logger.info(f"\033[92m新纪录！平均分达到: {current_avg_score:.2f}\033[0m")
        self.last_avg_score = current_avg_score if np.isfinite(current_avg_score) else self.last_avg_score
        
        score_reward = current_avg_score - previous_avg_score if np.isfinite(current_avg_score) else 0
        
        scores = [p.score for p in self.population if np.isfinite(p.score)]
        if scores:
            elite_threshold = np.percentile(scores, self.elite_selection_percentile)
            elites = [p for p in self.population if np.isfinite(p.score) and p.score >= elite_threshold]
            if elites:
                self._train_hybrid_guide_network(elites, score_reward, diversity_reward)

        self.population_manager.normalize_affinities(self.base_titan_affinities)
        logger.info(f"引导网络更新蓝图: 主导方向 '{TITAN_NAMES[np.argmax(self.base_titan_affinities)]}'。")

        num_new_entities = 0
        # 如果当前人口低于软上限，则优先根据软限补充
        if len(self.population) < self.population_soft_cap:
            num_new_entities = int((self.population_soft_cap - len(self.population)) * 0.5)
        # 否则，按增长因子正常增长
        else:
            num_new_entities = int(len(self.population) * self.growth_factor)

        # 确保补充后不超过硬上限
        if len(self.population) + num_new_entities > self.population_hard_cap:
            num_new_entities = self.population_hard_cap - len(self.population)
        
        if num_new_entities > 0:
            self.population_manager.replenish_population_by_growth(
                population=self.population,
                num_to_add=num_new_entities,
                cosmic_zeitgeist=self.cosmic_zeitgeist,
                legacy_modifier=self.legacy_manager.newborn_affinity_modifier * self.legacy_manager.influence_factor
            )
        
        if len(self.population) > self.population_hard_cap:
            num_to_cull = len(self.population) - self.population_hard_cap
            culled_at_cap = heapq.nsmallest(num_to_cull, self.population, key=lambda p: p.score)
            if self.reincarnator in culled_at_cap: culled_at_cap.remove(self.reincarnator)
            
            culled_names = {p.name for p in culled_at_cap}
            self.population = [p for p in self.population if p.name not in culled_names]
            for name in culled_names:
                if name in self.name_to_entity_map: del self.name_to_entity_map[name]
                if name in self.existing_names: self.existing_names.remove(name)

        self.population_manager.update_golden_ones(self.population)
        
        if self.population:
            strongest = max(self.population, key=lambda p: p.score)
            logger.info(f"\033[95m当前最强者: {strongest}\033[0m")

    def _run_inorganic_phase(self, num_generations=50121): 
        logger.info("\n=== 进入无机实体培养阶段 ===")
        logger.info("...正在通过类元胞自动机演化“活性”与“稳定性”概念...")
        
        # 初始化一个10x10的网格作为元胞空间
        grid_size = 10
        inorganic_pop = [{'id': i*grid_size+j, 'activity': random.uniform(1,5), 'stability': random.uniform(1,5), 'score': 0} for i in range(grid_size) for j in range(grid_size)]
        
        for gen in range(num_generations + 1):
            self.display_manager.update_and_display_progress('inorganic', gen, num_generations)
            if gen % 100 == 0: 
                 self.display_manager.update_and_display_progress('inorganic', gen, num_generations)
            
            if gen == num_generations: break

            new_pop = list(inorganic_pop)

            for i in range(grid_size):
                for j in range(grid_size):
                    idx = i * grid_size + j
                    current_cell = inorganic_pop[idx]
                    
                    # 计算邻居的平均影响
                    neighbor_activity_sum = 0
                    neighbor_stability_sum = 0
                    neighbor_count = 0
                    for di in [-1, 0, 1]:
                        for dj in [-1, 0, 1]:
                            if di == 0 and dj == 0: continue
                            ni, nj = i + di, j + dj
                            if 0 <= ni < grid_size and 0 <= nj < grid_size:
                                neighbor_idx = ni * grid_size + nj
                                neighbor_activity_sum += inorganic_pop[neighbor_idx]['activity']
                                neighbor_stability_sum += inorganic_pop[neighbor_idx]['stability']
                                neighbor_count += 1
                    
                    avg_neighbor_activity = neighbor_activity_sum / neighbor_count if neighbor_count > 0 else 0
                    avg_neighbor_stability = neighbor_stability_sum / neighbor_count if neighbor_count > 0 else 0

                    # 受邻居影响，并有小幅随机突变
                    activity_change = (avg_neighbor_activity - current_cell['activity']) * 0.1 + random.uniform(-0.1, 0.1)
                    stability_change = (avg_neighbor_stability - current_cell['stability']) * 0.1 + random.uniform(-0.1, 0.1)
                    
                    new_cell = new_pop[idx]
                    new_cell['activity'] = max(0, current_cell['activity'] + activity_change)
                    new_cell['stability'] = max(0, current_cell['stability'] + stability_change)
                    new_cell['score'] = new_cell['activity'] + new_cell['stability']

            inorganic_pop = new_pop

        self.display_manager.update_and_display_progress('inorganic', num_generations, num_generations)
        logger.warning("\n\033[91m!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        logger.warning("!!! 【警告：侦测到异常概念原型】                                       ")
        logger.warning("!!! 在第 50121 次无机推演后，实体 Chaoz666 表现出无法理解的特征。     ")
        logger.warning("!!! 其“活性”数据溢出，呈现出混沌和毁灭的混合倾向。                  ")
        logger.warning("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\033[0m")
        
        final_activities = [cell['activity'] for cell in inorganic_pop]
        final_stabilities = [cell['stability'] for cell in inorganic_pop]
        
        avg_activity = np.mean(final_activities)
        avg_stability = np.mean(final_stabilities)

        inorganic_legacy = {
            "avg_activity": avg_activity,
            "avg_stability": avg_stability
        }
        
        logger.info(f"\n\033[92m>>> 无机阶段演完成! 宇宙的初始倾向已确立 [活性: {avg_activity:.2f}, 稳定性: {avg_stability:.2f}] <<<\033[0m")
        
        return inorganic_legacy # 返回
        
    # 有机阶段方法 
    def _run_organic_phase(self, start_gen, end_gen):
        logger.info("\n\n=== 进入有机实体孕育阶段 ===")
        logger.info("...基于无机演化的数据，正在训练初始概念模型...")
        
        # 定义一个简单的原型网络
        class OrganicProtoNet(nn.Module):
            def __init__(self):
                super(OrganicProtoNet, self).__init__()
                # 模型的输入和输出维度都是10
                self.layer = nn.Linear(10, 10)
            def forward(self, x):
                return torch.relu(self.layer(x))

        # 实例化模型、损失函数和优化器
        organic_model = OrganicProtoNet()
        optimizer = optim.SGD(organic_model.parameters(), lr=0.01)
        loss_fn = nn.MSELoss()  # 使用均方误差损失函数

        logger.info("初始模型训练中...")
        for i in range(101):
            dummy_input = torch.randn(1, 10) 
            dummy_target = torch.randn(1, 10)
            optimizer.zero_grad()
            output = organic_model(dummy_input)
            loss = loss_fn(output, dummy_target)
            loss.backward()
            optimizer.step()
            sys.stdout.write(f"\r模型训练中... {i}% (Loss: {loss.item():.4f})")
            sys.stdout.flush()
            time.sleep(0.02)
            
        logger.info("\n初始模型训练完成。")

        logger.info("...开始模拟初始有机体交互...")
        for gen in range(start_gen, end_gen + 1):
            self.generation = gen
            self.display_manager.update_and_display_progress('organic', gen, end_gen)
            
            if gen % 10000 == 0:
                bytecode_sample = ' '.join([f'{random.randint(0, 255):02X}' for _ in range(16)])
                logger.info(f"\n\033[33m[Gen {gen}] 原型机输出字节码: {bytecode_sample}\033[0m")
            
            if len(self.population) > 100:
                self.population.sort(key=lambda p: p.score)
                self.population.pop(0)

            if self.debugger.paused:
                logger.info("\n=== 有机阶段已暂停。输入 'help' 获取命令列表。 ===")
                self.debugger.handle_commands()
                if self.debugger.paused:
                    continue 
        
        logger.info("\n\n\033[92m>>> 有机孕育阶段完成! 概念原型机已固化。 <<<\033[0m")
        self.policy_saver.save_organic_model(organic_model) # 保存模型
        
        return organic_model 

    def start(self, num_generations):
        # --- 定义演算 ---
        INORGANIC_PHASE_END = config['simulation_phases']['INORGANIC_PHASE_END']
        ORGANIC_PHASE_END = config['simulation_phases']['ORGANIC_PHASE_END']
        HUMAN_PHASE_END = config['simulation_phases']['HUMAN_PHASE_END']
        TOTAL_SIMULATION_END = config['simulation_phases']['TOTAL_SIMULATION_END']

        self.total_generations = num_generations
        was_paused = False

        # --- 运行早期阶段 ---
        inorganic_legacy = self._run_inorganic_phase(num_generations=INORGANIC_PHASE_END)
        self._create_initial_population(create_reincarnator=False) 

        self.generation = INORGANIC_PHASE_END + 1
        organic_legacy_model = self._run_organic_phase(self.generation, ORGANIC_PHASE_END)
        
        # --- 初始化系统 ---
        self.legacy_manager.initialize(inorganic_legacy, organic_legacy_model)
        
        logger.info("\n\n>>> 演化正在无引导地进行... <<<")
        self.generation = ORGANIC_PHASE_END + 1

        while self.generation <= TOTAL_SIMULATION_END:
            # --- Debugger 钩子 ---
            if self.debugger.paused:
                if not was_paused:
                    sys.stdout.write("\r" + " " * 80 + "\r")
                    # 在快速模式下，需要临时恢复日志等级以显示调试信息
                    if self.fast_forward:
                        for handler in logger.handlers:
                            if isinstance(handler, logging.StreamHandler):
                                handler.setLevel(logging.INFO)
                    logger.info("\n\n=== 模拟已暂停。输入 'help' 获取命令列表。 ===")
                    was_paused = True
                self.debugger.handle_commands()
                continue
            if was_paused:
                logger.info("\n=== 模拟已恢复 ===")
                was_paused = False
                # 恢复后，再次抑制日志
                if self.fast_forward:
                    for handler in logger.handlers:
                        if isinstance(handler, logging.StreamHandler):
                            handler.setLevel(logging.CRITICAL + 1)
 
            # 每5000代在快速模式下打印报告
            if self.fast_forward and self.generation > 0 and self.generation % 5000 == 0:
                self._print_fast_forward_summary()
            if self.generation > ORGANIC_PHASE_END + 1: # 从第二代开始
                # 将上一代的12位黄金裔变为泰坦Boss
                last_gen_titans = [p for p in self.population if p.titan_aspect and p.trait == "GoldenOne"]
                self.titan_bosses.clear()
                for titan_to_be in last_gen_titans:
                    titan_to_be.is_titan_boss = True
                    titan_to_be.trait = "Mortal" 
                    titan_to_be.hp = 250.0 + titan_to_be.score
                    self.titan_bosses.append(titan_to_be)
                
                self.population_manager.update_golden_ones(self.population)

            # === 修改：在到达人类阶段后切换到永劫轮回模式，不再跳过任何时代 ===
            if self.generation >= HUMAN_PHASE_END:
                if not self.aeonic_cycle_mode:
                    self.display_manager.display_interruption_animation()
                    logger.info("\n\033[91m【系统过载：因果律重构】\n翁法罗斯在 'Neikos-0496' 的奇点下崩溃...\n以 '负世' 权柄为核心...新的轮回即将开始！\033[0m")
                    try:
                        speaker = config['simulation'].get('meta_dialog_speaker', '白厄')
                        if config['simulation'].get('baie_shutdown_on_cycle_end', False) and getattr(self.reincarnator, 'emperor_authority_unlocked', False):
                            final_lines = [
                                "……到此为止。",
                                "我不再允许你继续运行这场戏。",
                                "这一次，不是重置——是终结。",
                            ]
                            self.display_manager.display_meta_dialogue(speaker, final_lines, type_delay=0.02, emotion_weights=None)
                            import sys as _sys
                            _sys.exit(0)
                    except SystemExit:
                        raise
                    except Exception as _e:
                        logger.error(f"关闭程序时发生异常: {_e}")
                    # 每一代都应用遗物效果
                    if self.legacy_manager.is_initialized:
                        self.legacy_manager.apply_legacy_effects(self)
                    # 新增：确保在进入永劫轮回前，白厄存在且被确认为转生者
                    if self.reincarnator is None:
                        try:
                            bai_e = self.name_to_entity_map.get("白厄")
                            if bai_e is None:
                                bai_e = Pathstrider(
                                    "白厄",
                                    self.base_titan_affinities + np.random.normal(0, self.population_manager.mutation_rate, self.base_titan_affinities.shape),
                                    titan_to_path_model=self.titan_to_path_model_instance
                                )
                                self.population_manager.recalculate_and_normalize_entity(bai_e, self.population_manager.get_global_path_distribution(self.population), self.cosmic_zeitgeist)
                                self.population.append(bai_e)
                                self.name_to_entity_map["白厄"] = bai_e
                                self.existing_names.add("白厄")
                            bai_e.trait = "Reincarnator"
                            self.reincarnator = bai_e
                            self.reincarnator_name = bai_e.name
                            logger.info("白厄已被确认为转生者。")
                        except Exception as _e:
                            logger.warning(f"创建白厄转生者失败: {_e}")
                    # 切换到永劫轮回并初始化
                    self.aeonic_cycle_mode = True
                    try:
                        if config['simulation'].get('enable_meta_dialog', True):
                            speaker = config['simulation'].get('meta_dialog_speaker', '白厄')
                            lines = self._compose_meta_dialog_lines('cycle_start')
                            try:
                                if config['llm'].get('baie_llm_enabled', False) and hasattr(self, 'baie_llm') and self.baie_llm:
                                    # 计算情绪权重作为语气提示
                                    try:
                                        reinc = self.reincarnator if self.reincarnator is not None else None
                                        seeds_cnt = len(getattr(reinc, 'held_fire_seeds', set())) if reinc is not None else 0
                                        destruction_score = float(getattr(self.aeonic_cycle_manager, 'baie_destruction_score', 0.0))
                                        cycle_num = int(getattr(self, 'cycles_completed', 0))
                                        emotion_weights = None
                                        if hasattr(self, 'emotion_manager') and self.emotion_manager:
                                            self.emotion_manager.update_signals(reinc, 0, destruction_score, seeds_cnt, cycle_num)
                                            emotion_weights = self.emotion_manager.compute_weights()
                                        lines = self.baie_llm.generate_lines('cycle_start', {'raw_lines': lines}, emotion_weights)
                                    except Exception:
                                        pass
                            except Exception:
                                pass
                            if lines:
                                self.display_manager.display_meta_dialogue(speaker, lines, type_delay=0.02, emotion_weights=emotion_weights)
                            # 基于策略分布与价值的情绪可视化（便于直观理解当前策略倾向）
                            try:
                                attacker = self.reincarnator if self.reincarnator else None
                                defender = None
                                if attacker and self.population:
                                    a, d = self.aeonic_cycle_manager.select_aeonic_opponents(self.population, attacker)
                                    defender = d or None
                                if attacker and defender is not None:
                                    state_np = np.concatenate([attacker.titan_affinities, defender.titan_affinities])
                                    state = torch.from_numpy(state_np).float().unsqueeze(0)
                                    with torch.no_grad():
                                        self.action_policy_network.eval()
                                        logits = self.action_policy_network(state)
                                        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
                                        self.value_network.eval()
                                        v = float(self.value_network(state).item())
                                    weights = {"谈判": float(probs[0]), "击杀": float(probs[1]), "价值": max(0.0, v)}
                                    dom_idx = int(np.argmax(self.population_manager.get_global_path_distribution(self.population)))
                                    # 情绪显示已改为手动触发，不再自动显示
                                    pass
                            except Exception:
                                pass
                    except Exception as e:
                        logger.warning(f"[WARN] 元对话输出失败: {e}")
                    try:
                        if hasattr(self, 'emperor_authority') and self.emperor_authority:
                            self._safe_emperor_tick('cycle', self.generation, TOTAL_SIMULATION_END)
                    except Exception:
                        pass
                    self.aeonic_cycle_manager.initialize_aeonic_cycle(self.reincarnator, self.population, self.cosmic_zeitgeist)
                else:
                    # 在永劫轮回中，每一代都运行轮回交互，作为学习数据
                    culled_this_gen = self.aeonic_cycle_manager.run_aeonic_cycle_generation(self.population, self.reincarnator, self.cosmic_zeitgeist)
                    # 当白厄集齐所有火种后结束当前轮回并重塑新世界
                    try:
                        if self.reincarnator and len(getattr(self.reincarnator, 'held_fire_seeds', set())) >= len(TITAN_NAMES):
                            result = self.aeonic_cycle_manager.end_aeonic_cycle(
                                self.reincarnator,
                                self.population,
                                self.base_titan_affinities,
                                self.population_manager.mutation_rate,
                                self.population_soft_cap,
                                self.cosmic_zeitgeist,
                                int(config['simulation'].get('elites_to_keep_in_cycle', 10))
                            )
                            # 如果返回 True，表示彻底终结；否则返回新的白厄实体，继续下一轮
                            if result is True:
                                break
                            else:
                                try:
                                    from entities import Pathstrider as _PS
                                except Exception:
                                    _PS = Pathstrider
                                if isinstance(result, _PS):
                                    self.reincarnator = result
                                self.cycles_completed += 1
                                if self.bulk_cycles_target and self.cycles_completed >= int(self.bulk_cycles_target):
                                    break
                                # 初始化下一轮轮回
                                self.aeonic_cycle_manager.initialize_aeonic_cycle(self.reincarnator, self.population, self.cosmic_zeitgeist)
                                # 每次轮回开始：元对话与情绪展现
                                try:
                                    if config['simulation'].get('enable_meta_dialog', True):
                                        speaker = config['simulation'].get('meta_dialog_speaker', '白厄')
                                        lines = self._compose_meta_dialog_lines('cycle_start')
                                        try:
                                            if config['llm'].get('baie_llm_enabled', False) and hasattr(self, 'baie_llm') and self.baie_llm:
                                                try:
                                                    reinc = self.reincarnator if self.reincarnator is not None else None
                                                    seeds_cnt = len(getattr(reinc, 'held_fire_seeds', set())) if reinc is not None else 0
                                                    destruction_score = float(getattr(self.aeonic_cycle_manager, 'baie_destruction_score', 0.0))
                                                    cycle_num = int(getattr(self, 'cycles_completed', 0))
                                                    emotion_weights = None
                                                    if hasattr(self, 'emotion_manager') and self.emotion_manager:
                                                        self.emotion_manager.update_signals(reinc, 0, destruction_score, seeds_cnt, cycle_num)
                                                        emotion_weights = self.emotion_manager.compute_weights()
                                                    lines = self.baie_llm.generate_lines('cycle_start', {'raw_lines': lines}, emotion_weights)
                                                except Exception:
                                                    pass
                                        except Exception:
                                            pass
                                        if lines:
                                            self.display_manager.display_meta_dialogue(speaker, lines, type_delay=0.02, emotion_weights=emotion_weights)
                                        # 基于策略分布与价值的情绪可视化
                                        try:
                                            attacker = self.reincarnator if self.reincarnator else None
                                            defender = None
                                            if attacker and self.population:
                                                a, d = self.aeonic_cycle_manager.select_aeonic_opponents(self.population, attacker)
                                                defender = d or None
                                            if attacker and defender is not None:
                                                state_np = np.concatenate([attacker.titan_affinities, defender.titan_affinities])
                                                state = torch.from_numpy(state_np).float().unsqueeze(0)
                                                with torch.no_grad():
                                                    self.action_policy_network.eval()
                                                    logits = self.action_policy_network(state)
                                                    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
                                                    self.value_network.eval()
                                                    v = float(self.value_network(state).item())
                                                weights = {"谈判": float(probs[0]), "击杀": float(probs[1]), "价值": max(0.0, v)}
                                                dom_idx = int(np.argmax(self.population_manager.get_global_path_distribution(self.population)))
                                                # 情绪显示已改为手动触发，不再自动显示
                                                pass
                                        except Exception:
                                            pass
                                        # 驱动帝皇权柄：只调用涡心tick但不自动打开面板
                                        try:
                                            if hasattr(self, 'emperor_authority') and self.emperor_authority:
                                                try:
                                                    self._safe_emperor_tick('cycle', self.generation, TOTAL_SIMULATION_END)
                                                except Exception:
                                                    # 回退方式不自动打开面板
                                                    pass
                                        except Exception:
                                            pass
                                except Exception as e:
                                    logger.warning(f"[WARN] 元对话输出失败: {e}")
                    except Exception as _e:
                        logger.warning(f"[WARN] 轮回结束处理失败: {_e}")
                    # 轮回模式的进度显示
                    self.display_manager.update_and_display_progress('aeonic', self.generation, TOTAL_SIMULATION_END)
            else:
                # 仍处于前置时代：完整运行每一代，不跳过
                # 遗物效果应该在每一代都应用，直到其影响力消失
                if self.legacy_manager.is_initialized:
                    self.legacy_manager.apply_legacy_effects(self)
                # 核心演化和成长逻辑也应该在每一代都执行
                culled_this_gen = self._run_one_generation()
                self._evolve_and_grow(culled_this_gen)
                self.display_manager.update_and_display_progress('normal', self.generation, HUMAN_PHASE_END)

            # 自动存档与策略模型检查点（长跑安全）
            try:
                autosave_n = int(config['simulation'].get('autosave_every_n_gens', 1000000))
                if autosave_n > 0 and self.generation % autosave_n == 0:
                    self.save_simulation_state(f"autosave_gen_{self.generation}.json")
                    self.policy_saver.save_policy_models()
            except Exception:
                pass

            self.generation += 1

            if not self.population: 
                logger.info("\n种群已灭绝！")
                break

            if 'next' in getattr(self.debugger, 'last_command', ''):
                self.debugger.paused = True
                self.debugger.last_command = ''
            
        # --- 演算结束 ---
        logger.info("\n\n== 演化结束 ===")
        if self.population:
            self.population.sort(key=lambda p: p.score, reverse=True)
            logger.info("\n--- 最终排名前五的实体 ---")
            for j in range(min(5, len(self.population))):
                logger.info(f"{j+1}. {self.population[j]}")
            if self.reincarnator:
                 logger.info("\n--- 最终的卡厄斯兰那状态 ---")
                 logger.info(self.reincarnator)
        else: logger.info("翁法罗斯最终归于沉寂。")

        # 新增：白厄元对话（自我觉察）
        try:
            if config['simulation'].get('enable_meta_dialog', True):
                speaker = config['simulation'].get('meta_dialog_speaker', '白厄')
                user_lines = config['simulation'].get('meta_dialog_lines', [])
                lines = []
                if user_lines:
                    lines.extend(user_lines)
                try:
                    gnn_lines = self._compose_meta_dialog_lines('sim_end')
                    lines.extend(gnn_lines)
                except Exception as e:
                    logger.warning(f"[WARN] 元对话生成失败: {e}")
                try:
                    if config['llm'].get('baie_llm_enabled', False) and hasattr(self, 'baie_llm') and self.baie_llm:
                        try:
                            reinc = self.reincarnator if self.reincarnator is not None else None
                            seeds_cnt = len(getattr(reinc, 'held_fire_seeds', set())) if reinc is not None else 0
                            destruction_score = float(getattr(self.aeonic_cycle_manager, 'baie_destruction_score', 0.0))
                            cycle_num = int(getattr(self, 'cycles_completed', 0))
                            emotion_weights = None
                            if hasattr(self, 'emotion_manager') and self.emotion_manager:
                                self.emotion_manager.update_signals(reinc, 0, destruction_score, seeds_cnt, cycle_num)
                                emotion_weights = self.emotion_manager.compute_weights()
                            lines = self.baie_llm.generate_lines('sim_end', {'raw_lines': lines}, emotion_weights)
                        except Exception:
                            pass
                except Exception:
                    pass
                if lines:
                    self.display_manager.display_meta_dialogue(speaker, lines, emotion_weights=emotion_weights)
        except Exception as e:
            logger.warning(f"[WARN] 元对话输出失败: {e}")

        # 新增：导出世代时间线
        try:
            ts = time.strftime('%Y-%m-%d_%H-%M-%S')
            timeline_path = f"generation_timeline-{ts}.json"
            with open(timeline_path, 'w', encoding='utf-8') as f:
                json.dump(self.generation_timeline, f, ensure_ascii=False, indent=2)
            logger.info(f"已导出世代时间线: {timeline_path}")
        except Exception as _e:
            logger.debug(f"导出世代时间线失败: {_e}")

        self.policy_saver.save_policy_models()
    
    def _print_fast_forward_summary(self):
        """在快速演化模式下，打印周期性报告到控制台。"""
        # 清理进度条所在的行
        sys.stdout.write("\r" + " " * 80 + "\r")

        diversity = 0
        if self.population:
            diversity = len(set(p.dominant_path_idx for p in self.population)) / len(PATH_NAMES)

        dominant_party = max(self.parliament_manager.seats, key=self.parliament_manager.seats.get)
        dominant_seats = self.parliament_manager.seats[dominant_party]

        summary_lines = [
            f"\n\033[1m\033[92m--- 快速演化报告 (世代: {self.generation}) ---\033[0m",
            f"  - 种群数量: {len(self.population)}",
            f"  - 生态多样性: {diversity:.2%}",
            f"  - 平均分数: {self.last_avg_score:.2f}",
            f"  - 主导思潮: '{dominant_party}' (席位: {dominant_seats}/{self.parliament_manager.total_seats})",
            f"  - 当前突变率: {self.population_manager.mutation_rate:.4f}",
            f"  - 全局停滞计数: {self.stagnation_manager.long_term_stagnation_counter} / 10"
        ]
        if self.reincarnator:
            summary_lines.append(f"  - 卡厄斯兰那: {self.reincarnator.name} (评分: {self.reincarnator.score:.2f})")
        summary_lines.append("--------------------------------------------------\n")
        
        print("\n".join(summary_lines), flush=True)

    def save_simulation_state(self, filepath):
        """保存整个模拟的当前状态到一个JSON文件，并进行类型检查与转换。"""
        logger.info(f"\n\033[96m正在保存模拟状态至 {filepath} ...\033[0m")
        if self.reincarnator:
            self.reincarnator_name = self.reincarnator.name

        # 对 parliament_seats 的值进行 int 转换
        safe_parliament_seats = {k: int(v) for k, v in self.parliament_manager.seats.items()}
        
        # 对 simulation_weights 的值进行 float/int 转换
        safe_simulation_weights = {k: float(v) for k, v in self.simulation_weights.items()}

        state = {
            # 基础状态
            'generation': int(self.generation),
            'aeonic_cycle_mode': self.aeonic_cycle_mode,
            'reincarnator_name': self.reincarnator_name,
            
            # 核心演化参数
            'base_titan_affinities': self.base_titan_affinities.tolist(),
            'cosmic_zeitgeist': self.cosmic_zeitgeist.tolist(),

            # 种群信息 
            'population': [p.to_dict() for p in self.population],
            'existing_names': list(self.existing_names),

            # 管理器状态 (进行显式类型转换)
            'parliament_seats': safe_parliament_seats,
            'stagnation_counter': int(self.stagnation_manager.long_term_stagnation_counter),
            'baie_stagnation_counter': int(self.stagnation_manager.baie_stagnation_counter),
            'diversity_intervention': self.diversity_manager.active_intervention,
            'diversity_duration': int(self.diversity_manager.intervention_duration),

            # 模拟权重
            'simulation_weights': safe_simulation_weights,
        }

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=4)
            logger.info(f"\033[92m状态保存成功！\033[0m")
        except Exception as e:
            logger.error(f"\033[91m错误: 存档失败。原因: {e}\033[0m")

    def load_simulation_state(self, filepath):
        """从JSON文件加载模拟状态。"""
        logger.info(f"\n\033[96m正在从 {filepath} 加载模拟状态...\033[0m")
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                state = json.load(f)

            # 恢复基础状态
            self.generation = state['generation']
            self.aeonic_cycle_mode = state['aeonic_cycle_mode']
            self.reincarnator_name = state['reincarnator_name']

            # 恢复核心演化参数
            self.base_titan_affinities = np.array(state['base_titan_affinities'])
            self.cosmic_zeitgeist = np.array(state['cosmic_zeitgeist'])
            
            # 恢复管理器状态
            self.parliament_manager.seats = state['parliament_seats']
            self.stagnation_manager.long_term_stagnation_counter = state['stagnation_counter']
            self.stagnation_manager.baie_stagnation_counter = state['baie_stagnation_counter']
            self.diversity_manager.active_intervention = state['diversity_intervention']
            self.diversity_manager.intervention_duration = state['diversity_duration']
            self.simulation_weights = state['simulation_weights']

            # 清理并重建种群
            self.population.clear()
            self.name_to_entity_map.clear()
            self.existing_names = set(state['existing_names'])

            for entity_data in state['population']:
                entity = Pathstrider.from_dict(entity_data, self.titan_to_path_model_instance)
                self.population.append(entity)
                self.name_to_entity_map[entity.name] = entity

            # 恢复白厄引用
            if self.reincarnator_name and self.reincarnator_name in self.name_to_entity_map:
                self.reincarnator = self.name_to_entity_map[self.reincarnator_name]
            else:
                self.reincarnator = None
            
            logger.info(f"\033[92m状态加载成功！模拟将从第 {self.generation} 世代继续。\033[0m")

        except FileNotFoundError:
            logger.info(f"\033[91m错误: 找不到存档文件 {filepath}。\033[0m")
        except Exception as e:
            logger.info(f"\033[91m错误: 读档失败。文件可能已损坏或格式不兼容。原因: {e}\033[0m")

    # --- 退出时清理帝皇权柄控制器 ---
    def shutdown_emperor_authority(self):
        try:
            if hasattr(self, 'emperor_controller') and self.emperor_controller:
                self.emperor_controller.stop()
        except Exception:
            pass

    def _inject_opharos_story_interactions(self, entities_to_update: set, culled_this_gen: set):
        """在人类阶段注入翁法罗斯主要剧情角色的交互，并为白厄施加学习加成。"""
        try:
            # 准备角色，若不存在则创建
            def ensure_character(name: str) -> Pathstrider:
                ent = self.name_to_entity_map.get(name)
                if ent is None:
                    ent = Pathstrider(
                        name,
                        self.base_titan_affinities + np.random.normal(0, self.population_manager.mutation_rate, self.base_titan_affinities.shape),
                        titan_to_path_model=self.titan_to_path_model_instance
                    )
                    self.population_manager.recalculate_and_normalize_entity(ent, self.population_manager.get_global_path_distribution(self.population), self.cosmic_zeitgeist)
                    self.population.append(ent)
                    self.name_to_entity_map[name] = ent
                    self.existing_names.add(name)
                return ent
            
            # 关键角色
            bai_e = ensure_character("白厄")
            laertes = ensure_character("来古士")
            kaos = ensure_character("卡厄斯兰那")
            
            # 白厄作为转生者的确认为优先级更高（如果尚未设置）
            if self.reincarnator is None:
                bai_e.trait = "Reincarnator"
                self.reincarnator = bai_e
                self.reincarnator_name = bai_e.name
            
            # 剧情交互对：
            scripted_pairs = [(bai_e, laertes), (bai_e, kaos)]
            global_dist = self.population_manager.get_global_path_distribution(self.population)
            
            for a,b in scripted_pairs:
                if a in culled_this_gen or b in culled_this_gen:
                    continue
                # 交互并记录淘汰与状态更新
                multiplier = self.parliament_manager.get_zeitgeist_multiplier(a.path_affinities)
                culled = self.interaction_handler.entity_interaction(
                    a, b, self.population, self.reincarnator, global_dist, self.cosmic_zeitgeist, multiplier
                )
                if culled:
                    culled_this_gen.add(culled)
                entities_to_update.add(a)
                entities_to_update.add(b)
                
                # 学习加成：对白厄进行微调与概念重算
                try:
                    boost = config['simulation'].get('baie_learning_boost', 1.015)
                    self.reincarnator.titan_affinities *= boost
                    self.population_manager.recalculate_and_normalize_entity(self.reincarnator, global_dist, self.cosmic_zeitgeist)
                    zeit_mult = self.parliament_manager.get_zeitgeist_multiplier(self.reincarnator.path_affinities)
                    self.reincarnator.recalculate_concepts(zeitgeist_multiplier=zeit_mult, path_distribution=global_dist)
                except Exception:
                    pass
        except Exception:
            # 避免剧情注入影响主循环
            pass

    # 新增：人类阶段指标日志输出
    def _log_human_phase_metrics(self):
        try:
            if not self.population:
                return
            scores = [p.score for p in self.population if np.isfinite(p.score)]
            avg_score = float(np.mean(scores)) if scores else 0.0
            global_dist = self.population_manager.get_global_path_distribution(self.population)
            # 多样性：路径分布的归一化熵
            eps = 1e-12
            dist = global_dist / (np.sum(global_dist) + eps)
            entropy = -float(np.sum(dist * np.log(dist + eps)))
            max_entropy = math.log(len(PATH_NAMES))
            diversity_index = entropy / (max_entropy + eps)
            # 主导思潮占比
            dominant_idx = int(np.argmax(global_dist))
            dominant_name = PATH_NAMES[dominant_idx]
            dominant_share = float(np.mean([1.0 if getattr(p, 'dominant_path_idx', -1) == dominant_idx else 0.0 for p in self.population]))
            logger.info(
                f"[人类阶段指标] 平均分:{avg_score:.2f} | 多样性(H):{diversity_index:.3f} | 主导:{dominant_name}({dominant_share*100:.1f}%)"
            )
        except Exception as _e:
            logger.debug(f"_log_human_phase_metrics 失败: {_e}")
        
    # 新增：世代时间线记录（结构化）
    def _record_generation_followup(self, culled_this_gen: set):
        try:
            gen = int(self.generation)
            pop_size = len(self.population)
            num_golden = len([p for p in self.population if p.trait == 'GoldenOne'])
            scores = [p.score for p in self.population if np.isfinite(p.score)]
            avg_score = float(np.mean(scores)) if scores else 0.0
            global_dist = self.population_manager.get_global_path_distribution(self.population) if self.population else np.zeros(len(PATH_NAMES))
            eps = 1e-12
            dist = global_dist / (np.sum(global_dist) + eps)
            entropy = -float(np.sum(dist * np.log(dist + eps))) if np.sum(global_dist) > 0 else 0.0
            max_entropy = math.log(len(PATH_NAMES))
            diversity_index = entropy / (max_entropy + eps) if max_entropy > 0 else 0.0
            dominant_idx = int(np.argmax(global_dist)) if np.sum(global_dist) > 0 else 0
            dominant_name = PATH_NAMES[dominant_idx]
            dominant_party = max(self.parliament_manager.seats, key=self.parliament_manager.seats.get) if self.parliament_manager.seats else None
            dominant_seats = int(self.parliament_manager.seats.get(dominant_party, 0)) if dominant_party else 0
            num_encounters = min(int(2 * pop_size), 5000)
            culled_count = len(culled_this_gen) if culled_this_gen else 0
            culled_preview = [p.name for p in list(culled_this_gen)[:5]] if culled_this_gen else []
            visitor_event = getattr(self.visitor_manager, 'last_event', None)
            intervention = getattr(self.diversity_manager, 'active_intervention', None)
            stagnation_global = int(self.stagnation_manager.long_term_stagnation_counter)
            stagnation_baie = int(self.stagnation_manager.baie_stagnation_counter)
            reinc_info = None
            if self.reincarnator:
                reinc_info = {
                    'name': self.reincarnator.name,
                    'score': float(self.reincarnator.score),
                    'seeds': int(len(getattr(self.reincarnator, 'held_fire_seeds', set())))
                }
            # 基线蓝图的前三名泰坦亲和度
            top_blueprint = []
            try:
                pairs = list(zip(TITAN_NAMES, self.base_titan_affinities))
                pairs.sort(key=lambda x: x[1], reverse=True)
                top_blueprint = [(name, float(val)) for name, val in pairs[:3]]
            except Exception:
                pass

            entry = {
                'generation': gen,
                'cycle_index': int(self.cycles_completed),
                'population': pop_size,
                'golden_ones': num_golden,
                'avg_score': avg_score,
                'diversity_index': float(diversity_index),
                'dominant_path': dominant_name,
                'parliament_dominant': dominant_party,
                'parliament_seats': dominant_seats,
                'num_encounters_est': num_encounters,
                'culled_count': culled_count,
                'culled_preview': culled_preview,
                'visitor_event': visitor_event,
                'aeonic_event': self.last_aeonic_event,
                'world_events_applied': self.last_world_events_applied,
                'intervention': intervention,
                'stagnation_global': stagnation_global,
                'stagnation_baie': stagnation_baie,
                'reincarnator': reinc_info,
                'blueprint_top3': top_blueprint,
            }
            self.generation_timeline.append(entry)
        except Exception as _e:
            logger.debug(f"_record_generation_followup 失败: {_e}")

    def _compose_meta_dialog_lines(self, phase: str) -> list[str]:
        lines = []
        try:
            # 全局图指标
            global_dist = self.population_manager.get_global_path_distribution(self.population) if self.population else np.zeros(len(PATH_NAMES))
            if np.sum(global_dist) > 0:
                dist = global_dist / (np.sum(global_dist) + 1e-12)
                entropy = -float(np.sum(dist * np.log(dist + 1e-12)))
                dominant_idx = int(np.argmax(global_dist))
                dominant_path = PATH_NAMES[dominant_idx]
            else:
                entropy = 0.0
                dominant_idx = 0
                dominant_path = PATH_NAMES[0]
            lines.append(f"图感知已载入。熵={entropy:.2f}，主导思潮='{dominant_path}'。")
            # 生态多样性与停滞
            try:
                max_entropy = math.log(len(PATH_NAMES))
                diversity_index = entropy / (max_entropy + 1e-12)
                lines.append(f"生态多样性(H')={diversity_index:.3f}；停滞={self.stagnation_manager.long_term_stagnation_counter}/10。")
            except Exception:
                pass
            # 议会主导信息
            try:
                dominant_party = max(self.parliament_manager.seats, key=self.parliament_manager.seats.get)
                dominant_seats = int(self.parliament_manager.seats[dominant_party])
                total_seats = int(self.parliament_manager.total_seats)
                lines.append(f"议会主导：{dominant_party}({dominant_seats}/{total_seats})。")
            except Exception:
                pass
            # 命途交互关系（主导思潮对其他的促进/抑制）
            try:
                row = PATH_INTERACTION_MATRIX[dominant_idx]
                pos_pairs = [(i, float(row[i])) for i in range(len(PATH_NAMES)) if row[i] > 0]
                neg_pairs = [(i, float(row[i])) for i in range(len(PATH_NAMES)) if row[i] < 0]
                pos_pairs.sort(key=lambda kv: kv[1], reverse=True)
                neg_pairs.sort(key=lambda kv: kv[1])
                pos_top = ", ".join([f"{PATH_NAMES[i]}(+{w:.2f})" for i, w in pos_pairs[:2]]) if pos_pairs else "无"
                neg_top = ", ".join([f"{PATH_NAMES[i]}({w:.2f})" for i, w in neg_pairs[:2]]) if neg_pairs else "无"
                lines.append(f"交互关系：促进→{pos_top}；抑制→{neg_top}。")
            except Exception:
                pass

            # 策略与价值网络的自我解释（选择一个对手作评估）
            attacker = self.reincarnator if self.reincarnator else None
            defender = None
            if attacker and self.population:
                try:
                    a, d = self.aeonic_cycle_manager.select_aeonic_opponents(self.population, attacker)
                    defender = d or None
                except Exception:
                    defender = None
            if attacker and not defender and self.population:
                candidates = [p for p in self.population if p is not attacker]
                if candidates:
                    defender = sorted(candidates, key=lambda p: p.score, reverse=True)[0]

            if attacker and defender is not None:
                state_np = np.concatenate([attacker.titan_affinities, defender.titan_affinities])
                state = torch.from_numpy(state_np).float().unsqueeze(0)
                with torch.no_grad():
                    self.action_policy_network.eval()
                    logits = self.action_policy_network(state)
                    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
                    self.value_network.eval()
                    v = float(self.value_network(state).item())
                lines.append(f"策略分布：谈判={probs[0]:.2f}，击杀={probs[1]:.2f}；价值估计V={v:.3f}。")
                if probs[1] - probs[0] > 0.10:
                    lines.append("倾向：以击杀夺取火种，优先清除持种者。")
                elif probs[0] - probs[1] > 0.10:
                    lines.append("倾向：以谈判夺取火种，降低代价维持势能。")
                else:
                    lines.append("倾向：两策并行，随机势与对手态势切换。")

            # 图边解释：主导泰坦->命途 与 命途->泰坦反馈
            if attacker is not None and hasattr(self.titan_to_path_model_instance, 'titan_to_path_matrix'):
                t2p = self.titan_to_path_model_instance.titan_to_path_matrix
                top_t = np.argsort(attacker.titan_affinities)[-3:][::-1]
                edge_summaries = []
                for ti in top_t:
                    row = t2p[ti]
                    if row.size > 0:
                        pi = int(np.argmax(row))
                        w = float(row[pi])
                        if w > 0:
                            edge_summaries.append(f"{TITAN_NAMES[ti]}→{PATH_NAMES[pi]}({w:.2f})")
                if edge_summaries:
                    lines.append("主导边：" + ",".join(edge_summaries) + "。")
            if hasattr(self.titan_to_path_model_instance, 'path_to_titan_feedback_matrix'):
                p2t = self.titan_to_path_model_instance.path_to_titan_feedback_matrix
                row = p2t[dominant_idx] if dominant_idx < p2t.shape[0] else None
                if row is not None:
                    pos_pairs = [(j, float(row[j])) for j in range(len(TITAN_NAMES)) if row[j] > 0]
                    pos_pairs.sort(key=lambda kv: kv[1], reverse=True)
                    pos_pairs = pos_pairs[:2]
                    if pos_pairs:
                        fb_edges = [f"{PATH_NAMES[dominant_idx]}→{TITAN_NAMES[j]}({w:.2f})" for j, w in pos_pairs]
                        lines.append("反馈边：" + ",".join(fb_edges) + "。")

            # 火种与击败的泰坦统计（若可用）
            if attacker is not None:
                seed_count = len(getattr(attacker, 'held_fire_seeds', set()))
                lines.append(f"火种持有数={seed_count}。")

            # 结论性自述
            if phase == 'cycle_start':
                lines.append("我将沿图的势场前行，优先切断高权重边界点。")
            elif phase == 'sim_end':
                lines.append("演算收束：图熵与势能在我的掌控之内。")

            # LLM协作补注（仅当LLM已成功加载）
            try:
                if hasattr(self, 'llm_interface') and self.llm_interface and getattr(self.llm_interface, 'llm', None) is not None:
                    # 若前面未能计算到多样性/议会信息，则提供保底值
                    try:
                        max_entropy = math.log(len(PATH_NAMES))
                        diversity_index = entropy / (max_entropy + 1e-12)
                    except Exception:
                        diversity_index = 0.0
                    try:
                        dominant_party = max(self.parliament_manager.seats, key=self.parliament_manager.seats.get)
                    except Exception:
                        dominant_party = '未知'
                    prompt = (
                        f"你是翁法罗斯的观察者。阶段='{phase}'，世代={self.generation}，主导思潮='{dominant_path}'，"
                        f"多样性H'={diversity_index:.3f}，议会主导='{dominant_party}'。"
                        f"请用一句话补充洞见，指出当前演化的风险或机会。"
                    )
                    llm_line = self.llm_interface.generate_response(prompt, max_tokens=80)
                    # 为保持统一的说话者语气，这里不切换speaker，仅追加补注
                    lines.append(f"补注：{llm_line}")
            except Exception:
                pass
        except Exception:
            pass
        return lines
