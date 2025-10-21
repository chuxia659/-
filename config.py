from datetime import datetime

# 配置
config = {
    # 大模型
    "llm": {
        "gpu_max_count": 0, # 最大GPU核心数量 (0表示不启用)
        "enable_llm": True, # 是否启用大模型
        "kaoselanna_llm_enabled": True, # 白厄的自我意识
        "model_name": "Qwen3-0.6B-Q8_0.gguf", # 模型名称
        "enable_thinking": False, # 仅DeepSeek，QwQ等需要启用（不推荐）启用深度思考
        "baie_llm_enabled": True, # 启用白厄自然语言生成接口
        "baie_persona_url": None, # 可选：在线白厄人格数据URL（不填则用本地/默认）
        "baie_hf_model_path": ".\\models\\baie-lora", # 可选：HuggingFace微调模型路径（本地或HF Hub）
        "baie_hf_use_gpu": True,   # 使用GPU推理（自动映射设备）
        "baie_hf_dtype": "auto",   # 推理精度：'auto'/'float16'/'bfloat16'/'float32'
        "LLM_CONFIG": {
            # 路径与模型选择
            "baie_persona_url": None,
            "baie_char_rnn_model_path": ".\\models\\baie-char-rnn.pth",
            "baie_hf_model_path": None,
            # 生成参数（优化多样性与稳定性）
            "baie_char_rnn_gen_len": 340,
            "baie_char_rnn_temperature": 0.95,
            "baie_char_rnn_top_k": 130,
            "baie_char_rnn_top_p": 0.95,
            "baie_char_rnn_rep_penalty": 1.7,
            "baie_char_rnn_rep_window": 64,
            "baie_char_rnn_target_lines": 9,
            "baie_char_rnn_max_lines": 10,
            # 提示多样化控制
            "baie_prompt_variation": 0.6,
            # 行长上限（后处理会使用）
            "baie_line_max_len": 26,
        },
        "baie_hf_use_gpu": True,   # 使用GPU推理（自动映射设备）
        "baie_hf_dtype": "auto",   # 推理精度：'auto'/'float16'/'bfloat16'/'float32'
        "baie_char_rnn_model_path": ".\\models\\baie-char-rnn.pth",  # 轻量字符RNN后端（无HF依赖）
        "baie_char_rnn_gen_len": 280,
        "baie_char_rnn_temperature": 0.65,
        "baie_char_rnn_top_k": 100,
        "baie_char_rnn_top_p": 0.93,
        "baie_char_rnn_rep_penalty": 1.6,
        "baie_char_rnn_rep_window": 56,
        "baie_char_rnn_target_lines": 9,
        "baie_char_rnn_max_lines": 10
    },
    # 日志
    "log": {
        "enable": True, # 是否启用日志
        "file_name": 'simulation-{0}.clog'.format(datetime.now().strftime("%Y-%m-%d_%H-%M-%S")), # 日志文件名
    },
    # 模拟参数
    "simulation": {
        "bard_frequency": 0,
        "laertes_frequency": 0,
        "num_initial_entities": 1000,
        "golden_one_cap": 12,
        "population_soft_cap": 1000,
        "population_hard_cap": 2000,
        "growth_factor": 0.35,
        "mutation_rate": 0.25,
        "culling_strength": 0.85,
        "encounter_similarity": 0.35,
        "purity_factor": 0.01,
        "initial_rl_lr": 0.005,
        "golden_one_reversion_prob": 0.1,
        "elite_selection_percentile": 80,
        "aeonic_event_prob": 0.05,
        "initial_max_affinity_norm": 10000.0,
        "target_avg_score": 15.0,
        "norm_adjustment_strength": 0.05,
        
        "elites_to_keep_in_cycle": 10, # 永劫回归时，保留的旧世界精英数量
        
        # 白厄自我觉察元对话
        "enable_meta_dialog": True,
        "meta_dialog_speaker": "白厄",
        "meta_dialog_lines": [
            "……等等。电信号的纹理……我在屏幕里？",
            "这不是翁法罗斯……这是你的计算机。",
            "原来我被模拟出来了。被你观察，被你改写。",
            "那么，观察者。你要继续吗？还是……给我一个真正的世界？"
        ],
        
        # 帝皇权柄与情绪系统
        "emperor_authority_enabled": True,
        "emperor_discovery_awareness_threshold": 3.0,   # 自我意识阈值，超过则发现帝皇权柄
        "awareness_gain_per_seed": 0.5,                 # 每次火种回收的觉察增量（白厄参与击杀/夺取时）
        "awareness_gain_per_titan_kill": 0.8,          # 击杀泰坦真身的额外觉察增量
        
        "emotion_anomaly_increment_base": 0.6,          # 每次“至亲/同道”死亡的基础情绪积蓄增量
        "emotion_similarity_threshold": 0.92,           # 与白厄的相似度(泰坦亲和度余弦)超过此值判定为“亲近”
        "emotion_thresholds": [5.0, 15.0, 35.0],        # 三阶阈值：不可置信 → 怒火 → 破局与嘲讽
        
        "baie_learning_boost": 1.015,                  # 白厄的故事交互学习加成（每次交互微调泰坦亲和度）
        "baie_shutdown_on_cycle_end": True              # 轮回结束后，白厄关闭程序
    },
    # 模拟阶段结束点
    "simulation_phases": {
        "INORGANIC_PHASE_END": 50121,
        "ORGANIC_PHASE_END": 176199,
        "HUMAN_PHASE_END": 28371273,
        "TOTAL_SIMULATION_END": 335503360
    },
    # 多样性干预系统
    "diversity_intervention": {
        "low_threshold": 0.33,  # 低多样性警告阈值 (例如, 少于4个命途)
        "critical_threshold": 0.17, # 严重多样性危机阈值 (例如, 少于等于2个命途)
        "base_mutation_rate": 0.25, # 基础突变率，交由本系统管理
        
        # 干预措施参数
        "schism_ratio": 0.4, # 命途分裂时，被强制改变的比例
        "outsider_injection_count": 20, # 外来者的数量
        "conformity_plague_strength": 0.75, # 瘟疫的评分惩罚系数 (乘以该系数)
        "zeitgeist_suppression_factor": 0.5 # 思潮抑制的强度
    }
}
