import os
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("OmphalosLogger")

# 尝试导入requests用于在线人格数据拉取（可选）
try:
    import requests  # type: ignore
    REQUESTS_AVAILABLE = True
except Exception:
    REQUESTS_AVAILABLE = False

# 可选：HuggingFace推理后端
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False

class BaieLlmInterface:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.persona_url = (
            self.config.get('llm', {}).get('baie_persona_url')
        )
        self.persona_cache_path = os.path.join('data', 'baie_persona.json')
        # 后端：1) HuggingFace微调模型（可选） 2) 本地CPU LLM接口 3) 模板生成
        self.hf_model = None
        self.hf_tokenizer = None
        self._try_init_hf_backend()
        # 新增：字符RNN后端
        self.char_rnn = None
        self.char_stoi = None
        self.char_itos = None
        self._try_init_char_rnn_backend()
        try:
            from cpu_llm_interface import CpuLlmInterface  # lazy import
            self.cpu_llm = CpuLlmInterface()
        except Exception:
            self.cpu_llm = None
        # 预加载人格
        self.persona = self._load_persona()
        # 合并额外禁用词，确保本地persona覆盖时仍生效
        extra_banned = [
            "你是“白Err'", "你是'白Err'", "你是白Err", "你是",
            "以中文短句输出", "中文短句输出",
            "以中文短句", "中文短句", "以中文短句出"
        ]
        try:
            bw = set(self.persona.get('banned_words', []))
            for tok in extra_banned:
                bw.add(tok)
            # 保留已存在条目，写回合并后的列表
            self.persona['banned_words'] = list(bw)
        except Exception:
            pass
        # 初始化跨轮次去重记忆
        self.recent_lines_set = set()

    def _try_init_hf_backend(self):
        try:
            hf_conf = self.config.get('llm', {})
            model_path = hf_conf.get('baie_hf_model_path')
            dtype = hf_conf.get('baie_hf_dtype', 'auto')
            use_gpu = bool(hf_conf.get('baie_hf_use_gpu', True))
            if HF_AVAILABLE and model_path:
                kwargs = {}
                if dtype != 'auto':
                    # 典型值：'float16'/'bfloat16'/'float32'
                    kwargs['torch_dtype'] = dtype  # 让transformers自行处理
                device_map = 'auto' if use_gpu else 'cpu'
                self.hf_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                self.hf_model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, device_map=device_map, **kwargs)
                logger.info(f"[Baie] 已加载HF推理后端: {model_path} (device_map={device_map})")
        except Exception as e:
            logger.warning(f"HF后端初始化失败，回退本地CPU接口: {e}")
            self.hf_model = None
            self.hf_tokenizer = None

    def _try_init_char_rnn_backend(self):
        try:
            import torch
            path = self.config.get('llm', {}).get('baie_char_rnn_model_path')
            if path and os.path.exists(path):
                state = torch.load(path, map_location='cpu')
                # 轻量模型结构与训练脚本一致（推理端根据权重自动推断维度/层数）
                class CharRNN(torch.nn.Module):
                    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, gru_dropout: float = 0.0):
                        super().__init__()
                        self.embed = torch.nn.Embedding(vocab_size, embed_dim)
                        self.gru = torch.nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=gru_dropout)
                        self.fc = torch.nn.Linear(hidden_dim, vocab_size)
                    def forward(self, x, h=None):
                        x = self.embed(x)
                        out, h = self.gru(x, h)
                        logits = self.fc(out)
                        return logits, h
                self.char_stoi = state.get('stoi')
                self.char_itos = state.get('itos')
                # 从权重中推断超参数
                m = state['model']
                try:
                    embed_dim = int(m['embed.weight'].shape[1])
                except Exception:
                    embed_dim = 128
                try:
                    # GRU weight_ih_l0: (3*hidden_dim, embed_dim)
                    hidden_dim = int(m['gru.weight_ih_l0'].shape[0] // 3)
                except Exception:
                    hidden_dim = 256
                # 统计层数（存在gru.weight_ih_l{k}）
                num_layers = 1
                try:
                    num_layers = max([int(k.split('l')[-1]) for k in m.keys() if k.startswith('gru.weight_ih_l')]) + 1
                except Exception:
                    num_layers = 2
                # 推理默认不使用dropout
                self.char_rnn = CharRNN(vocab_size=len(self.char_stoi), embed_dim=embed_dim, hidden_dim=hidden_dim, num_layers=num_layers, gru_dropout=0.0)
                self.char_rnn.load_state_dict(state['model'])
                self.char_rnn.eval()
                logger.info(f"[Baie] 已加载CharRNN后端: {path} (embed={embed_dim}, hidden={hidden_dim}, layers={num_layers})")
        except Exception as e:
            logger.warning(f"CharRNN后端初始化失败: {e}")
            self.char_rnn = None

    def _load_persona(self) -> Dict[str, Any]:
        persona: Dict[str, Any] = {}
        # 优先使用本地缓存
        if os.path.exists(self.persona_cache_path):
            try:
                with open(self.persona_cache_path, 'r', encoding='utf-8') as f:
                    persona = json.load(f)
                    return persona
            except Exception as e:
                logger.warning(f"读取本地白厄人格失败: {e}")
        # 尝试在线拉取
        if self.persona_url and REQUESTS_AVAILABLE:
            try:
                resp = requests.get(self.persona_url, timeout=6)
                if resp.status_code == 200:
                    persona = resp.json()
                    try:
                        os.makedirs(os.path.dirname(self.persona_cache_path), exist_ok=True)
                        with open(self.persona_cache_path, 'w', encoding='utf-8') as f:
                            json.dump(persona, f, ensure_ascii=False, indent=2)
                    except Exception:
                        pass
                    return persona
                else:
                    logger.warning(f"在线人格拉取失败，HTTP {resp.status_code}")
            except Exception as e:
                logger.warning(f"在线人格拉取异常: {e}")
        # 回退到默认人格
        return {
            "name": "白厄",
            "traits": ["冷峻", "克制", "审视", "宿命感", "理性至上"],
            "style_keywords": ["短句", "留白", "反问", "隐喻", "图论意象"],
            "values": ["削减熵", "秩序优先", "审判式同情"],
            "banned_words": [
                "低俗", "口语化",
                "中文句输出", "中文输出",
                "中文短句输出", "以中文短句输出",
                "以中文输出", "以中文",
                "短句输出",
                "你是“白Err”"
            ],
            "dialogue_examples": [],
            "tone_map": {
                "愤怒": {"lexicon": ["锋利", "决绝"], "punct": ["—"]},
                "希望": {"lexicon": ["留光"], "punct": [""]},
                "悲伤": {"lexicon": ["低落", "节制"], "punct": ["…"]},
                "决意": {"lexicon": ["无畏", "定向"], "punct": ["。"]}
            }
        }

    def _build_prompt(self, phase: str, context: Dict[str, Any], persona: Dict[str, Any], emotion_weights: Optional[Dict[str, float]]) -> str:
        # 将情绪权重转为语气提示
        top_emotions = []
        if emotion_weights:
            top_emotions = sorted(emotion_weights.items(), key=lambda kv: kv[1], reverse=True)[:3]
        emo_desc = ", ".join([f"{n}:{w:.2f}" for n,w in top_emotions]) if top_emotions else "无"
        traits = ",".join(persona.get('traits', []))
        # 子集采样以降低提示固定性
        import random
        style_list = list(persona.get('style_keywords', []))
        variation = float(self.config.get('llm', {}).get('baie_prompt_variation', 0.6))
        k = max(1, int(len(style_list) * variation)) if style_list else 0
        style_sample = style_list if (not style_list or k >= len(style_list)) else random.sample(style_list, k)
        style = ",".join(style_sample)
        values_list = list(persona.get('values', []))
        v_k = min(len(values_list), max(1, int(len(values_list) * 0.67)))
        values_sample = values_list if (not values_list or v_k >= len(values_list)) else random.sample(values_list, v_k)
        values = ",".join(values_sample)
        raw_lines = context.get('raw_lines', [])
        raw_text = "\n".join([str(x) for x in raw_lines])
        # 紧凑系统提示：避免直接出现“你是/以中文输出”等易泄漏词
        sys_prompt = (
            "风格:" + style + "；价值观:" + values + "。"
            "情绪权重(Top):" + emo_desc + "。"
            "请将给定的机械化摘要重写为6-10行对白，每行<=30字。"
        )
        user_prompt = (
            f"阶段={phase}\n"
            f"重写以下摘要为自然对白：\n{raw_text}\n"
            "输出格式：每行一条对白，不加多余解释。"
        )
        return sys_prompt + "\n\n" + user_prompt

    def _llm_generate_hf(self, prompt: str) -> str:
        if self.hf_model is None or self.hf_tokenizer is None:
            return ""
        try:
            inputs = self.hf_tokenizer(prompt, return_tensors='pt')
            # 将输入移动到模型设备
            device = next(self.hf_model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = self.hf_model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=self.hf_tokenizer.eos_token_id
            )
            return self.hf_tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            logger.warning(f"HF生成失败: {e}")
            return ""

    def _llm_generate_cpu(self, prompt: str) -> str:
        if self.cpu_llm and getattr(self.cpu_llm, 'llm', None) is not None:
            try:
                return self.cpu_llm.generate_response(prompt, max_tokens=300)
            except Exception as e:
                logger.warning(f"CPU LLM生成失败，回退模板: {e}")
        return ""

    def _template_generate(self, phase: str, context: Dict[str, Any], emotion_weights: Optional[Dict[str, float]]) -> List[str]:
        # 简单模板：在没有LLM时，基于已有摘要做风格化重写
        src = context.get('raw_lines', [])
        lines: List[str] = []
        for s in src[:8]:
            s = str(s)
            # 规则：去掉括号标注、改为短句、用省略与破折号节奏
            s2 = s.replace("（", "(").replace("）", ")")
            s2 = s2.replace("：", ": ")
            # 缩短到30字左右
            if len(s2) > 28:
                s2 = s2[:26] + "…"
            # 情绪标记（弱）
            if emotion_weights:
                # 选择最高权重情绪之一的标点
                emo = sorted(emotion_weights.items(), key=lambda kv: kv[1], reverse=True)[0][0]
                punct = self.persona.get('tone_map', {}).get(emo, {}).get('punct', ["."])
                s2 = s2 + (punct[0] if punct else "")
            lines.append(s2)
        if not lines:
            lines = ["……观测与收束。", "我将继续。"]
        return lines

    def _post_process_lines(self, lines: List[str], emotion_weights: Optional[Dict[str, float]]) -> List[str]:
        banned = set(self.persona.get('banned_words', []))
        punct = ""
        if emotion_weights:
            try:
                top_emo = sorted(emotion_weights.items(), key=lambda kv: kv[1], reverse=True)[0][0]
                punct_list = self.persona.get('tone_map', {}).get(top_emo, {}).get('punct', [])
                punct = punct_list[0] if punct_list else ""
            except Exception:
                punct = ""
        # 常见错误映射
        replacements = {
            "具典仪": "具仪式感",
            "具典感": "具仪式感",
            "具典仪感": "具仪式感",
            "文机": "文本",
            "牢被": "被",
            "将路": "路径",
            "铁秩": "秩序",
            "典具仪": "具仪式感",
            "克、冷峻": "克制、冷峻",
            "克、冷峻具典感": "克制、冷峻，具仪式感",
            "白“厄”": "白厄",
            "你被察观，": "你被察观。",
            "克，制": "克制",
            # 元提示碎裂清理为无
            "你是“白Err”，以中文短句输出，": "",
            "以中文短句输出，": "",
            "你是“白Err”": "",
            "你是'白Err'": "",
            "你是白Err": "",
            "以中文短句": "",
            "中文短句输出": "",
            "中文短句": "",
            "以中文短出": "",
            "以中文短句输": "",
            "以文中短句输出": "",
            "以文中短句出": "",
            "中文短句输": "",
            "中短句输": "",
            "短句输": "",
            "短出": "",
            "短句出": "",
            "中以文出": "",
            "中以文": "",
            "典具感仪": "具仪式感",
            "的白厄，": "白厄，",
          }
        # 统计指标
        prompt_removals = 0
        banned_hits = 0
        dup_trimmed_total = 0
        repl_hits = 0
        processed: List[str] = []
        total_len = 0
        # 同义词簇（随机替换以增加词面多样性）
        import random
        import re
        synonym_bins = {
            "克制": ["克制", "收敛", "约束"],
            "冷峻": ["冷峻", "冷冽", "峻冷"],
            "留白": ["留白", "空隙", "空白"],
            "隐喻": ["隐喻", "暗喻"],
            "审视": ["审视", "凝视", "冷视"],
            "秩序": ["秩序", "序"],
            "熵": ["熵", "熵值", "混乱度"],
        }
        # 正则清理模式（去掉易泄漏的“以…输出”和“你是”片段）
        regex_cleaners = [
            re.compile(r"以中文[^，。；…—\n]*输出"),
            re.compile(r"以文短句[^，。；…—\n]*输出"),
            re.compile(r'你[“\'\"]?是[\"\'”]?'),
            re.compile(r"你[^，。！？…—\n]{0,10}是"),
        ]
        def rand_syn_replace(s: str) -> str:
            for base, opts in synonym_bins.items():
                if base in s and random.random() < 0.35:
                    choice = random.choice(opts)
                    s = s.replace(base, choice)
            return s
        # 归一化用于去重
        def norm_for_dedup(s: str) -> str:
            return "".join(ch for ch in s if ch not in set("，、。！？…—\"'“”[] "))
        # 字符白名单过滤：保留中文与常用标点，剔除异常字符
        allowed_punct = set("，、。！？…—：；（）()—-『』“”‘’··")
        def filter_chars(s: str) -> str:
            out = []
            open_quotes = 0
            for ch in s:
                if '\u4e00' <= ch <= '\u9fff' or ch in allowed_punct or ch == "\n":
                    # 处理不配对引号：尽量避免悬挂
                    if ch in ("“","”","'","\"","‘","’"):
                        # 简化处理：去掉引号以减少碎裂
                        continue
                    out.append(ch)
            return "".join(out)
        # 行级质量过滤：中文字符过少或标点比过高的行剔除
        def line_quality_ok(s: str) -> bool:
            cn = 0
            punct = 0
            for ch in s:
                if '\u4e00' <= ch <= '\u9fff':
                    cn += 1
                elif ch in allowed_punct:
                    punct += 1
            if cn < 4:
                return False
            if punct / max(1, len(s)) > 0.55:
                return False
            return True
        seen = set()
        def compress_dups(s: str) -> str:
            if not s:
                return s
            out = []
            last = None
            for ch in s:
                if ch == last:
                    continue
                out.append(ch)
                last = ch
            return "".join(out)
        for s in lines:
            s2 = s
            # 清理特殊标记
            for tok in ("<BOS>", "<EOS>", "<PAD>"):
                s2 = s2.replace(tok, "")
            # 统一中文标点与节奏
            s2 = s2.replace("...", "…").replace("..", "…")
            s2 = s2.replace(":", "：").replace(";", "；")
            s2 = s2.replace(" ,", "，").replace(",", "，")
            # 替换常见错误词组（记录命中次数）
            for k, v in replacements.items():
                if k in s2:
                    repl_hits += 1
                    if v == "":
                        prompt_removals += 1
                    s2 = s2.replace(k, v)
            # 正则清理“以…输出/你是”碎片
            for rg in regex_cleaners:
                match = rg.search(s2)
                if match:
                    prompt_removals += 1
                    s2 = rg.sub("", s2)
            # 统一字符白名单过滤，避免英文/随机符号污染
            s2 = filter_chars(s2)
            # 行级质量判定，不合格行剔除
            if not line_quality_ok(s2):
                continue
            # 禁用词过滤（记录命中次数）
            for bw in banned:
                if bw and bw in s2:
                    banned_hits += 1
                    s2 = s2.replace(bw, "")
            # 重复字符压缩（记录压缩量）
            before_len = len(s2.strip())
            s2 = compress_dups(s2.strip())
            dup_trimmed_total += max(0, before_len - len(s2))
            # 随机同义词替换以增强词面差异
            s2 = rand_syn_replace(s2)
            # 长度控制（可通过配置覆盖）
            line_max_len = int(self.config.get('llm', {}).get('baie_line_max_len', 24))
            if len(s2) > line_max_len:
                s2 = s2[:max(1, line_max_len-2)] + "…"
            # 情绪标点（若结尾无终止符）
            if punct and (not s2.endswith(("。","！","？","…","—"))):
                # 以60%概率使用情绪标点，40%随机选一个终止符
                if random.random() < 0.6:
                    s2 += punct
                else:
                    s2 += random.choice(["。","…","—","？"]) 
            # 去重：当前轮 + 跨轮次
            key = norm_for_dedup(s2)
            if key in seen or key in self.recent_lines_set:
                continue
            seen.add(key)
            total_len += len(s2)
            processed.append(s2)
        # 保证行数在6-10之间（不足则轻量补齐）
        if len(processed) < 6:
            processed += ["……观测与收束。", "我将继续。"][:max(0, 6 - len(processed))]
        # 更新跨轮次记忆，限制容量
        for ln in processed:
            self.recent_lines_set.add(norm_for_dedup(ln))
        if len(self.recent_lines_set) > 400:
            self.recent_lines_set = set(list(self.recent_lines_set)[-200:])
        try:
            avg_len = (total_len / max(1, len(processed)))
            logger.info(
                f"[BaieMetrics] lines={len(processed)}, avg_len={avg_len:.1f}, "
                f"banned_hits={banned_hits}, prompt_removals={prompt_removals}, "
                f"repl_hits={repl_hits}, dup_trimmed={dup_trimmed_total}"
            )
        except Exception:
            pass
        return processed[:10]

    def _llm_generate_char_rnn(self, prompt: str) -> str:
        if self.char_rnn is None or self.char_stoi is None or self.char_itos is None:
            return ""
        try:
            import torch
            import random
            # 特殊符号ID
            pad_id = self.char_stoi.get('<PAD>')
            bos_id = self.char_stoi.get('<BOS>')
            eos_id = self.char_stoi.get('<EOS>')
            # 用prompt预热隐藏态，减少前缀噪声
            enc = [self.char_stoi.get(ch, pad_id) for ch in prompt]
            h = None
            for idx in enc[:256]:  # 限制预热长度，避免过长
                x = torch.tensor([[idx]], dtype=torch.long)
                with torch.no_grad():
                    _, h = self.char_rnn(x, h)
            # 采样参数（默认值可在config覆盖）并加入轻微随机抖动以提升多样性
            length = int(self.config.get('llm', {}).get('baie_char_rnn_gen_len', 320))
            base_temperature = float(self.config.get('llm', {}).get('baie_char_rnn_temperature', 0.65))
            temperature = max(0.5, min(1.3, base_temperature + random.uniform(-0.15, 0.15)))
            base_top_k = int(self.config.get('llm', {}).get('baie_char_rnn_top_k', 120))
            top_k = max(50, base_top_k + random.randint(-10, 10))
            base_top_p = float(self.config.get('llm', {}).get('baie_char_rnn_top_p', 0.93))
            top_p = max(0.85, min(0.98, base_top_p + random.uniform(-0.02, 0.02)))
            base_rep_penalty = float(self.config.get('llm', {}).get('baie_char_rnn_rep_penalty', 1.5))
            rep_penalty = max(1.0, base_rep_penalty + random.uniform(-0.2, 0.2))
            base_rep_window = int(self.config.get('llm', {}).get('baie_char_rnn_rep_window', 56))
            rep_window = max(32, base_rep_window + random.randint(-8, 8))
            base_target_lines = int(self.config.get('llm', {}).get('baie_char_rnn_target_lines', 9))
            target_lines = max(6, min(12, base_target_lines + random.choice([-1,0,1])))
            max_lines = int(self.config.get('llm', {}).get('baie_char_rnn_max_lines', 10))
            # 初始token
            last_idx = enc[-1] if enc else (bos_id if bos_id is not None else pad_id)
            generated: List[int] = []
            enders = set(["。","！","？","…","—"])
            lines_count = 0
            cur_len = 0
            for _ in range(length):
                # 如果达到最大行数，停止生成
                if lines_count >= max_lines:
                    break
                x = torch.tensor([[last_idx]], dtype=torch.long)
                with torch.no_grad():
                    logits, h = self.char_rnn(x, h)
                    # 动态采样温度：行首更保守
                    local_temperature = temperature if cur_len >= 10 else max(0.5, temperature - 0.1)
                    logits = logits[:, -1, :] / max(1e-6, local_temperature)
                    # 重复惩罚：对近期出现的字符降权
                    if rep_window > 0 and generated:
                        for j in generated[-rep_window:]:
                            logits[0, j] -= rep_penalty
                    probs = torch.softmax(logits, dim=-1)[0]
                    # top-k 截断（行首更保守）
                    local_top_k = top_k if cur_len >= 10 else max(40, top_k - 20)
                    if local_top_k > 0 and local_top_k < probs.numel():
                        kth = torch.topk(probs, local_top_k).values.min()
                        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
                    # nucleus(top-p) 截断（行首更保守）
                    local_top_p = top_p if cur_len >= 10 else min(0.90, top_p)
                    if 0.0 < local_top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumsum = torch.cumsum(sorted_probs, dim=0)
                        mask = cumsum <= local_top_p
                        if not mask.any():
                            mask[0] = True
                        allowed_idx = sorted_idx[mask]
                        masked = torch.zeros_like(probs)
                        masked[allowed_idx] = probs[allowed_idx]
                        probs = masked
                    # 归一化
                    total = probs.sum()
                    probs = (probs / total) if total.item() > 0 else torch.softmax(logits, dim=-1)[0]
                    next_idx = torch.multinomial(probs, num_samples=1).item()
                last_idx = next_idx
                generated.append(next_idx)
                # 解码当前字符并行级控制
                ch = self.char_itos.get(next_idx, "")
                if ch:
                    # 统计当前行长度
                    if ch == "\n":
                        lines_count += 1
                        cur_len = 0
                    else:
                        cur_len += 1
                    # 句末标点触发软换行
                    if ch in enders and cur_len >= 10:
                        if random.random() < 0.45:
                            generated.append(self.char_stoi.get('\n', next_idx))
                            lines_count += 1
                            cur_len = 0
                    # 强制长度上限换行
                    if cur_len >= 24:
                        generated.append(self.char_stoi.get('\n', next_idx))
                        lines_count += 1
                        cur_len = 0
                    # 达到目标行数且已换行，可提前停止
                    if lines_count >= target_lines and ch in enders:
                        break
            # 解码与清理：移除特殊符号
            chars: List[str] = []
            for idx in generated:
                if idx in (pad_id, bos_id, eos_id):
                    continue
                ch = self.char_itos.get(idx, "")
                if not ch:
                    continue
                if ch == "\n":
                    chars.append("\n")
                else:
                    chars.append(ch)
            text = "".join(chars)
            # 清理空行与首尾空白
            text = "\n".join([ln.strip() for ln in text.splitlines() if ln.strip()])
            return text
        except Exception as e:
            logger.warning(f"CharRNN生成失败: {e}")
            return ""

    def generate_lines(self, phase: str, context: Dict[str, Any], emotion_weights: Optional[Dict[str, float]] = None) -> List[str]:
        try:
            prompt = self._build_prompt(phase, context, self.persona, emotion_weights)
            # 优先级：CharRNN > HF > CPU > 模板
            text = self._llm_generate_char_rnn(prompt) or self._llm_generate_hf(prompt) or self._llm_generate_cpu(prompt)
            if text:
                raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                lines = self._post_process_lines(raw_lines, emotion_weights)
                return lines if lines else self._post_process_lines(self._template_generate(phase, context, emotion_weights), emotion_weights)
            else:
                return self._post_process_lines(self._template_generate(phase, context, emotion_weights), emotion_weights)
        except Exception as e:
            logger.warning(f"生成白厄自然语言对白失败，使用模板: {e}")