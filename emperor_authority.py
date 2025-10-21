import json
import os
import threading
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import networkx as nx

from display_manager import DisplayManager

logger = logging.getLogger("OmphalosLogger")

# 简单的图情绪学习器（不依赖torch-geometric）。
# 通过邻居消息传递更新每个角色的情绪嵌入，并输出若干标准情绪维度。
class GraphEmotionLearner(nn.Module):
    def __init__(self, num_emotions: int = 8, embed_dim: int = 16):
        super().__init__()
        self.num_emotions = num_emotions
        self.embed_dim = embed_dim
        # 输入特征到嵌入
        self.in_proj = nn.Linear(12, embed_dim)  # 12维基础特征：性格/行为的统计特征简化
        # 消息传递（邻居聚合）
        self.msg_proj = nn.Linear(embed_dim, embed_dim)
        # 输出到情绪维度
        self.out_proj = nn.Linear(embed_dim, num_emotions)
        # 激活
        self.act = nn.Tanh()

    def forward(self, x_feat: torch.Tensor, adj: torch.Tensor, steps: int = 2) -> torch.Tensor:
        # x_feat: [N, 12]
        # adj: [N, N]，未规范化的邻接矩阵
        h = self.act(self.in_proj(x_feat))  # [N, D]
        # 简单的均值聚合
        deg = torch.clamp(adj.sum(dim=1, keepdim=True), min=1.0)
        norm_adj = adj / deg
        for _ in range(steps):
            m = norm_adj @ h  # [N, D]
            h = self.act(h + self.msg_proj(m))
        y = torch.softmax(self.out_proj(h), dim=-1)  # [N, E]
        return y

# 帝皇权柄：负责字符图构建、情绪推断与展示。
class EmperorAuthority:
    def __init__(self, display_manager: Optional[DisplayManager] = None):
        self.display_manager = display_manager or DisplayManager()
        self.graph = nx.Graph()
        self.characters: Dict[str, Dict] = {}
        self.emotion_labels = [
            "喜悦", "信任", "恐惧", "惊讶", "悲伤", "厌恶", "愤怒", "期待"
        ]
        self.model = GraphEmotionLearner(num_emotions=len(self.emotion_labels), embed_dim=16)
        # 新增：学习器
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self._open = False
        self._lock = threading.Lock()
        # 确保线程安全的初始化
        with self._lock:
            pass
    
    def _create_test_characters(self):
        """创建测试角色数据，当没有真实数据时使用"""
        test_characters = {
            "卡厄斯兰那": {
                "traits": ["勇敢", "无畏", "坚定", "混沌", "冲动"],
                "behaviors": ["攻击", "破坏", "威胁"]
            },
            "白厄": {
                "traits": ["智慧", "理性", "冷静", "内向", "谨慎"],
                "behaviors": ["旁观", "记录", "中立"]
            },
            "观察者": {
                "traits": ["好奇", "探索", "求知", "外向", "热情"],
                "behaviors": ["帮助", "守护", "合作"]
            },
            "黄金裔": {
                "traits": ["仁慈", "宽容", "同理", "领导", "主导"],
                "behaviors": ["善意", "援助"]
            }
        }
        
        # 添加角色到图中
        for name, info in test_characters.items():
            self.characters[name] = info
            self.graph.add_node(name)
        
        # 添加一些边连接角色
        edges = [
            ("卡厄斯兰那", "白厄", {"weight": 0.8}),
            ("白厄", "观察者", {"weight": 0.9}),
            ("观察者", "黄金裔", {"weight": 0.7}),
            ("黄金裔", "卡厄斯兰那", {"weight": 0.5})
        ]
        for u, v, data in edges:
            self.graph.add_edge(u, v, **data)

    # 加载AI文库（本地JSON）。期望结构：
    # {
    #   "characters": [
    #       {"name": "角色A", "traits": [..], "behaviors": [..], "relations": [{"to": "角色B", "type": "盟友", "weight": 0.7}]}
    #   ]
    # }
    def load_library(self, path: str) -> bool:
        try:
            if not path or not os.path.exists(path):
                logger.warning(f"AI文库路径不可用：{path}")
                return False
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            chars = data.get('characters', [])
            if not chars:
                logger.warning("AI文库中未发现characters数据。")
                return False
            self.characters.clear()
            self.graph.clear()
            for ch in chars:
                name = ch.get('name')
                if not name: continue
                self.characters[name] = {
                    'traits': ch.get('traits', []),
                    'behaviors': ch.get('behaviors', []),
                    'relations': ch.get('relations', [])
                }
                self.graph.add_node(name)
            # 建边
            for name, info in self.characters.items():
                for rel in info.get('relations', []):
                    to = rel.get('to'); w = float(rel.get('weight', 1.0))
                    if to and to in self.characters:
                        self.graph.add_edge(name, to, weight=w)
            logger.info(f"帝皇权柄：已加载 {len(self.characters)} 位角色，边数 {self.graph.number_of_edges()}。")
            return True
        except Exception as e:
            logger.error(f"加载AI文库失败: {e}")
            return False

    def _build_features(self) -> torch.Tensor:
        # 将traits/behaviors转换为12维统计特征：
        # 简化计数：积极/消极/中立行为、外向/内向等标签计数（示例）。
        def encode(info: Dict) -> List[float]:
            traits = ' '.join(info.get('traits', []))
            behaviors = ' '.join(info.get('behaviors', []))
            def count_keywords(text: str, kws: List[str]) -> int:
                return sum(text.count(k) for k in kws)
            # 伪特征组
            pos_beh = count_keywords(behaviors, ['帮助','守护','合作','善意','援助'])
            neg_beh = count_keywords(behaviors, ['背叛','攻击','破坏','威胁','欺骗'])
            neu_beh = count_keywords(behaviors, ['旁观','沉默','中立','记录'])
            extro = count_keywords(traits, ['外向','领导','主导','热情'])
            intro = count_keywords(traits, ['内向','谨慎','思考','保守'])
            brave = count_keywords(traits, ['勇敢','无畏','坚定'])
            fear = count_keywords(traits, ['恐惧','焦虑','怯懦'])
            wise = count_keywords(traits, ['智慧','理性','冷静'])
            chaos = count_keywords(traits, ['混沌','冲动','失控'])
            kind = count_keywords(traits, ['仁慈','宽容','同理'])
            cruel = count_keywords(traits, ['残忍','冷酷','报复'])
            curious = count_keywords(traits, ['好奇','探索','求知'])
            vec = [pos_beh, neg_beh, neu_beh, extro, intro, brave, fear, wise, chaos, kind, cruel, curious]
            return [float(v) for v in vec]
        feats = [encode(self.characters[n]) for n in self.graph.nodes]
        x = torch.tensor(feats, dtype=torch.float32)
        return x

    def _build_adj(self) -> torch.Tensor:
        nodes = list(self.graph.nodes)
        idx = {n:i for i,n in enumerate(nodes)}
        N = len(nodes)
        adj = torch.zeros((N, N), dtype=torch.float32)
        for u,v,data in self.graph.edges(data=True):
            i = idx[u]; j = idx[v]
            w = float(data.get('weight', 1.0))
            adj[i,j] = w; adj[j,i] = w
        # 若无边，构造弱完全图避免退化
        if self.graph.number_of_edges() == 0 and N > 1:
            adj += 0.1  # 轻微连接
            for i in range(N):
                adj[i,i] = 0.0
        return adj

    def _compute_heuristic_targets(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 12] -> 8维软标签（按特征启发式映射）
        pos_beh, neg_beh, neu_beh = x[:,0], x[:,1], x[:,2]
        extro, intro = x[:,3], x[:,4]
        brave, fear = x[:,5], x[:,6]
        wise, chaos = x[:,7], x[:,8]
        kind, cruel = x[:,9], x[:,10]
        curious = x[:,11]
        # 原始分数（可微）
        joy = pos_beh + kind + brave - 0.5*neg_beh - 0.5*fear
        trust = kind + wise - 0.5*chaos - 0.5*cruel
        fear_e = fear + 0.5*neg_beh + 0.3*intro - 0.3*brave - 0.2*extro
        surprise = extro + curious - 0.3*intro
        sadness = 0.6*intro + 0.5*neg_beh + 0.3*fear - 0.4*pos_beh - 0.2*extro
        disgust = cruel + 0.5*chaos + 0.5*neg_beh - 0.4*kind - 0.3*wise
        anger = 0.7*neg_beh + 0.3*fear + 0.3*chaos - 0.3*kind - 0.2*wise
        anticipation = curious + 0.4*extro + 0.3*brave - 0.3*intro - 0.2*neu_beh
        scores = torch.stack([joy, trust, fear_e, surprise, sadness, disgust, anger, anticipation], dim=1)  # [N,8]
        # 归一化为概率
        targets = torch.softmax(scores, dim=1)
        return targets

    def train_on_current_graph(self, epochs: int = 1, steps: int = 2):
        if self.graph.number_of_nodes() == 0:
            return
        x = self._build_features()
        adj = self._build_adj()
        targets = self._compute_heuristic_targets(x)
        self.model.train()
        for _ in range(max(1, epochs)):
            y = self.model(x, adj, steps=steps)  # [N,E]
            # 交叉熵等价的软标签负对数似然（每节点平均）
            loss = - (targets * torch.log(y + 1e-8)).sum(dim=1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        # 切推断模式
        self.model.eval()

    def infer_all(self, steps: int = 2) -> List[Tuple[str, Dict[str, float]]]:
        if self.graph.number_of_nodes() == 0:
            return []
        x = self._build_features()
        adj = self._build_adj()
        with torch.no_grad():
            y = self.model(x, adj, steps=steps)  # [N, E]
        nodes = list(self.graph.nodes)
        out = []
        for i, name in enumerate(nodes):
            weights = {self.emotion_labels[k]: float(y[i,k].item()) for k in range(y.shape[1])}
            # 选择最大值对应标签
            label = max(weights.items(), key=lambda kv: kv[1])[0]
            out.append((name, label, weights))
        return out

    def open(self):
        with self._lock:
            self._open = True

    def close(self):
        with self._lock:
            self._open = False

    def toggle(self):
        # 增加详细日志，确保面板状态切换可见
        logger.debug(f"[帝皇权柄] 切换面板状态前 - 当前状态: {self._open}")
        with self._lock:
            was_open = self._open
            self._open = not self._open
            new_state = self._open
            logger.debug(f"[帝皇权柄] 切换面板状态后 - 新状态: {new_state}")
            
            if not was_open and new_state:
                logger.info("\n\033[95m帝皇权柄已打开，正在立即输出情绪数据\033[0m")
            else:
                logger.info(f"\n\033[95m帝皇权柄已{"关闭" if was_open else "打开"}\033[0m")
        
        # 同步控制情绪显示状态
        try:
            self.display_manager.set_emotion_display(new_state)
            logger.debug(f"[帝皇权柄] 情绪显示状态已同步: {new_state}")
        except Exception as e:
            logger.warning(f"[帝皇权柄] 同步情绪显示状态失败: {e}")
            
        # 在锁外执行omphalos_tick，避免锁竞争
        if not was_open and new_state:
            logger.debug("[帝皇权柄] 面板从关闭变为打开，立即触发omphalos_tick")
            try:
                self.omphalos_tick('manual', 0.0, 1.0)
                logger.debug("[帝皇权柄] omphalos_tick触发完成")
            except Exception as e:
                logger.warning(f"[帝皇权柄] 手动刷新失败: {e}")
                # 记录完整异常堆栈用于调试
                import traceback
                logger.debug(f"[帝皇权柄] 异常详情: {traceback.format_exc()}")

    def omphalos_tick(self, phase: str = 'cycle', current_value: float = 0.0, max_value: float = 1.0):
        # 以翁法罗斯涡心的方式进行一次刷新：训练+展示+进度条
        logger.debug(f"[翁法罗斯涡心] 接收到tick触发请求 - 阶段: {phase}, 当前值: {current_value}, 最大值: {max_value}")
        try:
            # 首先检查锁是否存在和有效
            if not hasattr(self, '_lock'):
                logger.error("[翁法罗斯涡心] 致命错误: _lock属性不存在")
                # 尝试创建锁
                self._lock = threading.Lock()
                logger.error("[翁法罗斯涡心] 已尝试创建缺失的锁")
            
            with self._lock:
                # 检查面板是否打开
                logger.debug(f"[翁法罗斯涡心] 面板状态检查: {self._open}")
                if not self._open:
                    logger.debug("[翁法罗斯涡心] 面板未打开，跳过tick处理")
                    return
                
                # 确保字符图不为空，即使没有AI文库也创建一些测试数据
                logger.debug(f"[翁法罗斯涡心] 当前图节点数量: {len(self.graph.nodes)}")
                if len(self.graph.nodes) == 0:
                    logger.info("[翁法罗斯涡心] 字符图为空，正在创建测试角色数据")
                    self._create_test_characters()
                    logger.debug(f"[翁法罗斯涡心] 测试数据创建完成，节点数量: {len(self.graph.nodes)}")
                
                # 微调（1个epoch，低开销）
                try:
                    logger.debug("[翁法罗斯涡心] 开始训练情绪模型")
                    self.train_on_current_graph(epochs=1, steps=2)
                    logger.debug("[翁法罗斯涡心] 模型训练完成")
                except Exception as train_error:
                    logger.error(f"[翁法罗斯涡心] 模型训练失败: {train_error}")
                    # 继续执行，尝试使用现有模型
                    
                # 直接实现情绪显示逻辑
                try:
                    results = self.infer_all(steps=2)
                    logger.debug(f"[翁法罗斯涡心] 情绪推断完成，结果数量: {len(results) if results else 0}")
                except Exception as infer_error:
                    logger.error(f"[翁法罗斯涡心] 情绪推断失败: {infer_error}")
                    results = None
                
                if not results:
                    logger.info("[翁法罗斯涡心] 暂无情绪数据，已尝试创建测试数据")
                    return
                    
                # 添加分隔线，使输出更清晰
                logger.info("\n\033[96m===== 翁法罗斯涡心情绪数据 =====\033[0m")
                # 按名称排序展示所有可用角色
                results.sort(key=lambda t: t[0])
                
                displayed_count = 0
                for name, label, weights in results:
                    try:
                        # 使用固定颜色映射（按情绪标签哈希）
                        h = abs(hash(label)) % 255
                        color = (h, (h*7)%255, (h*13)%255)
                        
                        try:
                            self.display_manager.display_emotion_state(name, label, weights, color_rgb=color, type_delay=0.0)
                            displayed_count += 1
                        except Exception as display_error:
                            # 保底打印
                            top_items = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:4]
                            summary = ", ".join([f"{k}:{v:.2f}" for k,v in top_items])
                            logger.info(f"[{name}] {label} | {summary}")
                            displayed_count += 1
                            logger.debug(f"[翁法罗斯涡心] 保底显示已触发: {display_error}")
                    except Exception as item_error:
                        logger.warning(f"[翁法罗斯涡心] 处理角色数据失败 {name}: {item_error}")
                
                logger.info(f"[翁法罗斯涡心] 成功显示 {displayed_count} 个角色的情绪数据")
                # 添加结束分隔线
                logger.info("\033[96m============================\033[0m\n")
            
            # 同步进度样式（不强依赖phase映射）
            try:
                logger.debug("[翁法罗斯涡心] 更新进度条显示")
                self.display_manager.update_and_display_progress(phase, current_value, max_value)
            except Exception as progress_error:
                logger.debug(f"[翁法罗斯涡心] 进度条更新失败: {progress_error}")
                # 进度条失败不影响主要功能
                pass
                
            logger.debug("[翁法罗斯涡心] tick处理完成")
        except Exception as e:
            logger.warning(f"[翁法罗斯涡心] 刷新失败: {e}")
            # 记录完整异常堆栈用于调试
            import traceback
            logger.debug(f"[翁法罗斯涡心] 异常详情: {traceback.format_exc()}")

    def display_emotions(self, type_delay: float = 0.0):
        # 此方法已废弃，所有显示逻辑已移至omphalos_tick内部
        # 保留此方法以避免其他代码调用出错
        pass

# 帝皇权柄控制器
class EmperorAuthorityController:
    def __init__(self, emperor: EmperorAuthority, hotkey: str = 'e'):
        self.emperor = emperor
        self.hotkey = hotkey
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._running:
            return
        self._running = True
        logger.info(f"帝皇权柄已启动，请在翁法罗斯创世涡心中输入 '{self.hotkey}' 切换面板显示")
        
        # 移除所有自动调用display_emotions的逻辑，完全依赖omphalos_tick触发
        def refresh_loop():
            import time
            try:
                while self._running:
                    # 空循环，只保持线程运行即可
                    time.sleep(0.5)
            except Exception as e:
                logger.warning(f"帝皇权柄刷新线程异常：{e}")
        
        # 启动刷新线程
        self._thread = threading.Thread(target=refresh_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            try:
                self._thread.join(timeout=1.0)
            except Exception:
                pass