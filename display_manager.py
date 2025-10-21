import sys
import time
import re

import logging 
logger = logging.getLogger("OmphalosLogger") 

class DisplayManager:
    def __init__(self):
        self._last_update_time = 0
        self._progress_paused = False

    def update_and_display_progress(self, phase: str, current_value: float, max_value: float):
        # 每隔 0.1 秒才真正更新一次屏幕，避免I/O过于频繁
        current_time = time.time()
        if getattr(self, '_progress_paused', False):
            return
        progress = (current_value / max_value) if max_value > 0 else 0
        if current_time - self._last_update_time < 0.1 and progress < 0.99:
             return
        self._last_update_time = current_time

        bar_length = 50
        
        progress = min(max(progress, 0), 1.0) 
        
        filled_length = int(bar_length * progress)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        
        phase_map = {
            'inorganic': '阶段一：无机推演', 
            'organic': '阶段二：有机测算', 
            'normal': '阶段三：凡人时代', 
            'cycle': '阶段四：永劫轮回',
            'seed': '火种夺取'
        }
        phase_text = phase_map.get(phase, phase)
        
        message = f"演算进度: |{bar}| {progress:.1%} ({phase_text})"
        
        sys.stdout.write(f"\r{message}   ")
        sys.stdout.flush()

    def display_interruption_animation(self):
        spinner = ['/', '-', '\\', '|']
        message = "\033[91m警告：侦测异常反应... 原有进程已中断... 正在启动备用协议...\033[0m"
        logger.info(f"\n{message}")
        for i in range(20):
            spin_char = spinner[i % len(spinner)]
            sys.stdout.write(f"\r载入中... {spin_char}")
            sys.stdout.flush()
            time.sleep(0.1)
        logger.info("\n")

    # 新增：元对话（白厄自我觉察）
    def display_meta_dialogue(self, speaker_name: str, lines: list[str], type_delay: float = 0.03, emotion_weights: dict = None):
        """
        以打字机效果输出对白，并可根据情绪权重设置文字颜色。
        :param speaker_name: 说话者名称（例如：'白厄'）
        :param lines: 每一行对白的字符串列表
        :param type_delay: 每个字符之间的延迟秒数
        :param emotion_weights: 情绪权重字典，如 {'喜悦': 0.8, '愤怒': 0.2} 等
        """
        logger.info("\n\033[95m—— 元对话开始 ——\033[0m")
        self._progress_paused = True
        try:
            # 情绪颜色映射字典
            emotion_colors = {
                '喜悦': (255, 215, 0),    # 金色
                '信任': (70, 130, 180),   # 钢蓝色
                '恐惧': (128, 0, 128),    # 紫色
                '惊讶': (255, 165, 0),    # 橙色
                '悲伤': (70, 130, 180),   # 深蓝色
                '厌恶': (0, 128, 0),      # 绿色
                '愤怒': (220, 20, 60),    # 猩红
                '期待': (255, 105, 180)   # 热粉色
            }
            
            # 计算主要情绪对应的颜色
            default_color = (255, 255, 255)  # 白色
            text_color = default_color
            
            if emotion_weights:
                # 找到权重最高的情绪
                primary_emotion = max(emotion_weights.items(), key=lambda kv: kv[1])[0]
                if primary_emotion in emotion_colors:
                    text_color = emotion_colors[primary_emotion]
            
            # 生成颜色代码
            r, g, b = text_color
            color_code = f"\033[38;2;{r};{g};{b}m"
            reset_code = "\033[0m"
            
            for raw in lines:
                # 如果行已包含"【...】"样式的说话者前缀，则不再加前缀
                try:
                    s = str(raw)
                except Exception:
                    s = ""
                stripped = s.lstrip()
                if re.match(r'^【[^】]{1,20}】', stripped):
                    text = stripped
                else:
                    text = f"【{speaker_name}】{s}"
                
                # 用颜色代码包装文本
                colored_text = f"{color_code}{text}{reset_code}"
                
                # 改为整行输出以避免重复字符叠加
                sys.stdout.write(colored_text + "\n")
                sys.stdout.flush()
                time.sleep(0.4)
        finally:
            logger.info("\033[95m—— 元对话结束 ——\033[0m\n")
            self._progress_paused = False

    # 控制是否显示情绪状态的标志
    _show_emotions = False
    
    @classmethod
    def set_emotion_display(cls, show: bool):
        """设置是否显示情绪状态"""
        cls._show_emotions = show
    
    @classmethod
    def get_emotion_display(cls):
        """获取是否显示情绪状态"""
        return cls._show_emotions
    
    def display_emotion_state(self, speaker_name: str, label: str, weights: dict, color_rgb: tuple[int,int,int], type_delay: float = 0.0):
        # 只有在启用情绪显示时才执行显示操作
        if not self._show_emotions:
            return
            
        try:
            r,g,b = color_rgb
            color_code = f"\033[38;2;{r};{g};{b}m"
            reset_code = "\033[0m"
            # 构建权重概览（只显示前4个）
            top_items = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:4]
            summary = ", ".join([f"{k}:{v:.2f}" for k,v in top_items])
            text = f"{color_code}[{speaker_name} 情绪] {label} | {summary}{reset_code}"
            # 简单打字效果
            if type_delay and type_delay > 0:
                for ch in text:
                    print(ch, end='', flush=True)
                    time.sleep(type_delay)
                print()
            else:
                print(text)
            logger.info(f"[Emotion] {speaker_name}: {label} -> {summary}")
        except Exception as e:
            logger.warning(f"显示情绪状态时发生异常: {e}")
