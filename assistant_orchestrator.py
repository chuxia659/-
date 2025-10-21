import logging
from typing import Any, Dict, Optional

from config import config
from baie_llm_interface import BaieLlmInterface
from skills.registry import SkillRegistry
from constants import PATH_NAMES, TITAN_NAMES

logger = logging.getLogger("OmphalosLogger")

class AssistantOrchestrator:
    """
    让“白厄”具备基础的助理编排能力：
    - 根据用户输入做简单意图判断（对话/技能调用）。
    - 对话场景下调用 BaieLlmInterface 生成符合白厄风格的多行对白。
    - 技能场景下调用 SkillRegistry 执行操作并返回结构化结果。
    """
    def __init__(self, role: str = "baie"):
        self.skills = SkillRegistry()
        self.baie = BaieLlmInterface(config)
        self.role = role.lower()
        # 角色风格注入：来古士/白厄（伙伴化）
        try:
            if self.role == "laigushi":
                p = dict(self.baie.persona or {})
                p["name"] = "来古士"
                p["traits"] = ["崇敬", "祭仪", "冷静", "理性", "旁观"]
                p["style_keywords"] = ["典仪感", "敬语", "冷静叙述", "理性阐释", "对毁灭漠视"]
                p["values"] = ["秩序", "记录", "服膺命运", "毁灭漠视"]
                self.baie.persona = p
            else:
                # 白厄伙伴化：增强口吻为“兄弟/伙伴”，但保持克制与留白
                p = dict(self.baie.persona or {})
                sk = list(set((p.get("style_keywords") or []) + ["兄弟口吻", "伙伴化交流", "亲近但克制", "直给与简练"]))
                p["style_keywords"] = sk
                self.baie.persona = p
        except Exception:
            pass

    def handle_user_input(self, user_text: str, phase: str = "HUMAN", context: Optional[Dict[str, Any]] = None, emotion_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        if context is None:
            context = {}
        lower = user_text.strip().lower()

        # 角色定制意图：来古士偏向世界数据/事件调度
        if self.role == "laigushi":
            if any(k in lower for k in ["世界数据", "世界状态", "世界概况", "snapshot", "报告"]):
                return {"mode": "skill", "skill": "world_snapshot", "result": self.skills.call("world_snapshot")}
            if any(k in lower for k in ["列出事件", "事件列表", "查看事件"]):
                return {"mode": "skill", "skill": "list_world_events", "result": self.skills.call("list_world_events")}
            if any(k in lower for k in ["清空事件", "移除所有事件"]):
                return {"mode": "skill", "skill": "clear_world_events", "result": self.skills.call("clear_world_events")}
            if any(k in lower for k in ["已执行事件", "查看已执行", "事件执行情况"]):
                return {"mode": "skill", "skill": "peek_world_events_applied", "result": self.skills.call("peek_world_events_applied")}
            if any(k in lower for k in ["已执行事件历史", "事件历史", "历史事件"]):
                # 解析筛选参数：支持 n/limit、type/path/titan、contains 以及自然语言“最近N代”
                params = {}
                try:
                    import re
                    text = user_text
                    # 关键词对（n=10; limit=10; type=path_scale; path=秩序; titan=负世; contains=暗幕）
                    kvs = [seg.strip() for seg in text.replace("；", ";").split(";") if seg.strip()]
                    for kv in kvs:
                        if "=" in kv:
                            k, v = [s.strip() for s in kv.split("=", 1)]
                            if k in ("n", "limit"):
                                try:
                                    params["limit"] = int(v)
                                except Exception:
                                    pass
                            elif k in ("type",):
                                params["type"] = v
                            elif k in ("path", "path_name"):
                                params["path"] = v
                            elif k in ("titan", "titan_name"):
                                params["titan"] = v
                            elif k in ("contains",):
                                params["contains"] = v
                    # 自然语言：最近N代
                    m = re.search(r"最近\s*(\d+)\s*代", text)
                    if m:
                        params["limit"] = int(m.group(1))
                    # 类型联想
                    tl = text
                    if ("倾斜" in tl) or ("提升路径" in tl) or ("增强路径" in tl) or ("偏向" in tl) or ("路径缩放" in tl):
                        params.setdefault("type", "path_scale")
                    if ("增强泰坦" in tl) or ("提升泰坦" in tl) or ("泰坦倾斜" in tl):
                        params.setdefault("type", "titan_scale")
                    if ("肃清" in tl) or ("净化" in tl) or ("清洗" in tl):
                        params.setdefault("type", "purge_path")
                    if ("暗幕" in tl) or ("熄灭" in tl) or ("停电" in tl) or ("黑暗" in tl):
                        params.setdefault("type", "blackout")
                    # 路径/泰坦名称捕捉
                    for pn in PATH_NAMES:
                        if pn in tl:
                            params.setdefault("path", pn)
                            break
                    for tn in TITAN_NAMES:
                        if tn in tl:
                            params.setdefault("titan", tn)
                            break
                    # 引号内文本视作 contains
                    m2 = re.search(r"[\"\'“”‘’]([^\"\'“”‘’]+)[\"\'“”‘’]", text)
                    if m2:
                        params.setdefault("contains", m2.group(1).strip())
                except Exception:
                    pass
                return {"mode": "skill", "skill": "peek_world_events_history", "result": self.skills.call("peek_world_events_history", params)}
            if any(k in lower for k in ["删除事件", "移除事件"]):
                # 简易解析：尝试从文本中抓取事件名（引号或关键字后段）
                name = None
                import re
                m = re.search(r"[\"\'“”‘’]?([\u4e00-\u9fa5A-Za-z0-9_\-]+)[\"\'“”‘’]?", user_text)
                if m:
                    name = m.group(1)
                return {"mode": "skill", "skill": "remove_world_event", "result": self.skills.call("remove_world_event", {"name": name} if name else {})}
            if any(k in lower for k in ["添加事件", "新增事件", "调度事件", "安排事件"]):
                # 支持简单格式：事件: 名称|时间|描述
                name, when, payload = None, None, {}
                if "事件" in user_text:
                    try:
                        spec = user_text.split("事件", 1)[-1]
                        spec = spec.split(":", 1)[-1] if ":" in spec else spec
                        parts = [p.strip() for p in spec.split("|")]
                        name = parts[0] if len(parts) > 0 and parts[0] else None
                        when = parts[1] if len(parts) > 1 and parts[1] else None
                        desc = parts[2] if len(parts) > 2 and parts[2] else None
                        if desc:
                            payload = {"desc": desc}
                            # 轻量解析 key=value; 对，注入到payload（type/path_name/titan_name/scale/strength/repeat）
                            try:
                                kvs = [seg.strip() for seg in desc.replace("；", ";").split(";") if seg.strip()]
                                for kv in kvs:
                                    if "=" in kv:
                                        k, v = [s.strip() for s in kv.split("=", 1)]
                                        if k in ("scale", "strength"):
                                            try:
                                                payload[k] = float(v)
                                            except Exception:
                                                payload[k] = v
                                        elif k in ("repeat",):
                                            payload[k] = v.lower() in ("true", "1", "yes", "y")
                                        else:
                                            payload[k] = v
                            except Exception:
                                pass
                    except Exception:
                        pass
                # 自然语言联想：从用户文本自动补全 type/path/titan/scale/strength
                try:
                    text = user_text
                    if payload.get("type") is None:
                        if any(w in text for w in ["倾斜", "提升路径", "增强路径", "偏向"]):
                            payload["type"] = "path_scale"
                        elif any(w in text for w in ["增强泰坦", "提升泰坦", "加重泰坦"]):
                            payload["type"] = "titan_scale"
                        elif any(w in text for w in ["肃清", "净化", "清洗"]):
                            payload["type"] = "purge_path"
                        elif any(w in text for w in ["暗幕", "熄灭", "停电", "黑暗"]):
                            payload["type"] = "blackout"
                    if payload.get("type") == "path_scale" and not payload.get("path_name"):
                        for pn in PATH_NAMES:
                            if pn in text:
                                payload["path_name"] = pn
                                break
                    if payload.get("type") in ("path_scale", "purge_path") and not payload.get("path_name"):
                        # 二次联想：常见路径词
                        for pn in ["毁灭", "秩序", "自由", "虚无", "创造", "复仇", "慈悲", "智慧"]:
                            if pn in text:
                                payload["path_name"] = pn
                                break
                    if payload.get("type") == "titan_scale" and not payload.get("titan_name"):
                        for tn in TITAN_NAMES:
                            if tn in text:
                                payload["titan_name"] = tn
                                break
                    # 缩放/强度默认值：根据语义设定
                    if payload.get("type") == "path_scale" and not payload.get("scale"):
                        payload["scale"] = 1.2 if any(w in text for w in ["增强", "提升", "加重"]) else 0.8
                    if payload.get("type") == "titan_scale" and not payload.get("scale"):
                        payload["scale"] = 1.2 if any(w in text for w in ["增强", "提升", "加重"]) else 0.9
                    if payload.get("type") == "purge_path" and not payload.get("strength"):
                        payload["strength"] = 0.2
                    if payload.get("type") == "blackout" and not payload.get("strength"):
                        payload["strength"] = 0.1
                except Exception:
                    pass
                # 时间触发推断：支持“每代/每周期/第X代/第X周期”
                try:
                    if not when:
                        tl = user_text.lower()
                        if ("每代" in user_text) or ("each" in tl):
                            when = "每代"
                        elif ("每周期" in user_text) or ("each_cycle" in tl):
                            when = "每周期"
                        else:
                            import re
                            m = re.search(r"第\s*(\d+)\s*代", user_text)
                            if m:
                                when = f"第{int(m.group(1))}代"
                            else:
                                m2 = re.search(r"第\s*(\d+)\s*周期", user_text)
                                if m2:
                                    when = f"第{int(m2.group(1))}周期"
                except Exception:
                    pass
                params = {"name": name or "未命名事件", "when": when or "unknown", "payload": payload or {"raw": user_text}}
                return {"mode": "skill", "skill": "add_world_event", "result": self.skills.call("add_world_event", params)}

        # 通用意图（两角色共享）
        if any(k in lower for k in ["时间线", "总结", "timeline"]):
            res = self.skills.call("summarize_latest_timeline")
            return {"mode": "skill", "skill": "summarize_latest_timeline", "result": res}
        if any(k in lower for k in ["人格", "persona"]):
            res = self.skills.call("read_persona")
            return {"mode": "skill", "skill": "read_persona", "result": res}
        if any(k in lower for k in ["模型", "gguf", "权重", "models"]):
            res = self.skills.call("list_models_dir")
            return {"mode": "skill", "skill": "list_models_dir", "result": res}
        if any(k in lower for k in ["白厄状态", "人际关系", "白厄的状态"]):
            res = self.skills.call("get_baie_status")
            return {"mode": "skill", "skill": "get_baie_status", "result": res}

        # 默认：走对白生成（多行）。注入角色风格提示作为第一行摘要。
        ctx = dict(context)
        hint = None
        if self.role == "laigushi":
            hint = "语气: 崇敬与典仪；对世界毁灭漠视；偏向报告与调度。"
        else:
            hint = "语气: 兄弟与伙伴；亲近但克制；简练直给。"
        raw = ctx.get("raw_lines", [])
        raw = [hint] + ([user_text] if user_text else [])
        ctx["raw_lines"] = raw
        try:
            lines = self.baie.generate_lines(phase=phase, context=ctx, emotion_weights=emotion_weights) or []
        except Exception as e:
            logger.warning(f"assistant generate_lines failed: {e}")
            lines = []
        return {"mode": "dialogue", "lines": lines}

if __name__ == "__main__":
    # 简易自测：命令行快速调用（非交互）
    ao = AssistantOrchestrator()
    demo = [
        "帮我总结最新时间线",
        "展示人格",
        "列出模型目录",
        "你怎么看待秩序与熵？",
    ]
    for q in demo:
        out = ao.handle_user_input(q)
        print("Q:", q)
        print("OUT:", out)
        print("-----")