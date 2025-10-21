import os
import json
from typing import Callable, Dict, Any, Optional, List
import time

class SkillRegistry:
    """
    一个极简技能系统：
    - 注册若干可调用技能（函数），用于访问项目数据或执行操作。
    - 通过名称调用技能，返回结构化结果。
    """
    def __init__(self):
        self._skills: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self._register_builtin_skills()

    def register(self, name: str, func: Callable[[Dict[str, Any]], Dict[str, Any]]):
        self._skills[name] = func

    def list_skills(self) -> List[str]:
        return sorted(list(self._skills.keys()))

    def call(self, name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if params is None:
            params = {}
        if name not in self._skills:
            return {"ok": False, "error": f"skill '{name}' not found"}
        try:
            result = self._skills[name](params)
            if "ok" not in result:
                result["ok"] = True
            return result
        except Exception as e:
            return {"ok": False, "error": f"skill '{name}' execution failed: {e}"}

    # 内置技能实现
    def _register_builtin_skills(self):
        self.register("list_available_timelines", self._skill_list_available_timelines)
        self.register("summarize_latest_timeline", self._skill_summarize_latest_timeline)
        self.register("read_persona", self._skill_read_persona)
        self.register("list_models_dir", self._skill_list_models_dir)
        # 新增：世界数据与事件调度相关技能
        self.register("world_snapshot", self._skill_world_snapshot)
        self.register("list_world_events", self._skill_list_world_events)
        self.register("add_world_event", self._skill_add_world_event)
        self.register("remove_world_event", self._skill_remove_world_event)
        self.register("clear_world_events", self._skill_clear_world_events)
        self.register("peek_world_events_applied", self._skill_peek_world_events_applied)
        # 新增：历史事件查询（最近N代）
        self.register("peek_world_events_history", self._skill_peek_world_events_history)
        # 新增：白厄状态查询（含人际关系）
        self.register("get_baie_status", self._skill_get_baie_status)

    # --- helpers ---
    def _find_latest_timeline_file(self) -> Optional[str]:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        files = []
        for name in os.listdir(root):
            if name.startswith("generation_timeline-") and name.endswith(".json"):
                files.append(os.path.join(root, name))
        if not files:
            return None
        # 依据最后修改时间排序，选最新
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files[0]

    def _events_file_path(self) -> str:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        return os.path.join(root, "data", "world_events_queue.json")

    def _read_events_queue(self) -> List[Dict[str, Any]]:
        path = self._events_file_path()
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f) or []
        except Exception:
            return []

    def _write_events_queue(self, events: List[Dict[str, Any]]):
        path = self._events_file_path()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(events, f, ensure_ascii=False, indent=2)

    # --- skill impls ---
    def _skill_list_available_timelines(self, params: Dict[str, Any]) -> Dict[str, Any]:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        entries = []
        for name in os.listdir(root):
            if name.startswith("generation_timeline-") and name.endswith(".json"):
                entries.append(name)
        return {"ok": True, "timelines": sorted(entries)}

    def _skill_summarize_latest_timeline(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = self._find_latest_timeline_file()
        if not path:
            return {"ok": False, "error": "no timeline files"}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            return {"ok": False, "error": f"read timeline failed: {e}"}
        # 轻量摘要：统计条目数、阶段、提示命中等关键字段（尽量鲁棒）
        summary = {
            "file": os.path.basename(path),
            "entries": 0,
            "phase_hint": None,
            "replace_hits": 0,
            "prune_repeats": 0,
        }
        try:
            entries = data if isinstance(data, list) else data.get("events") or data.get("entries") or []
            summary["entries"] = len(entries) if isinstance(entries, list) else 0
            summary["phase_hint"] = data.get("phase") or data.get("stage")
            summary["replace_hits"] = int(data.get("replace_hits", 0))
            summary["prune_repeats"] = int(data.get("prune_repeats", 0))
        except Exception:
            pass
        # 生成一段人类可读文字
        text = []
        text.append(f"时间线文件: {summary['file']}")
        text.append(f"记录条目: {summary['entries']}")
        if summary["phase_hint"]:
            text.append(f"阶段: {summary['phase_hint']}")
        text.append(f"替换命中: {summary['replace_hits']} / 重复修剪: {summary['prune_repeats']}")
        return {"ok": True, "summary": summary, "text": "；".join(text)}

    def _skill_read_persona(self, params: Dict[str, Any]) -> Dict[str, Any]:
        # 优先读取 data/baie_persona.json，其次让 Baie 接口默认人格兜底（此处仅读文件）
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        path = os.path.join(root, "data", "baie_persona.json")
        if not os.path.exists(path):
            return {"ok": False, "error": "persona file not found"}
        try:
            with open(path, "r", encoding="utf-8") as f:
                persona = json.load(f)
        except Exception as e:
            return {"ok": False, "error": f"read persona failed: {e}"}
        # 提取关键字段
        name = persona.get("name")
        traits = persona.get("traits", [])
        style = persona.get("style_keywords", [])
        values = persona.get("values", [])
        return {
            "ok": True,
            "persona": {
                "name": name,
                "traits": traits,
                "style_keywords": style,
                "values": values,
            },
            "text": f"人格: {name}；特质: {','.join(traits)}；风格: {','.join(style)}；价值观: {','.join(values)}"
        }

    def _skill_list_models_dir(self, params: Dict[str, Any]) -> Dict[str, Any]:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        models_dir = os.path.join(root, "models")
        if not os.path.exists(models_dir):
            return {"ok": False, "error": "models dir missing"}
        entries = []
        for name in os.listdir(models_dir):
            entries.append(name)
        return {"ok": True, "models": sorted(entries)}

    # --- 新增：世界数据快照 ---
    def _skill_world_snapshot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            from config import config as cfg
        except Exception as e:
            return {"ok": False, "error": f"import config failed: {e}"}
        phases = cfg.get('simulation_phases', {})
        sim = cfg.get('simulation', {})
        latest = self._find_latest_timeline_file()
        latest_summary = None
        if latest:
            try:
                with open(latest, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                entries = data if isinstance(data, list) else data.get('events') or data.get('entries') or []
                latest_summary = {
                    "file": os.path.basename(latest),
                    "entries": len(entries) if isinstance(entries, list) else 0,
                    "mtime": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(latest)))
                }
            except Exception:
                latest_summary = {"file": os.path.basename(latest), "error": "parse failed"}
        text = []
        text.append(f"阶段终点: INORGANIC={phases.get('INORGANIC_PHASE_END')} / ORGANIC={phases.get('ORGANIC_PHASE_END')} / HUMAN={phases.get('HUMAN_PHASE_END')} / TOTAL={phases.get('TOTAL_SIMULATION_END')}")
        text.append(f"人口设置: 初始={sim.get('num_initial_entities')} / 软上限={sim.get('population_soft_cap')} / 硬上限={sim.get('population_hard_cap')}")
        if latest_summary:
            text.append(f"最新时间线: {latest_summary['file']} (条目={latest_summary['entries']} / 修改时间={latest_summary['mtime']})")
        return {"ok": True, "phases": phases, "simulation": sim, "latest_timeline": latest_summary, "text": "；".join(text)}

    # --- 新增：世界事件队列 ---
    def _skill_list_world_events(self, params: Dict[str, Any]) -> Dict[str, Any]:
        events = self._read_events_queue()
        return {"ok": True, "count": len(events), "events": events}

    def _skill_add_world_event(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get('name') or '未命名事件'
        when = params.get('when') or 'unknown'
        payload = params.get('payload') or {}
        events = self._read_events_queue()
        evt = {"name": name, "when": when, "payload": payload, "ts": time.strftime('%Y-%m-%d %H:%M:%S')}
        events.append(evt)
        self._write_events_queue(events)
        return {"ok": True, "added": evt, "count": len(events), "text": f"已添加事件: {name} @ {when}"}

    def _skill_remove_world_event(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get('name')
        if not name:
            return {"ok": False, "error": "missing name"}
        events = self._read_events_queue()
        new_events = [e for e in events if e.get('name') != name]
        removed = len(events) - len(new_events)
        self._write_events_queue(new_events)
        return {"ok": True, "removed": removed, "count": len(new_events), "text": f"已移除名为 {name} 的事件，共{removed}条"}

    def _skill_clear_world_events(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self._write_events_queue([])
        return {"ok": True, "text": "事件队列已清空"}

    def _skill_peek_world_events_applied(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = self._find_latest_timeline_file()
        if not path:
            return {"ok": False, "error": "no timeline files"}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data if isinstance(data, list) else data.get("events") or data.get("entries") or []
            last = entries[-1] if isinstance(entries, list) and entries else None
            applied = last.get("world_events_applied") if isinstance(last, dict) else None
            applied_list = applied or []
            # 美观排版文本
            header = f"文件: {os.path.basename(path)} | 已执行事件: {len(applied_list)}"
            if not applied_list:
                text = header + "\n(暂无已执行事件)"
            else:
                lines = [header]
                for a in applied_list:
                    if isinstance(a, dict):
                         t = a.get("type") or "-"
                         res = a.get("result") or ""
                         lines.append(f"  • {res}" if res else f"  • 类型={t}")
                    else:
                        lines.append(f"  • {str(a)}")
                text = "\n".join(lines)
            return {"ok": True, "file": os.path.basename(path), "applied": applied_list, "text": text}
        except Exception as e:
            return {"ok": False, "error": f"read timeline failed: {e}"}

    def _skill_peek_world_events_history(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """返回最近N代的已应用事件摘要，支持过滤。
        支持参数：
        - limit/n: 整数，默认10
        - type: 事件类型（path_scale/titan_scale/purge_path/blackout）
        - path/path_name: 路径名称
        - titan/titan_name: 泰坦名称
        - contains: 字符串，匹配 result 文本子串
        """
        path = self._find_latest_timeline_file()
        if not path:
            return {"ok": False, "error": "no timeline files"}
        # 解析参数
        try:
            limit = params.get("limit") if isinstance(params, dict) else None
            if limit is None:
                limit = params.get("n") if isinstance(params, dict) else None
            limit = int(limit) if limit is not None else 10
        except Exception:
            limit = 10
        f_type = (params or {}).get("type")
        f_path = (params or {}).get("path") or (params or {}).get("path_name")
        f_titan = (params or {}).get("titan") or (params or {}).get("titan_name")
        f_contains = (params or {}).get("contains")

        def detect_type_from_result(r: str) -> Optional[str]:
            if not isinstance(r, str):
                return None
            if ("路径" in r) and ("缩放" in r):
                return "path_scale"
            if ("泰坦" in r) and ("缩放" in r):
                return "titan_scale"
            if ("肃清路径" in r):
                return "purge_path"
            if ("暗幕" in r):
                return "blackout"
            return None

        def parse_fields(evt: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(evt or {})
            r = out.get("result") or ""
            try:
                import re
                # 路径缩放：路径 X 缩放 Y
                m = re.search(r"路径\s*([\u4e00-\u9fa5A-Za-z0-9_]+)\s*缩放\s*([0-9\.]+)", r)
                if m:
                    out["path_name"] = m.group(1)
                    out["scale"] = float(m.group(2))
                # 泰坦缩放：泰坦 X 缩放 Y
                m = re.search(r"泰坦\s*([\u4e00-\u9fa5A-Za-z0-9_]+)\s*缩放\s*([0-9\.]+)", r)
                if m:
                    out["titan_name"] = m.group(1)
                    out["scale"] = float(m.group(2))
                # 肃清路径：肃清路径 X 数量 N
                m = re.search(r"肃清路径\s*([\u4e00-\u9fa5A-Za-z0-9_]+)\s*数量\s*(\d+)", r)
                if m:
                    out["path_name"] = m.group(1)
                    out["culled_count"] = int(m.group(2))
                # 暗幕：全局暗幕 缩放 Y
                m = re.search(r"暗幕\s*.*缩放\s*([0-9\.]+)", r)
                if m:
                    out["scale"] = float(m.group(1))
            except Exception:
                pass
            if out.get("type") is None:
                out["type"] = detect_type_from_result(r)
            return out

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data if isinstance(data, list) else data.get("events") or data.get("entries") or []
            if not isinstance(entries, list):
                return {"ok": False, "error": "invalid timeline format"}
            recent = entries[-limit:] if entries else []
            out_entries = []
            for e in recent:
                if not isinstance(e, dict):
                    continue
                applied = e.get("world_events_applied") or []
                if not applied:
                    continue
                parsed = [parse_fields(a) for a in applied if isinstance(a, dict)]
                # 过滤
                filtered = []
                for a in parsed:
                    if f_contains and (f_contains not in (a.get("result") or "")):
                        continue
                    if f_type and (a.get("type") != f_type):
                        continue
                    if f_path and (a.get("path_name") != f_path):
                        continue
                    if f_titan and (a.get("titan_name") != f_titan):
                        continue
                    filtered.append(a)
                if not filtered:
                    continue
                out_entries.append({
                    "generation": e.get("generation"),
                    "cycle_index": e.get("cycle_index") or e.get("aeonic_cycle_idx"),
                    "applied": filtered
                })
            # 美观排版文本
            header = f"文件: {os.path.basename(path)} | 匹配世代: {len(out_entries)}"
            if not out_entries:
                text = header + "\n(近代无匹配的已执行事件)"
            else:
                lines = [header]
                for e in out_entries:
                    gen = e.get("generation")
                    cyc = e.get("cycle_index")
                    lines.append(f"- 第{gen}代 (周期 {cyc if cyc is not None else '-'})")
                    for a in e.get("applied", []):
                        t = a.get("type") or "-"
                        details = []
                        pn = a.get("path_name")
                        tn = a.get("titan_name")
                        if pn:
                            details.append(f"路径={pn}")
                        if tn:
                            details.append(f"泰坦={tn}")
                        if "scale" in a:
                            details.append(f"缩放={a.get('scale')}")
                        if "culled_count" in a:
                            details.append(f"数量={a.get('culled_count')}")
                        det = "  ".join(details)
                        res = a.get("result") or ""
                        lines.append(f"  • {det}" if det else f"  • {res or '事件'}")
                        if res:
                            lines.append(f"    结果: {res}")
                text = "\n".join(lines)
            return {"ok": True, "file": os.path.basename(path), "count": len(out_entries), "entries": out_entries, "text": text}
        except Exception as e:
            return {"ok": False, "error": f"read timeline failed: {e}"}

    # --- 新增：白厄状态（含人际关系） ---
    def _skill_get_baie_status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        persona_path = os.path.join(root, "data", "baie_persona.json")
        rel_path = os.path.join(root, "data", "opharos_characters_sample.json")
        persona = {}
        relations: List[Dict[str, Any]] = []
        try:
            if os.path.exists(persona_path):
                with open(persona_path, 'r', encoding='utf-8') as f:
                    persona = json.load(f)
        except Exception:
            persona = {}
        try:
            if os.path.exists(rel_path):
                with open(rel_path, 'r', encoding='utf-8') as f:
                    rel_data = json.load(f)
                chars = rel_data.get('characters', [])
                for ch in chars:
                    if ch.get('name') == '白厄':
                        relations = ch.get('relations', [])
                        break
        except Exception:
            relations = []
        # 最新时间线条目数作为“活动指示器”
        latest = self._find_latest_timeline_file()
        tl_entries = 0
        if latest:
            try:
                with open(latest, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                entries = data if isinstance(data, list) else data.get('events') or data.get('entries') or []
                tl_entries = len(entries) if isinstance(entries, list) else 0
            except Exception:
                tl_entries = 0
        text = []
        text.append(f"名字: {persona.get('name', '白厄')} / 条目示例: {len(persona.get('dialogue_examples', []))}")
        traits = persona.get('traits') or []
        if traits:
            text.append(f"特质: {','.join(traits)}")
        if relations:
            rel_desc = "; ".join([f"{r.get('to')}:{r.get('type')}({r.get('weight')})" for r in relations])
            text.append(f"人际关系: {rel_desc}")
        text.append(f"最新时间线记录数: {tl_entries}")
        return {"ok": True, "persona": persona, "relations": relations, "timeline_entries": tl_entries, "text": "；".join(text)}