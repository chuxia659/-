from skills.registry import SkillRegistry

if __name__ == "__main__":
    sr = SkillRegistry()
    res = sr.call("peek_world_events_history", {"limit": 8})
    print(res.get("text") or res)