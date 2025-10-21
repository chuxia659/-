import os
import json
import argparse
from typing import Dict, Any

# 说明：将人格档案与配置中的示例对白整理为JSONL训练语料
# 输出文件：data/baie_corpus.jsonl

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TIEMU_ROOT = os.path.dirname(REPO_ROOT)
DATA_DIR = os.path.join(TIEMU_ROOT, 'data')
CONFIG_PATH = os.path.join(TIEMU_ROOT, 'config.py')
PERSONA_PATH = os.path.join(DATA_DIR, 'baie_persona.json')
OUTPUT_PATH = os.path.join(DATA_DIR, 'baie_corpus.jsonl')


def load_config_dict() -> Dict[str, Any]:
    # 简易解析：执行config.py并取config变量
    ns: Dict[str, Any] = {}
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        code = f.read()
    exec(code, ns)
    return ns.get('config', {})


def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUTPUT_PATH, help='输出JSONL路径')
    args = ap.parse_args()

    cfg = load_config_dict()
    sim = cfg.get('simulation', {})
    llm = cfg.get('llm', {})

    persona: Dict[str, Any] = {
        'traits': [], 'style_keywords': [], 'values': [], 'dialogue_examples': []
    }
    if os.path.exists(PERSONA_PATH):
        try:
            with open(PERSONA_PATH, 'r', encoding='utf-8') as f:
                persona = json.load(f)
        except Exception:
            pass

    meta_lines = sim.get('meta_dialog_lines', []) or []
    examples = persona.get('dialogue_examples', []) or []

    ensure_dir(args.out)
    n = 0
    with open(args.out, 'w', encoding='utf-8') as out:
        # 任务1：对白重写任务（输入为机械摘要，输出为自然对白）
        if meta_lines:
            item = {
                'system': '你是“白厄”，以中文短句输出，克制、冷峻，具典仪感。',
                'user': '\n'.join(meta_lines),
                'assistant': '\n'.join(meta_lines[:8])
            }
            out.write(json.dumps(item, ensure_ascii=False) + '\n')
            n += 1
        # 任务2：风格引导任务（输入风格关键词，输出示例对白）
        if examples:
            for ex in examples[:20]:
                item = {
                    'system': '你是“白厄”，以中文短句输出，克制、冷峻，具典仪感。',
                    'user': '请用白厄的口吻输出一行对白，保留停顿与留白。',
                    'assistant': ex
                }
                out.write(json.dumps(item, ensure_ascii=False) + '\n')
                n += 1
    print(f'已生成语料: {args.out} ({n}条)')


if __name__ == '__main__':
    main()