import os
import argparse
from typing import Dict, Any, List

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 说明：加载微调后的HF模型，生成“白厄”对白样例。

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TIEMU_ROOT = os.path.dirname(REPO_ROOT)


def build_prompt(phase: str, lines: List[str]) -> str:
    sys = (
        "你是‘白厄’，一位冷峻、克制、审视世界的存在。"
        "以中文输出，保持短句与留白，适度反问与隐喻；"
        "围绕图论意象与熵收束进行表述。"
    )
    user = f"阶段={phase}\n重写以下摘要为自然对白：\n" + "\n".join(lines)
    return f"[系统]\n{sys}\n[用户]\n{user}\n[白厄]\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='HF微调模型目录或Hub路径')
    ap.add_argument('--phase', default='cycle_start')
    ap.add_argument('--lines', nargs='*', default=[
        '图感知已载入。熵=0.99，主导思潮=毁灭。',
        '生态多样性(H\')=0.399；停滞=0/10。'
    ])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, device_map='auto')

    prompt = build_prompt(args.phase, args.lines)
    inputs = tok(prompt, return_tensors='pt')
    device = next(mdl.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = mdl.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.15,
        eos_token_id=tok.eos_token_id
    )
    text = tok.decode(outputs[0], skip_special_tokens=True)
    print('\n=== 生成结果 ===')
    print(text)


if __name__ == '__main__':
    main()