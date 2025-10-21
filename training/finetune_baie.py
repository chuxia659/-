import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, Any

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType

# 说明：使用LoRA对中文对话模型进行轻量微调。数据格式为JSONL，每行包含system/user/assistant。
# 默认输入：data/baie_corpus.jsonl
# 输出：models/baie-lora（LoRA权重）

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TIEMU_ROOT = os.path.dirname(REPO_ROOT)
DATA_DIR = os.path.join(TIEMU_ROOT, 'data')
DEFAULT_DATA = os.path.join(DATA_DIR, 'baie_corpus.jsonl')
OUT_DIR = os.path.join(TIEMU_ROOT, 'models', 'baie-lora')


def build_prompt(item: Dict[str, Any]) -> str:
    system = item.get('system', '')
    user = item.get('user', '')
    assistant = item.get('assistant', '')
    prompt = f"[系统]\n{system}\n[用户]\n{user}\n[白厄]\n"
    return prompt, assistant


def tokenize_fn(example, tokenizer):
    prompt, answer = build_prompt(example)
    text = prompt + answer
    tokenized = tokenizer(text, truncation=True, max_length=1024)
    # 仅让loss作用于回答部分
    prompt_ids = tokenizer(prompt, truncation=True, max_length=1024)['input_ids']
    labels = tokenized['input_ids'].copy()
    for i in range(len(prompt_ids)):
        labels[i] = -100
    tokenized['labels'] = labels
    return tokenized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_model', default='Qwen/Qwen2-0.5B-Instruct', help='基础模型（HF Hub路径或本地）')
    ap.add_argument('--data', default=DEFAULT_DATA, help='JSONL数据路径')
    ap.add_argument('--out', default=OUT_DIR, help='LoRA输出目录')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, trust_remote_code=True)

    # LoRA配置（对注意力层与MLP进行轻量适配）
    lconf = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj']
    )
    model = get_peft_model(model, lconf)

    ds = load_dataset('json', data_files=args.data, split='train')
    ds = ds.map(lambda x: tokenize_fn(x, tokenizer), batched=False)

    # 训练配置（小批量，多次迭代）
    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        optim='adamw_torch',
        lr_scheduler_type='cosine',
        warmup_ratio=0.05
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        tokenizer=tokenizer
    )
    trainer.train()

    # 保存LoRA权重
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f'LoRA已保存至: {args.out}')


if __name__ == '__main__':
    main()