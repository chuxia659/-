import argparse
import json
import os
from typing import List, Dict

import torch
import torch.nn as nn

# 轻量字符级RNN语言模型，加入验证集与早停

class CharRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, gru_dropout: float = 0.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=gru_dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        x = self.embed(x)
        out, h = self.gru(x, h)
        logits = self.fc(out)
        return logits, h


def build_corpus(jsonl_path: str) -> List[str]:
    lines: List[str] = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for ln in f:
            try:
                obj = json.loads(ln)
                sys = obj.get('system', '')
                asst = obj.get('assistant', '')
                if sys:
                    lines.append(sys)
                if asst:
                    lines.append(asst)
            except Exception:
                pass
    text = "\n".join(lines)
    return [text]


def build_vocab(texts: List[str]) -> Dict[str, int]:
    charset = set()
    for t in texts:
        charset.update(list(t))
    specials = ['<PAD>', '<BOS>', '<EOS>']
    vocab_list = specials + sorted(list(charset))
    return {ch: i for i, ch in enumerate(vocab_list)}


def encode(text: str, stoi: Dict[str, int]) -> List[int]:
    bos = stoi['<BOS>']
    eos = stoi['<EOS>']
    ids = [stoi.get(ch, stoi['<PAD>']) for ch in text]
    return [bos] + ids + [eos]


def batches(data_ids: List[int], seq_len: int, batch_size: int):
    idx = 0
    n = len(data_ids)
    while idx + seq_len + 1 < n:
        X, Y = [], []
        for _ in range(batch_size):
            if idx + seq_len + 1 >= n:
                break
            X.append(data_ids[idx:idx+seq_len])
            Y.append(data_ids[idx+1:idx+seq_len+1])
            idx += seq_len
        if X:
            yield torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)
        else:
            break


def train(args):
    texts = build_corpus(args.data)
    stoi = build_vocab(texts)
    itos = {i: ch for ch, i in stoi.items()}
    encoded: List[int] = []
    for t in texts:
        encoded.extend(encode(t, stoi))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CharRNN(vocab_size=len(stoi), embed_dim=args.embed_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, gru_dropout=args.gru_dropout).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    seq_len = args.seq_len
    batch_size = args.batch_size

    # 训练/验证切分
    total_len = len(encoded)
    min_train = seq_len * batch_size * 2
    val_size = int(total_len * args.val_split)
    val_size = max(val_size, seq_len * 2)
    val_size = min(val_size, max(0, total_len - min_train))
    train_ids = encoded[:-val_size] if val_size > 0 else encoded
    val_ids = encoded[-val_size:] if val_size > 0 else []

    best_val = float('inf')
    best_state = None
    patience = 0

    for epoch in range(1, args.epochs + 1):
        # 训练
        model.train()
        total_loss, steps = 0.0, 0
        for X, Y in batches(train_ids, seq_len=seq_len, batch_size=batch_size):
            X, Y = X.to(device), Y.to(device)
            logits, _ = model(X)
            loss = loss_fn(logits.view(-1, logits.size(-1)), Y.view(-1))
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total_loss += loss.item()
            steps += 1
        train_avg = total_loss / max(1, steps)

        # 验证
        model.eval()
        val_total, vsteps = 0.0, 0
        if val_ids:
            with torch.no_grad():
                for VX, VY in batches(val_ids, seq_len=seq_len, batch_size=batch_size):
                    VX, VY = VX.to(device), VY.to(device)
                    vlogits, _ = model(VX)
                    vloss = loss_fn(vlogits.view(-1, vlogits.size(-1)), VY.view(-1))
                    val_total += vloss.item()
                    vsteps += 1
        val_avg = val_total / max(1, vsteps)
        print(f"epoch={epoch}/{args.epochs} train={train_avg:.4f} val={val_avg:.4f}")

        # 早停与保存最佳（仅在存在验证批次时启用）
        if vsteps > 0:
            if val_avg < best_val - 1e-4:
                best_val = val_avg
                patience = 0
                best_state = {'model': model.state_dict(), 'stoi': stoi, 'itos': itos}
            else:
                patience += 1
                if patience > args.early_stop_patience:
                    print(f"early stop at epoch {epoch} (best val={best_val:.4f})")
                    break
        else:
            # 无验证集时，记录当前模型为最新最佳，不触发早停
            best_val = train_avg
            best_state = {'model': model.state_dict(), 'stoi': stoi, 'itos': itos}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if best_state is None:
        best_state = {'model': model.state_dict(), 'stoi': stoi, 'itos': itos}
    torch.save(best_state, args.out)
    print(f"saved best: {args.out} (val={best_val:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, default='data/baie_corpus.jsonl')
    ap.add_argument('--out', type=str, default='models/baie-char-rnn.pth')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seq_len', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--val_split', type=float, default=0.1)
    ap.add_argument('--early_stop_patience', type=int, default=3)
    # 新增模型结构与正则化参数
    ap.add_argument('--embed_dim', type=int, default=128)
    ap.add_argument('--hidden_dim', type=int, default=256)
    ap.add_argument('--num_layers', type=int, default=2)
    ap.add_argument('--gru_dropout', type=float, default=0.0)
    ap.add_argument('--weight_decay', type=float, default=0.0)
    args = ap.parse_args()
    train(args)

if __name__ == '__main__':
    main()