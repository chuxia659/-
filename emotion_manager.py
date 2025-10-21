import numpy as np
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

# 轻量图神经网络：两层消息传递 + 读出归一化权重
if TORCH_AVAILABLE:
    class EmotionGNN(nn.Module):
        def __init__(self, num_emotions: int, in_dim: int = 4, hidden_dim: int = 16, out_dim: int = 1):
            super().__init__()
            self.fc0 = nn.Linear(in_dim, hidden_dim)
            self.fc1 = nn.Linear(hidden_dim, 8)
            self.fc_out = nn.Linear(8, out_dim)

        def forward(self, X: torch.Tensor, A_hat: torch.Tensor):
            # X: [N, in_dim], A_hat: [N, N] (已归一化邻接)
            H0 = torch.relu(A_hat @ self.fc0(X))
            H1 = torch.relu(A_hat @ self.fc1(H0))
            y = self.fc_out(H1).squeeze(-1)  # [N]
            weights = torch.softmax(y, dim=0)
            return weights
else:
    class EmotionGNN:
        def __init__(self, *args, **kwargs):
            pass

class EmotionManager:
    def __init__(self, config):
        eg = config.get('emotion_graph', {})
        self.emotion_names = eg.get('emotion_names', [
            '悲伤','愤怒','不信','决意','恐惧','希望','冷漠','怀念'
        ])
        self.color_map = eg.get('emotion_color_map', {
            '悲伤': (70,130,180),       # steel blue
            '愤怒': (220,20,60),        # crimson
            '不信': (128,0,128),        # purple
            '决意': (255,140,0),        # dark orange
            '恐惧': (0,0,128),          # navy
            '希望': (60,179,113),       # medium sea green
            '冷漠': (112,128,144),      # slate gray
            '怀念': (218,165,32),       # goldenrod
        })
        A = np.array(eg.get('emotion_adjacency', self._default_adj()), dtype=np.float32)
        # 邻接 (含自环)，做对称归一化 A_hat = D^{-1/2} A D^{-1/2}
        A = A + np.eye(A.shape[0], dtype=np.float32)
        D = np.sum(A, axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D, 1e-6)))
        A_hat_np = D_inv_sqrt @ A @ D_inv_sqrt
        self.A_hat = torch.from_numpy(A_hat_np) if TORCH_AVAILABLE else A_hat_np

        self._use_numpy_backend = not TORCH_AVAILABLE
        if TORCH_AVAILABLE:
            self.gnn = EmotionGNN(num_emotions=len(self.emotion_names))
        else:
            self.gnn = None
        self.last_weights = None
        self._signals = np.zeros((len(self.emotion_names), 4), dtype=np.float32)

        self.blend_top_k = eg.get('blend_top_k', 2)
        self.composite_threshold = eg.get('composite_threshold', 0.18)

    def _default_adj(self):
        names = ['悲伤','愤怒','不信','决意','恐惧','希望','冷漠','怀念']
        idx = {n:i for i,n in enumerate(names)}
        A = np.zeros((len(names), len(names)), dtype=np.float32)
        def link(a,b,w):
            A[idx[a], idx[b]] = w
            A[idx[b], idx[a]] = w
        link('悲伤','怀念',0.8)
        link('悲伤','不信',0.4)
        link('愤怒','恐惧',0.3)
        link('愤怒','决意',0.5)
        link('希望','决意',0.6)
        link('希望','怀念',0.2)
        link('冷漠','悲伤',0.25)
        link('冷漠','不信',0.3)
        link('不信','恐惧',0.35)
        return A.tolist()

    def update_signals(self, reincarnator, culled_count: int, destruction_score: float, seeds_collected: int, cycle_number: int):
        sad = np.tanh(0.15 * culled_count + 0.35 * getattr(reincarnator, 'emotional_anomaly', 0.0))
        anger = np.tanh(0.02 * destruction_score + 0.25 * getattr(reincarnator, 'self_awareness_level', 0.0))
        disbelief = np.tanh(0.3 * getattr(reincarnator, 'self_awareness_level', 0.0) + 0.05 * cycle_number)
        resolve = np.tanh(0.2 * getattr(reincarnator, 'ai_experience', 0) + 0.1 * seeds_collected + 0.2 * getattr(reincarnator, 'self_awareness_level', 0.0))
        fear = np.tanh(0.05 * culled_count + 0.1 * max(0.0, 1.0 - resolve))
        hope = np.tanh(0.12 * seeds_collected + 0.08 * (destruction_score > 0))
        apathy = np.tanh(0.08 * cycle_number + 0.05 * (culled_count > 0))
        nostalgia = np.tanh(0.25 * getattr(reincarnator, 'emotional_anomaly', 0.0) + 0.1 * culled_count)

        feats = {
            '悲伤':      [sad, culled_count/50.0, getattr(reincarnator,'emotional_anomaly',0.0)/5.0, 0.0],
            '愤怒':      [anger, destruction_score/200.0, getattr(reincarnator,'self_awareness_level',0.0)/2.0, 0.0],
            '不信':      [disbelief, cycle_number/50.0, getattr(reincarnator,'self_awareness_level',0.0)/2.0, 0.0],
            '决意':      [resolve, getattr(reincarnator,'ai_experience',0)/50.0, seeds_collected/20.0, 0.0],
            '恐惧':      [fear, culled_count/50.0, 1.0-resolve, 0.0],
            '希望':      [hope, seeds_collected/20.0, destruction_score>0, 0.0],
            '冷漠':      [apathy, cycle_number/50.0, culled_count>0, 0.0],
            '怀念':      [nostalgia, getattr(reincarnator,'emotional_anomaly',0.0)/5.0, culled_count/50.0, 0.0],
        }
        mat = np.zeros_like(self._signals)
        for i,name in enumerate(self.emotion_names):
            mat[i] = np.array(feats.get(name,[0,0,0,0]), dtype=np.float32)
        self._signals = mat

    def compute_weights(self):
        if not self._use_numpy_backend:
            X = torch.from_numpy(self._signals)
            weights = self.gnn(X, self.A_hat).detach().cpu().numpy()  # [N]
        else:
            s = self._signals.mean(axis=1)  # [N]
            p = self.A_hat.dot(s)  # [N]
            ex = np.exp(p - np.max(p))
            weights = ex / (np.sum(ex) + 1e-8)
        self.last_weights = weights if self.last_weights is None else self.last_weights
        return {name: float(weights[i]) for i,name in enumerate(self.emotion_names)}

    def get_composite_output(self, weights: dict):
        items = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
        blend = [kv for kv in items if kv[1] >= self.composite_threshold][:self.blend_top_k]
        if not blend:
            blend = items[:1]
        label = ' + '.join([b[0] for b in blend])
        color = self._blend_colors({b[0]: b[1] for b in blend})
        return label, color

    def _blend_colors(self, part: dict):
        total_w = sum(part.values()) or 1e-6
        r=g=b=0.0
        for name,w in part.items():
            cr,cg,cb = self.color_map.get(name,(255,255,255))
            r += cr * w
            g += cg * w
            b += cb * w
        r = int(np.clip(r/total_w,0,255)); g = int(np.clip(g/total_w,0,255)); b = int(np.clip(b/total_w,0,255))
        return (r,g,b)