"""Proof-of-concept: Anderson acceleration of looped-transformer inference.

Task: graph reachability. Random directed graph on N nodes given as edge tokens,
query (s, t): is t reachable from s? A looped transformer block iterates on a
latent state (input injection each step, Geiping-style). Reachability converges
after <= diameter propagation steps, so the loop has a genuine fixed point.

Train with randomized loop counts (truncated backprop through the last K loops),
then at inference compare:
  - vanilla iteration: h_{k+1} = f(h_k)
  - Anderson acceleration (window m=3) on the same map f
measuring accuracy and latent residual at each iteration budget.
"""
import math, time, json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "cpu"
torch.set_num_threads(4)

# ---------------- data ----------------
N_NODES = 16
N_EDGES = 18
SEQ = 2 + 2 * N_EDGES + 2          # [CLS] [QUERY s t] edges as (u,v) pairs
VOCAB = N_NODES + 3                 # nodes + CLS + SEP + PAD
CLS, SEP = N_NODES, N_NODES + 1

def make_batch(B):
    toks = torch.full((B, SEQ), SEP, dtype=torch.long)
    labels = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        u = torch.randint(0, N_NODES, (N_EDGES,))
        v = torch.randint(0, N_NODES, (N_EDGES,))
        adj = torch.zeros(N_NODES, N_NODES, dtype=torch.bool)
        adj[u, v] = True
        # reachability closure
        reach = adj.clone()
        for _ in range(N_NODES):
            reach = reach | (reach.float() @ reach.float() > 0)
        # balance labels: half the batch aims for a positive pair
        want_pos = (b % 2 == 0)
        pairs = reach if want_pos else ~reach
        idx = pairs.nonzero()
        if len(idx) == 0:
            idx = (~pairs).nonzero()
        s, t = idx[torch.randint(0, len(idx), (1,))][0]
        labels[b] = int(reach[s, t])
        toks[b, 0] = CLS
        toks[b, 1], toks[b, 2] = s, t
        toks[b, 3::2][:N_EDGES] = u
        toks[b, 4::2][:N_EDGES] = v
    return toks, labels

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        a, _ = self.att(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + a
        return x + self.mlp(self.ln2(x))

class LoopedTransformer(nn.Module):
    """Prelude embed -> looped core (input injection) -> coda head."""
    def __init__(self, d=96, h=4):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Parameter(0.02 * torch.randn(1, SEQ, d))
        self.inj = nn.Linear(d, d)
        self.core = nn.Sequential(Block(d, h), Block(d, h))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2)
        self.d = d
    def embed(self, toks):
        return self.emb(toks) + self.pos
    def step(self, hidden, e):
        return self.core(hidden + self.inj(e))
    def readout(self, hidden):
        return self.head(self.ln_f(hidden[:, 0]))
    def forward(self, toks, n_loops, bptt=4):
        e = self.embed(toks)
        h = torch.zeros_like(e)
        with torch.no_grad():
            for _ in range(max(0, n_loops - bptt)):
                h = self.step(h, e)
        for _ in range(min(n_loops, bptt)):
            h = self.step(h, e)
        return self.readout(h)

# ---------------- train ----------------
def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    model = LoopedTransformer().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    steps, B = 6000, 96
    t0 = time.time()
    for it in range(steps):
        toks, y = make_batch(B)
        n_loops = int(torch.randint(1, 17, (1,)))
        logits = model(toks, n_loops)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 200 == 0:
            acc = (logits.argmax(-1) == y).float().mean().item()
            print(f"step {it} loops {n_loops} loss {loss.item():.4f} acc {acc:.3f} "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"done in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
