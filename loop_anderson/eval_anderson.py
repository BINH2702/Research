"""Evaluate vanilla loop iteration vs Anderson acceleration at inference."""
import os, json, torch
from train import LoopedTransformer, make_batch, SEQ

torch.manual_seed(1)
torch.set_num_threads(4)

OUT = os.path.dirname(os.path.abspath(__file__))
MAX_IT = 16
M = 3          # Anderson window
BETA = 1.0     # mixing parameter
REG = 1e-8

def flat(h):
    return h.reshape(h.shape[0], -1)

@torch.no_grad()
def run_vanilla(model, toks):
    e = model.embed(toks)
    h = torch.zeros_like(e)
    states, residuals = [], []
    for _ in range(MAX_IT):
        h_new = model.step(h, e)
        residuals.append((flat(h_new) - flat(h)).norm(dim=1) / (flat(h_new).norm(dim=1) + 1e-8))
        h = h_new
        states.append(model.readout(h).argmax(-1))
    return states, residuals

@torch.no_grad()
def run_anderson(model, toks):
    """Anderson acceleration of h_{k+1} = f(h_k), per-sample least squares."""
    e = model.embed(toks)
    B = toks.shape[0]
    h = torch.zeros(B, SEQ * model.d)
    hist_g, hist_r = [], []   # g = f(h) flattened, r = g - h
    states, residuals = [], []
    for k in range(MAX_IT):
        g = flat(model.step(h.reshape(B, SEQ, model.d), e))
        r = g - h
        residuals.append(r.norm(dim=1) / (g.norm(dim=1) + 1e-8))
        hist_g.append(g); hist_r.append(r)
        if len(hist_g) > M + 1:
            hist_g.pop(0); hist_r.pop(0)
        m_k = len(hist_g) - 1
        if m_k == 0:
            h = g
        else:
            # minimize || r_k + sum_i gamma_i (r_{k-m+i} - r_k) || per sample
            R = torch.stack([hist_r[i] - hist_r[-1] for i in range(m_k)], dim=2)  # B x D x m
            rhs = -hist_r[-1].unsqueeze(2)                                        # B x D x 1
            A = R.transpose(1, 2) @ R
            scale = A.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True).clamp(min=1e-20)
            A = A + (REG * scale).unsqueeze(2) * torch.eye(m_k).unsqueeze(0)
            gamma = torch.linalg.pinv(A) @ (R.transpose(1, 2) @ rhs)              # B x m x 1
            G = torch.stack([hist_g[i] - hist_g[-1] for i in range(m_k)], dim=2)
            h_acc = hist_g[-1].unsqueeze(2) + G @ gamma
            if BETA != 1.0:
                X = torch.stack([(hist_g[i] - hist_r[i]) - (hist_g[-1] - hist_r[-1]) for i in range(m_k)], dim=2)
                x_acc = (hist_g[-1] - hist_r[-1]).unsqueeze(2) + X @ gamma
                h = (BETA * h_acc + (1 - BETA) * x_acc).squeeze(2)
            else:
                h = h_acc.squeeze(2)
        states.append(model.readout(h.reshape(B, SEQ, model.d)).argmax(-1))
    return states, residuals

def main():
    model = LoopedTransformer()
    model.load_state_dict(torch.load(os.path.join(OUT, "model.pt")))
    model.eval()
    B_TOTAL, B = 2048, 256
    acc_v = torch.zeros(MAX_IT); acc_a = torch.zeros(MAX_IT)
    res_v = torch.zeros(MAX_IT); res_a = torch.zeros(MAX_IT)
    n = 0
    for _ in range(B_TOTAL // B):
        toks, y = make_batch(B)
        sv, rv = run_vanilla(model, toks)
        sa, ra = run_anderson(model, toks)
        for k in range(MAX_IT):
            acc_v[k] += (sv[k] == y).float().sum()
            acc_a[k] += (sa[k] == y).float().sum()
            res_v[k] += rv[k].sum()
            res_a[k] += ra[k].sum()
        n += B
    result = {
        "n": n,
        "acc_vanilla": [round(float(a / n), 4) for a in acc_v],
        "acc_anderson": [round(float(a / n), 4) for a in acc_a],
        "residual_vanilla": [round(float(r / n), 5) for r in res_v],
        "residual_anderson": [round(float(r / n), 5) for r in res_a],
    }
    print(json.dumps(result, indent=1))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(result, f, indent=1)

if __name__ == "__main__":
    main()
