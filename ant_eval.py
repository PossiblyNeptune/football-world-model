import sys, json, glob, os, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import eval_in_sim as ev, train_world_model as twm
import offline_vs_control as ov
torch.set_num_threads(2)
FILES = sorted(glob.glob('data/test_ant_sticky/ep_*.npz')) + sorted(glob.glob('data/test_ant_holdlong/ep_*.npz'))
CTX, H = ov.CTX, ov.H

def analyse_ant(run):
    model, nrm, cfg, _ = ev.load_run(run, 'ant', 'cpu'); model.eval()
    S, A = ov.windows(FILES, True)
    s = (torch.tensor(S) - nrm.t['s_mean']) / nrm.t['s_std']
    class W:
        def __init__(self, m): self.m, self.K = m, m.K
        def __call__(self, name, st, a): return self.m('ant', st, a)
    preds = []
    with torch.no_grad():
        for i in range(0, len(S), 256):
            preds.append(twm.rollout(W(model), '_', nrm, s[i:i + 256, :CTX], torch.tensor(A[i:i + 256]), H))
    p = (torch.cat(preds) * nrm.t['s_std'] + nrm.t['s_mean']).numpy()
    b0, bT, bP = ov.ball_xy(S[:, CTX - 1], True), ov.ball_xy(S[:, -1], True), ov.ball_xy(p[:, -1], True)
    r0, rT, rP = np.hypot(*b0.T), np.hypot(*bT.T), np.hypot(*bP.T)
    near = r0 < 4
    dt, dp = rT - r0, rP - r0
    big = np.abs(dt) > 1
    return dict(n=len(S), pos_err=float(np.linalg.norm(bT - bP, axis=1).mean()), nochange_pos_err=float(np.linalg.norm(bT - b0, axis=1).mean()),
                pos_err_near=float(np.linalg.norm(bT - bP, axis=1)[near].mean()), nochange_near=float(np.linalg.norm(bT - b0, axis=1)[near].mean()),
                range_change_corr=float(np.corrcoef(dt, dp)[0, 1]), sign_agree=float((np.sign(dt[big]) == np.sign(dp[big])).mean()))

if __name__ == '__main__':
    rows = []
    for run in sorted(glob.glob('runs_ant/*')):
        if not os.path.exists(run + '/metrics.json'): continue
        name = os.path.basename(run); arm = 'joint' if name.startswith('joint') else 'ant_only'
        n = int(name.split('_n')[1].split('_')[0]); s = int(name.rsplit('_s', 1)[1])
        r = dict(run=name, arm=arm, n_ant=n, seed=s); r.update(analyse_ant(run)); rows.append(r)
        print(r, flush=True)
    json.dump(rows, open('ant_results.json', 'w'), indent=1)
