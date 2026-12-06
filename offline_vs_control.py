import sys, json, glob, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import eval_in_sim as ev, train_world_model as twm
torch.set_num_threads(2)
CTX, H, REP = 8, 10, 8
SETS = {k: sorted(glob.glob(f'data/test_{k}/ep_*.npz')) for k in ['mix', 'holdlong', 'aim2']}

def windows(files, polar):
    S, A = [], []
    for f in files:
        d = np.load(f); r = twm.shaped_reward(d['stats'])
        st = twm.to_polar(d['states']) if polar else d['states']
        for s, a, _ in twm.decimate(st, d['actions'][:, 0], r, REP):
            for t in range(0, len(s) - (CTX + H), 3):
                S.append(s[t:t + CTX + H]); A.append(a[t:t + CTX + H - 1])
    return np.stack(S).astype(np.float32), np.stack(A).astype(np.float32)

class Wrap:
    def __init__(s, m): s.m, s.K = m, m.K
    def __call__(s, name, st, a): return s.m('boxhead', st, a)

def ball_xy(x, polar):  # x (...,S) raw features -> ball (x,y) egocentric
    return np.stack([x[..., 0] * x[..., 1], x[..., 0] * x[..., 2]], -1) if polar else x[..., 0:2]

def analyse(run):
    model, nrm, cfg, _ = ev.load_run(run, 'boxhead', 'cpu'); model.eval(); polar = bool(cfg.get('polar', False))
    out = {}
    for name, files in SETS.items():
        S, A = windows(files, polar)
        s = (torch.tensor(S) - nrm.t['s_mean']) / nrm.t['s_std']
        preds = []
        with torch.no_grad():
            for i in range(0, len(S), 256):
                preds.append(twm.rollout(Wrap(model), '_', nrm, s[i:i + 256, :CTX], torch.tensor(A[i:i + 256]), H))
        p = (torch.cat(preds) * nrm.t['s_std'] + nrm.t['s_mean']).numpy()
        b0 = ball_xy(S[:, CTX - 1], polar); bT = ball_xy(S[:, -1], polar); bP = ball_xy(p[:, -1], polar)
        r0, rT, rP = np.hypot(*b0.T), np.hypot(*bT.T), np.hypot(*bP.T)
        out[name] = dict(
            n=len(S), pos_err=np.linalg.norm(bT - bP, axis=1), range_err=np.abs(rT - rP),
            near=r0 < 4, far=r0 > 8, d_true=rT - r0, d_pred=rP - r0)
    return out

def summarise(o):
    row = {}
    for name, d in o.items():
        row[f'{name}_pos_err'] = float(d['pos_err'].mean())
        row[f'{name}_pos_err_near'] = float(d['pos_err'][d['near']].mean()) if d['near'].sum() > 20 else np.nan
        big = np.abs(d['d_true']) > 1.0
        row[f'{name}_range_sign_agree'] = float((np.sign(d['d_true'][big]) == np.sign(d['d_pred'][big])).mean())
    allpos = np.concatenate([o[k]['pos_err'] for k in o]); row['all_pos_err'] = float(allpos.mean())
    nearp = np.concatenate([o[k]['pos_err'][o[k]['near']] for k in o]); row['all_pos_err_near'] = float(nearp.mean())
    dt = np.concatenate([o[k]['d_true'] for k in o]); dp = np.concatenate([o[k]['d_pred'] for k in o])
    big = np.abs(dt) > 1.0
    row['all_range_sign_agree'] = float((np.sign(dt[big]) == np.sign(dp[big])).mean())
    row['all_range_change_corr'] = float(np.corrcoef(dt, dp)[0, 1])
    return row

if __name__ == '__main__':
    import os
    rows = []
    for d, evd, tag in [('runs', 'results', 'mix_nonpolar'), ('runs_polar', 'results_polar', 'mix_polar'), ('runs_hold', 'results_hold', 'holdlong'),
                        ('runs_mh', 'results_mh', 'mix+holdlong'), ('runs_a2', 'results_a2', 'mix+holdlong+aim2')]:
        for s in range(5):
            run = f'{d}/bh_r8_s{s}'; evf = f'{evd}/eval_s{s}.json'
            if not (os.path.exists(run + '/ckpt.pt') and os.path.exists(evf)): continue
            dg = json.load(open(run + '/diagnose.json')); met = json.load(open(run + '/metrics.json'))['boxhead']['val']
            res = json.load(open(evf))['results']['mpc_head']['summary_mean_std']
            row = dict(config=tag, seed=s, run=run, diag_mean_abs=float(np.mean([v['abs_err'] for v in dg.values()])),
                       diag_forward_err=float(np.mean([dg['standstill/forward']['abs_err'], dg['moving/forward']['abs_err']])),
                       own_val_h10=met['model_h10'], own_val_h1=met['model_h1'],
                       ret=res['shaped_return'][0], progress=res['ball_progress_m'][0], closest=res['min_agent_ball_dist'][0])
            row.update(summarise(analyse(run))); rows.append(row); print(tag, s, round(row['all_pos_err'], 2), flush=True)
    json.dump(rows, open('offline_vs_control.json', 'w'), indent=1, default=float)
    print('DONE')
