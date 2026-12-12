"""Paper 3 rework (2026-12-09): stronger class-incremental baselines and an MLP check.

Adds, without touching run_cl_v2.py or any stored result:
  * 'derpp'  DER++ (Buzzega et al., 2020). Class-balanced memory of 2,000 records (the same Buffer and generator as
             ER-2000) that also keeps, for every record, the logits of the model at insertion and the seen-class mask
             at that time. Loss = weighted CE on the current batch + alpha * MSE(current logits, stored logits; over the
             classes that were seen when the record was stored) + beta * weighted CE on a second memory batch (class
             weights over the memory's own labels). Memory batches as in ER (512 draws with replacement per batch).
             alpha in {0.1, 0.3, 1}, beta in {0.5, 1}, chosen on the development seed by the validation macro-F1 over
             all seen classes after the last task (the rule used for EWC and LwF).
  * ER-2000 with two evaluation-only add-ons, computed on the same trained model after every task (one training run):
      'er2000_ncm' nearest mean of exemplars (iCaRL, Rebuffi et al., 2017): L2-normalised penultimate features, class
                   means over the memory (which after a task already holds the task's records), cosine nearest mean;
      'er2000_wa'  weight aligning (Zhao et al., 2020), post hoc: after task t >= 1 the output weights and biases of
                   the classes new in task t are scaled by gamma = mean norm(old-class weights) / mean norm(new-class
                   weights); no weight clipping during training (the ER-2000 model is unchanged).
    The plain ER-2000 prediction of this re-run is compared with the stored ER-2000 confusion matrices (determinism).
  * group 'mlp': the same pipeline with a multilayer perceptron instead of the 1D-CNN (Dense128-BN-Dropout,
    Dense128-Dropout, Dense64-Dropout, logits), strategies naive, er2000, er2000p, joint; own Task-0 cache ('_mlp').
Every run also stores per-record attack scores of the test and validation sets after every task (as
run_p3_fixed_fpr.py), so recall at a fixed benign FPR covers the new methods.

Run from `Papers pipeline/` with the project env:
  python -m experiments.paper3_continual.run_p3_strongcl --dataset TON_IoT --group tune_derpp|derpp|ermods|mlp [--smoke]
  (derpp/ermods: semantic order x seeds 0-4, then the four random orders; mlp: semantic order x seeds 0-4)
Outputs: results_p3final/<ds>/strongcl/<name>_o<order>_s<seed>.{json,npz}, results_p3final/<ds>/strongcl/tuned_derpp.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.paper3_continual import run_cl_v2 as R  # noqa: E402
from experiments.paper3_continual.run_p3_fixed_fpr import attack_score  # noqa: E402

DERPP_GRID = [(a, b) for a in (0.1, 0.3, 1.0) for b in (0.5, 1.0)]
MEM = 2000


# ── models ────────────────────────────────────────────────────────────────────

def build_mlp(n_feat, n_cls):
    from tensorflow.keras import layers as L, Model
    inp = L.Input((n_feat, 1))
    x = L.Flatten()(inp)
    x = L.Dropout(0.3)(L.BatchNormalization(momentum=0.9)(L.Dense(128, activation='relu')(x)))
    x = L.Dropout(0.3)(L.Dense(128, activation='relu')(x))
    x = L.Dropout(0.3)(L.Dense(64, activation='relu')(x))
    return Model(inp, L.Dense(n_cls)(x))


class LogitBuffer(R.Buffer):
    """R.Buffer (same generator use, same selection) that also carries stored logits Z and seen masks M per record."""

    def __init__(self, size, rng):
        super().__init__(size, rng)
        self.Z, self.M = None, None

    def add(self, X, y, Z=None, M=None):
        Xa = X if self.X is None else np.vstack([self.X, X])
        ya = y if self.y is None else np.concatenate([self.y, y])
        Za = None if Z is None else (Z if self.Z is None else np.vstack([self.Z, Z]))
        Ma = None if M is None else (M if self.M is None else np.vstack([self.M, M]))
        cls = np.unique(ya)
        per = {c: self.size // len(cls) for c in cls}
        keep = np.concatenate([self.rng.permutation(np.where(ya == c)[0])[:per[c]] for c in cls])
        self.X, self.y = Xa[keep], ya[keep]
        if Za is not None:
            self.Z, self.M = Za[keep], Ma[keep]


# ── DER++ (training loop as run_cl_v2.run, ER branch, with the two DER++ terms) ─────────────────────

def run_derpp(D, S, T, seed, hp, smoke=False, cache_key=None, capture=None):
    import tensorflow as tf
    from sklearn.metrics import f1_score, confusion_matrix
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    n_cls, n_feat = len(D['classes']), S['tr'].shape[1]
    rng = np.random.default_rng(seed)
    model = R.build_model(n_feat, n_cls)
    buf = LogitBuffer(MEM, np.random.default_rng(seed + 1))
    alpha, beta = float(hp['alpha']), float(hp['beta'])
    erloss = bool(hp.get('erloss', False))   # 'der_er': ER-2000's loss (one batch of task + memory, pooled weights) + alpha * MSE
    keep_x1 = bool(hp.get('keep_x1_pass', False))   # review control (2026-12-12): alpha = 0 but keep the training-mode pass on x1
    stages, seen = [], []
    for t, task in enumerate(T):
        seen = sorted(set(seen) | set(task['classes']))
        tr, va = task['tr'], task['va']
        cfg = R.CFG0 if t == 0 else R.CFGI
        if smoke:
            cfg = dict(cfg, epochs=3)
        Xt, yt = S['tr'][tr], D['ytr'][tr]
        Xv, yv = S['va'][va], D['yva'][va]
        pool_y = yt if buf.y is None else np.concatenate([yt, buf.y])
        w = tf.constant(R.class_weights(pool_y, n_cls))
        w_mem = tf.constant(R.class_weights(buf.y, n_cls)) if buf.y is not None else w
        mask = np.full(n_cls, -1e9, np.float32); mask[seen] = 0; mask = tf.constant(mask)
        opt = tf.keras.optimizers.Adam(cfg['lr'])
        use_mem = buf.y is not None and t > 0

        def wce(lg, y, wt):
            l = tf.nn.softmax_cross_entropy_with_logits(tf.one_hot(y, n_cls), lg)
            return tf.reduce_sum(l * tf.gather(wt, y)) / tf.reduce_sum(tf.gather(wt, y))

        @tf.function(reduce_retracing=True)
        def step(x, y, x1, z1, m1, x2, y2):
            with tf.GradientTape() as tape:
                if use_mem and erloss:
                    loss = wce(model(tf.concat([x, x2], 0), training=True) + mask, tf.concat([y, y2], 0), w)
                else:
                    loss = wce(model(x, training=True) + mask, y, w)
                if use_mem and (alpha > 0 or keep_x1):   # alpha = 0 without keep_x1: no pass on x1 (no BN-statistic update)
                    lg1 = model(x1, training=True)   # with keep_x1 and alpha = 0 only the BN statistics / dropout draw change
                    if alpha > 0:
                        # logit matching over the classes seen when the record was stored (raw logits, as DER)
                        loss += alpha * tf.reduce_sum(tf.square(lg1 - z1) * m1) / tf.reduce_sum(m1)
                if use_mem:
                    if not erloss:
                        loss += beta * wce(model(x2, training=True) + mask, y2, w_mem)
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))
            return loss

        best, best_w, bad, ep_run, t0 = -1.0, None, 0, 0, time.time()
        nb = max(len(yt) // R.BATCH, 1)
        t0_file = R.CACHE / 'task0' / f'{cache_key}.pkl' if (t == 0 and cache_key) else None
        cached = t0_file is not None and t0_file.exists()
        assert t > 0 or cached or smoke, f'Task-0 cache missing: {t0_file} (DER++ must share the ER Task-0 model)'
        for ep in range(0 if cached else cfg['epochs']):
            perm = rng.permutation(len(yt))
            for b in range(nb):
                ii = perm[b * R.BATCH:(b + 1) * R.BATCH]
                if use_mem:
                    j1 = rng.integers(0, len(buf.y), len(ii)); j2 = rng.integers(0, len(buf.y), len(ii))
                    x1, z1, m1 = buf.X[j1][:, :, None], buf.Z[j1], buf.M[j1]
                    x2, y2 = buf.X[j2][:, :, None], buf.y[j2]
                else:
                    x1, z1, m1 = Xt[ii[:1]][:, :, None], np.zeros((1, n_cls), np.float32), np.ones((1, n_cls), np.float32)
                    x2, y2 = Xt[ii[:1]][:, :, None], yt[ii[:1]]
                step(*map(tf.constant, (Xt[ii][:, :, None], yt[ii], x1, z1, m1, x2, y2)))
            ep_run += 1
            f1v = f1_score(yv, R.masked_pred(R.predict_logits(model, Xv), seen), average='macro', labels=sorted(set(yv)))
            if f1v > best + 1e-4:
                best, best_w, bad = f1v, [v.numpy() for v in model.variables], 0
            else:
                bad += 1
                if bad >= cfg['patience'] and ep + 1 >= R.MIN_EPOCHS:
                    break
        if cached:
            import pickle
            c = pickle.loads(t0_file.read_bytes())
            best, best_w, ep_run, train_s = c['best'], c['w'], c['epochs'], c['train_s']
        else:
            train_s = time.time() - t0
        for v, val in zip(model.variables, best_w):
            v.assign(val)
        if t == 0:   # as run_cl_v2.run
            rng = np.random.default_rng(seed + 1000)
            tf.keras.utils.set_random_seed(seed + 1000)
        # memory update: the task's records with the logits of the model after this task and the current seen mask
        Zt = R.predict_logits(model, Xt).astype(np.float32)
        Mt = np.zeros((len(yt), n_cls), np.float32); Mt[:, seen] = 1
        buf.add(Xt, yt, Zt, Mt)

        lg = R.predict_logits(model, S['te'])
        if capture is not None:
            capture.append((lg, R.predict_logits(model, S['va'])))
        pred = R.masked_pred(lg, seen)
        cm = confusion_matrix(D['yte'], pred, labels=range(n_cls))
        seen_te = np.isin(D['yte'], seen)
        va_all = np.concatenate([T[k]['va'] for k in range(t + 1)])
        val_seen_f1 = float(f1_score(D['yva'][va_all], R.masked_pred(R.predict_logits(model, S['va'][va_all]), seen),
                                     average='macro', labels=seen))
        stages.append(dict(task=t, seen=[int(c) for c in seen], epochs=ep_run, train_s=round(train_s, 2),
                           n_train=int(len(yt)), best_val_f1=float(best), val_seen_f1=val_seen_f1, cm=cm.tolist(),
                           macro_f1_seen=float(f1_score(D['yte'][seen_te], pred[seen_te], average='macro', labels=seen)),
                           buffer=int(len(buf.y))))
    return dict(stages=stages, hp=hp, params=int(model.count_params()))


# ── ER-2000 with evaluation-only add-ons (NCM, WA) ────────────────────────────

def ncm_logits(model, Xm, ym, X, seen):
    """Cosine similarity to the class means of L2-normalised penultimate features (memory records); -inf for unseen."""
    import tensorflow as tf
    feat = tf.keras.Model(model.input, model.layers[-2].output)

    def f(Z):
        F = np.vstack([feat(Z[i:i + 8192, :, None], training=False).numpy() for i in range(0, len(Z), 8192)])
        return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    Fm, Fx = f(Xm), f(X)
    out = np.full((len(X), model.output_shape[-1]), -np.inf, np.float32)
    for c in seen:
        mu = Fm[ym == c].mean(0)
        out[:, c] = Fx @ (mu / (np.linalg.norm(mu) + 1e-12))
    return out


def ncm_max_score(lg, seen, nrm):
    """Review fix (2026-12-11): attack score for NCM = max cosine to an attack-class mean minus cosine to the benign mean."""
    att = [c for c in seen if c != nrm]
    return (lg[:, att].max(1) - lg[:, nrm]).astype(np.float32)


def wa_logits(model, X, old, new):
    """Logits with the output weights and biases of the new classes scaled by gamma (Zhao et al., 2020)."""
    import tensorflow as tf
    W, bvec = model.layers[-1].get_weights()
    gamma = 1.0 if not old or not new else \
        float(np.linalg.norm(W[:, old], axis=0).mean() / np.linalg.norm(W[:, new], axis=0).mean())
    feat = tf.keras.Model(model.input, model.layers[-2].output)
    F = np.vstack([feat(X[i:i + 8192, :, None], training=False).numpy() for i in range(0, len(X), 8192)])
    W2, b2 = W.copy(), bvec.copy()
    W2[:, new] *= gamma; b2[new] *= gamma
    return (F @ W2 + b2).astype(np.float32), gamma


def run_er_mods(D, S, T, seed, cache_key, smoke=False):
    """One ER-2000 training run (R.run, unchanged); after every task also NCM and WA predictions on test + validation."""
    from sklearn.metrics import confusion_matrix
    holder, cap = {}, []
    orig_pl, orig_buf = R.predict_logits, R.Buffer

    class Tracked(orig_buf):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); holder['buf'] = self

    def pl(model, X, bs=8192):
        out = orig_pl(model, X, bs)
        if X is S['te']:
            k = len(cap)
            seen = sorted({c for t_ in T[:k + 1] for c in t_['classes']})
            old = sorted({c for t_ in T[:k] for c in t_['classes']}); new = [c for c in seen if c not in old]
            b = holder['buf']
            ncm_te = ncm_logits(model, b.X, b.y, S['te'], seen); ncm_va = ncm_logits(model, b.X, b.y, S['va'], seen)
            wa_te, g = wa_logits(model, S['te'], old, new); wa_va, _ = wa_logits(model, S['va'], old, new)
            cap.append(dict(er=(out, orig_pl(model, S['va'], bs)), ncm=(ncm_te, ncm_va), wa=(wa_te, wa_va), gamma=g,
                            seen=seen))
        return out
    R.predict_logits, R.Buffer = pl, Tracked
    try:
        r = R.run(D, S, T, 'er2000', seed, {}, smoke=smoke, cache_key=cache_key)
    finally:
        R.predict_logits, R.Buffer = orig_pl, orig_buf
    assert len(cap) == len(r['stages'])
    out = {}
    for name in ('er', 'ncm', 'wa'):
        stages = []
        for st, c in zip(r['stages'], cap):
            pred = R.masked_pred(np.nan_to_num(c[name][0], neginf=-1e30), c['seen'])
            s = dict(task=st['task'], seen=st['seen'], cm=confusion_matrix(D['yte'], pred, labels=range(len(D['classes']))).tolist())
            if name == 'wa':
                s['gamma'] = c['gamma']
            stages.append(s)
        out[name] = (dict(stages=stages, hp={}, params=r['params']), [c[name] for c in cap])
    return r, out


# ── scores, checks, driver ────────────────────────────────────────────────────

def scores(cap, stages, nrm):
    fix = lambda a: np.nan_to_num(a, neginf=-1e30)  # noqa: E731
    te = [attack_score(fix(lt), st['seen'], nrm) for (lt, _), st in zip(cap, stages)]
    va = [attack_score(fix(lv), st['seen'], nrm) for (_, lv), st in zip(cap, stages)]
    return np.stack(te), np.stack(va)


def main():
    import tensorflow as tf
    from sklearn.metrics import f1_score
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=R.DATASETS, required=True)
    ap.add_argument('--group', choices=('tune_derpp', 'derpp', 'ermods', 'mlp', 'tune_derpp_wide', 'derpp_abl', 'ncm2', 'derpp_ctrl'),
                    required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--no-orders', action='store_true')
    a = ap.parse_args()
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    tf.config.experimental.enable_op_determinism()
    D = R.load(a.dataset)
    nrm = D['classes'].index('normal')
    out = (R.HERE / ('results_p3final_smoke' if a.smoke else 'results_p3final')) / a.dataset / 'strongcl'
    seeds = [int(s) for s in a.seeds.split(',')][:1 if a.smoke else None]
    jobs = [(0, s) for s in seeds] + ([] if a.no_orders or a.smoke else [(o, o) for o in range(1, R.N_RANDOM_ORDERS + 1)])
    print(f'{a.dataset} {a.group}: devices {[d.name for d in tf.config.list_logical_devices()]}, output {out}', flush=True)

    def setup(order):
        T = R.build_tasks(D, R.task_order(D, order), order)
        return T, R.preprocess(D, T, order)

    def finish(name, order, seed, r, sc, t0, T, S, extra=None):
        p = out / f'{name}_o{order}_s{seed}'
        p.parent.mkdir(parents=True, exist_ok=True)
        r.update(dataset=a.dataset, order=order, seed=seed, strategy=name, classes=D['classes'],
                 tasks=[[D['classes'][c] for c in t['classes']] for t in T], features=S['feat'],
                 wall_s=round(time.time() - t0, 1), **(extra or {}))
        np.savez_compressed(p.with_suffix('.npz'), score_te=sc[0], score_va=sc[1],
                            yte=D['yte'].astype(np.int16), yva=D['yva'].astype(np.int16))
        R.save(p.with_suffix('.json'), r)
        seen = r['stages'][-1]['seen']; cm = np.array(r['stages'][-1]['cm'])
        f1 = f1_score(np.repeat(np.arange(len(cm)), cm.sum(1)),
                      np.concatenate([np.repeat(np.arange(len(cm)), cm[i]) for i in range(len(cm))]),
                      average='macro', labels=seen)
        print(f'{a.dataset} {name} o{order} s{seed}: final macro-F1(seen) {f1:.4f} ({r["wall_s"]:.0f} s)', flush=True)

    smk = '_smoke' if a.smoke else ''
    if a.group == 'tune_derpp':
        T, S = setup(0)
        res = {}
        for al, be in (DERPP_GRID[:1] if a.smoke else DERPP_GRID):
            tag = f'derpp_a{al:g}_b{be:g}'
            p = out / 'tune' / f'{tag}_o0_s{R.DEV_SEED}.json'
            if not p.exists():
                t0 = time.time()
                r = run_derpp(D, S, T, R.DEV_SEED, dict(alpha=al, beta=be), a.smoke, f'{a.dataset}_o0_s{R.DEV_SEED}_std{smk}')
                r['wall_s'] = round(time.time() - t0, 1)
                R.save(p, r)
                print(f'tune {tag}: val_seen_f1 {r["stages"][-1]["val_seen_f1"]:.4f} ({r["wall_s"]:.0f} s)', flush=True)
            res[tag] = json.loads(p.read_text())['stages'][-1]['val_seen_f1']
        best = max(res, key=res.get)
        al, be = (float(x[1:]) for x in best.split('_')[1:])
        edge = al in (0.1, 1.0) or be in (0.5, 1.0)
        R.save(out / 'tuned_derpp.json', dict(alpha=al, beta=be, scores=res, on_grid_edge_alpha=al in (0.1, 1.0)))
        print('tuned DER++:', best, res, flush=True)
        return
    if a.group == 'tune_derpp_wide':
        # review fix (2026-12-11): beta grid widened to {0.25, 0.5, 1, 2, 4}; the earlier six runs are reused
        T, S = setup(0)
        res = {}
        for al, be in [(x, y) for x in (0.1, 0.3, 1.0) for y in (0.25, 0.5, 1.0, 2.0, 4.0)]:
            tag = f'derpp_a{al:g}_b{be:g}'
            p = out / 'tune' / f'{tag}_o0_s{R.DEV_SEED}.json'
            if not p.exists():
                t0 = time.time()
                r = run_derpp(D, S, T, R.DEV_SEED, dict(alpha=al, beta=be), a.smoke, f'{a.dataset}_o0_s{R.DEV_SEED}_std{smk}')
                r['wall_s'] = round(time.time() - t0, 1)
                R.save(p, r)
                print(f'tune {tag}: val_seen_f1 {r["stages"][-1]["val_seen_f1"]:.4f} ({r["wall_s"]:.0f} s)', flush=True)
            res[tag] = json.loads(p.read_text())['stages'][-1]['val_seen_f1']
        # DER-on-ER: ER-2000's loss + alpha * logit MSE, alpha in {0.1, 0.3, 1}
        res_er = {}
        for al in (0.1, 0.3, 1.0):
            tag = f'der_er_a{al:g}'
            p = out / 'tune' / f'{tag}_o0_s{R.DEV_SEED}.json'
            if not p.exists():
                t0 = time.time()
                r = run_derpp(D, S, T, R.DEV_SEED, dict(alpha=al, beta=0.0, erloss=True), a.smoke,
                              f'{a.dataset}_o0_s{R.DEV_SEED}_std{smk}')
                r['wall_s'] = round(time.time() - t0, 1)
                R.save(p, r)
                print(f'tune {tag}: val_seen_f1 {r["stages"][-1]["val_seen_f1"]:.4f} ({r["wall_s"]:.0f} s)', flush=True)
            res_er[tag] = json.loads(p.read_text())['stages'][-1]['val_seen_f1']
        best = max(res, key=res.get)
        al, be = (float(x[1:]) for x in best.split('_')[1:])
        best_er = max(res_er, key=res_er.get)
        R.save(out / 'tuned_derpp_wide.json', dict(alpha=al, beta=be, scores=res, der_er_alpha=float(best_er.split('_a')[1]),
                                                   der_er_scores=res_er))
        print('tuned DER++ (wide):', best, '| DER-on-ER:', best_er, flush=True)
        return
    if a.group in ('derpp_abl', 'derpp_ctrl'):
        # review fix (2026-12-11), semantic order x seeds: DER++ without the logit term (alpha = 0, tuned beta), DER-on-ER
        # (tuned alpha), and DER++ with the wide-grid choice if it differs from the original choice
        tn = json.loads((out / 'tuned_derpp.json').read_text())
        tw = json.loads((out / 'tuned_derpp_wide.json').read_text())
        runs = [('derpp_a0', dict(alpha=0.0, beta=tn['beta'])), ('der_er', dict(alpha=tw['der_er_alpha'], beta=0.0, erloss=True))]
        if (tw['alpha'], tw['beta']) != (tn['alpha'], tn['beta']):
            runs.append(('derpp_wide', dict(alpha=tw['alpha'], beta=tw['beta'])))
        if a.group == 'derpp_ctrl':
            # review control (2026-12-12): the alpha = 0 contrasts with the extra training-mode pass kept, so that
            # DER++ - derpp_a0k and der_er - der_er0k isolate the logit term; der_er0k - ER-2000 is the pass alone
            runs = [('derpp_a0k', dict(alpha=0.0, beta=tn['beta'], keep_x1_pass=True)),
                    ('der_er0k', dict(alpha=0.0, beta=0.0, erloss=True, keep_x1_pass=True))]
        for order, seed in [j for j in jobs if j[0] == 0]:
            for name, hp in runs:
                if (out / f'{name}_o{order}_s{seed}.json').exists():
                    continue
                T, S = setup(order); cap = []; t0 = time.time()
                r = run_derpp(D, S, T, seed, hp, a.smoke, f'{a.dataset}_o{order}_s{seed}_std{smk}', capture=cap)
                finish(name, order, seed, r, scores(cap, r['stages'], nrm), t0, T, S)
        return
    if a.group == 'ncm2':
        # review fix (2026-12-11): NCM recall at a fixed FPR with the score max attack cosine - benign cosine
        for order, seed in [j for j in jobs if j[0] == 0]:
            if (out / f'er2000_ncmmax_o{order}_s{seed}.json').exists():
                continue
            T, S = setup(order); t0 = time.time()
            r, mods = run_er_mods(D, S, T, seed, f'{a.dataset}_o{order}_s{seed}_std{smk}', a.smoke)
            ref = json.loads((out / f'er2000_ncm_o{order}_s{seed}.json').read_text())
            same = [np.array_equal(np.array(x['cm']), np.array(y['cm'])) for x, y in zip(mods['ncm'][0]['stages'], ref['stages'])]
            rr, cap = mods['ncm']
            fix = lambda v: np.nan_to_num(v, neginf=-1e30)  # noqa: E731
            sc = (np.stack([ncm_max_score(fix(lt), st['seen'], nrm) for (lt, _), st in zip(cap, rr['stages'])]),
                  np.stack([ncm_max_score(fix(lv), st['seen'], nrm) for (_, lv), st in zip(cap, rr['stages'])]))
            finish('er2000_ncmmax', order, seed, rr, sc, t0, T, S, extra=dict(ncm_cm_matches_stored=same, score='max_att_cos-ben_cos'))
        return
    if a.group == 'derpp':
        tn = json.loads((out / 'tuned_derpp.json').read_text()) if not a.smoke else dict(alpha=0.3, beta=0.5)
        for order, seed in jobs:
            if (out / f'derpp_o{order}_s{seed}.json').exists():
                continue
            T, S = setup(order); cap = []; t0 = time.time()
            r = run_derpp(D, S, T, seed, dict(alpha=tn['alpha'], beta=tn['beta']), a.smoke,
                          f'{a.dataset}_o{order}_s{seed}_std{smk}', capture=cap)
            finish('derpp', order, seed, r, scores(cap, r['stages'], nrm), t0, T, S)
    elif a.group == 'ermods':
        for order, seed in jobs:
            if (out / f'er2000_ncm_o{order}_s{seed}.json').exists():
                continue
            T, S = setup(order); t0 = time.time()
            r, mods = run_er_mods(D, S, T, seed, f'{a.dataset}_o{order}_s{seed}_std{smk}', a.smoke)
            grp = 'main' if order == 0 else 'orders'
            ref_p = R.OUT / a.dataset / grp / f'er2000_o{order}_s{seed}.json'
            match = None
            if ref_p.exists() and not a.smoke:
                ref = json.loads(ref_p.read_text())
                match = [np.array_equal(np.array(x['cm']), np.array(y['cm'])) for x, y in zip(mods['er'][0]['stages'], ref['stages'])]
                print(f'  ER-2000 re-run vs stored {ref_p.parent.name}/{ref_p.name}: cm identical per stage {match}', flush=True)
            for name, key in (('er2000_rerun', 'er'), ('er2000_ncm', 'ncm'), ('er2000_wa', 'wa')):
                rr, cap = mods[key]
                finish(name, order, seed, rr, scores(cap, rr['stages'], nrm), t0, T, S,
                       extra=dict(er2000_cm_matches_stored=match))
    elif a.group == 'mlp':
        R.build_model = build_mlp
        tn = R.tuned(a.dataset) or {}
        for order, seed in [j for j in jobs if j[0] == 0]:
            T, S = setup(order)
            for s in ('naive', 'er2000', 'er2000p', 'joint'):
                name = f'mlp_{s}'
                if (out / f'{name}_o{order}_s{seed}.json').exists():
                    continue
                cap, orig = [], R.predict_logits

                def pl(model, X, bs=8192):
                    o = orig(model, X, bs)
                    if X is S['te']:
                        cap.append((o, orig(model, S['va'], bs)))
                    return o
                R.predict_logits = pl
                t0 = time.time()
                try:
                    r = R.run(D, S, T, s, seed, {}, smoke=a.smoke, cache_key=f'{a.dataset}_o{order}_s{seed}_std_mlp{smk}')
                finally:
                    R.predict_logits = orig
                finish(name, order, seed, r, scores(cap, r['stages'], nrm), t0, T, S, extra=dict(model='mlp'))


if __name__ == '__main__':
    main()
