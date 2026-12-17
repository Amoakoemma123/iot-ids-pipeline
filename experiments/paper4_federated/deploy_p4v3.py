"""
deploy_p4v3.py — E8 deployment cost (REWORK_V3_PLAN.md; R2.10): what one site pays to run and to federate the detector.
Per dataset (feature count d from the v3 data cache, federated MI rule):
  * parameters and model size (float32 TFLite flatbuffer, no quantisation)
  * per-flow inference latency, TFLite interpreter, ONE CPU thread, batch 1: median and 99th percentile over 5,000 calls
    (after 200 warm-up calls), and throughput at batch 256
  * memory: peak resident set of a fresh process (dominated by the TensorFlow library), and the growth from just
    before the interpreter is created to after inference at batch 256 (what the model itself adds)
  * communication per client and round (model down + update up, float32) and for the 50-round schedule
Latency does not depend on the trained weights, so an untrained model of the same shape is used. Measured on the
authors' laptop CPU; nothing here is a gateway or energy measurement.
Output: results_v3/_deploy/deploy.json.  Usage: python -m experiments.paper4_federated.deploy_p4v3 [--calls 5000]
Run when the machine is otherwise idle (end of the queue): timings are sensitive to other load.
"""
import argparse, json, os, platform, subprocess, sys, tempfile, time
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_v3' / '_deploy'
VAR = {'TON_IoT': 'blocked', 'N_BaIoT': 'blocked', 'UNSW_NB15': 'random', 'Edge_IIoT': 'blocked'}
ROUNDS = 50

CHILD = r'''
import os, sys, time, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, psutil, tensorflow as tf
path, d, calls = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
p = psutil.Process()
base = p.memory_info().rss
it = tf.lite.Interpreter(model_path=path, num_threads=1)
it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
x = np.random.default_rng(0).random((calls + 200, d, 1), dtype=np.float32)
t = []
for k in range(calls + 200):
    t0 = time.perf_counter()
    it.set_tensor(i["index"], x[k:k + 1]); it.invoke(); it.get_tensor(o["index"])
    t.append(time.perf_counter() - t0)
t = np.array(t[200:]) * 1e3
it.resize_tensor_input(i["index"], [256, d, 1]); it.allocate_tensors()
xb = x[:256]
t0 = time.perf_counter()
for _ in range(50):
    it.set_tensor(i["index"], xb); it.invoke(); it.get_tensor(o["index"])
thr = 50 * 256 / (time.perf_counter() - t0)
peak = getattr(p.memory_info(), "peak_wset", None) or p.memory_info().rss
print(json.dumps(dict(lat_ms_median=float(np.median(t)), lat_ms_p99=float(np.percentile(t, 99)),
                      flows_per_s_batch256=float(thr), peak_mem_mib=float(peak / 2**20),
                      rss_before_model_mib=float(base / 2**20), rss_after_mib=float(p.memory_info().rss / 2**20),
                      model_mem_mib=float((p.memory_info().rss - base) / 2**20))))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calls', type=int, default=5000)
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    sys.path.insert(0, str(HERE.parents[1]))
    import tensorflow as tf
    from experiments.paper4_federated import run_p4v3 as rp
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = dict(cpu=platform.processor(), machine=platform.machine(), python=platform.python_version(), tf=tf.__version__,
               calls=a.calls, threads=1, note='TFLite float32, batch 1, one thread; untrained weights (latency is weight-independent)')
    try:
        res['cpu'] = subprocess.run(['wmic', 'cpu', 'get', 'name'], capture_output=True, text=True).stdout.split('\n')[1].strip() or res['cpu']
    except Exception:
        pass
    for ds, variant in VAR.items():
        p = HERE / 'results_v3' / '_data' / f'{ds}__{variant}.npz'
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z['meta_json']))
        d, nc = len(meta['info']['pooled_rule_features']), len(meta['classes'])
        rec = dict(n_features=d, n_classes=nc)
        for kind in ('cnn', 'mlp'):
            m = rp.build_model(d, nc, kind)
            n = int(m.count_params())
            conv = tf.lite.TFLiteConverter.from_keras_model(m)
            fb = conv.convert()
            f = Path(tempfile.gettempdir()) / f'p4v3_{ds}_{kind}.tflite'
            f.write_bytes(fb)
            r = subprocess.run([sys.executable, '-c', CHILD, str(f), str(d), str(a.calls)], capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if l.startswith('{')]
            if not line:
                print(ds, kind, 'FAILED', r.stderr[-800:]); continue
            m_ = json.loads(line[-1])
            m_.update(params=n, tflite_kib=len(fb) / 1024, comm_kib_per_round=2 * 4 * n / 1024,
                      comm_mib_schedule=ROUNDS * 2 * 4 * n / 2**20)
            rec[kind] = m_
            f.unlink(missing_ok=True)
            print(f"{ds} {kind}: d={d} params={n} median {m_['lat_ms_median']:.3f} ms p99 {m_['lat_ms_p99']:.3f} ms "
                  f"{m_['flows_per_s_batch256']:.0f} flows/s peak {m_['peak_mem_mib']:.0f} MiB (model +{m_['model_mem_mib']:.1f}) comm {m_['comm_kib_per_round']:.0f} KiB/round", flush=True)
        res[ds] = rec
    (out / 'deploy.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
