"""Fit the shared preprocessing pipeline (MI filter + RFECV + min-max + capped SMOTE, seed 42) on CICIDS2017_P2
and save experiments/baseline/results/CICIDS2017_P2/pipeline.pkl, the file Paper 2's loader (run_p6_v2.load) reads.
Same code path as experiments/baseline/run_experiment.py steps 1-2; no models are trained here.
Run from `Papers pipeline/`: python -m experiments.paper2_adv_v2.fit_pipeline_cicids
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.baseline.config import DATASETS, PREPROCESSING, PREPROCESSING_OVERRIDES, SPLIT  # noqa: E402
from src.data import load_dataset, PreprocessingPipeline                                      # noqa: E402

DS = sys.argv[1] if len(sys.argv) > 1 else 'CICIDS2017_P2'


def main():
    t0 = time.time()
    csv, label = DATASETS[DS]
    data = load_dataset(csv, label_col=label, **SPLIT)
    cfg = {**PREPROCESSING, **PREPROCESSING_OVERRIDES.get(DS, {})}
    pipe = PreprocessingPipeline(mi_threshold=cfg['mi_threshold'], rfecv_subsample=cfg['rfecv_subsample'],
                                 skip_rfecv=cfg.get('skip_rfecv', False), smote_k=cfg['smote_k'],
                                 smote_max_per_class=cfg.get('smote_max_per_class'),
                                 mi_subsample=cfg.get('mi_subsample'), seed=cfg['seed'])
    pipe.fit(data['X_train'], data['y_train'], feature_names=data['feature_names'])
    out = ROOT / 'experiments' / 'baseline' / 'results' / DS
    out.mkdir(parents=True, exist_ok=True)
    pipe.save(out / 'pipeline.pkl')
    info = dict(n_train=len(data['X_train']), n_val=len(data['X_val']), n_test=len(data['X_test']),
                classes=list(data['class_names']), features_in=list(data['feature_names']),
                selected=list(pipe.selected_features_), seconds=round(time.time() - t0, 1))
    (out / 'pipeline_info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != 'features_in'}, indent=1))


if __name__ == '__main__':
    main()
