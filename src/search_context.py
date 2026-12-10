"""Evaluate weather context candidates on the original day folds."""
from .pipeline import *
from .context import build_context, context_features
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error
import itertools

def main():
    a = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    y = a[TARGET].to_numpy()
    f = json.loads((ROOT / 'reports/folds.json').read_text())
    old = pd.read_csv(ROOT / 'reports/predictions.csv')
    ctx = build_context(a, test)

    def fx(frame):
        return context_features(frame, ctx)
    x = fx(a)
    dev = f['development_indices']
    results = []
    all_predictions = [old.oof_prediction.to_numpy()]
    candidate_specs = []
    for kind, depth in [('cat', 6), ('cat', 8), ('lgb', 31)]:
        o = np.full(len(a), np.nan)
        ns = []
        for fold in f['folds']:
            tr = np.array(fold['train'])
            tr = tr[a[OPEN].iloc[tr].to_numpy() == 'Да']
            va = fold['valid']
            if kind == 'cat':
                m = CatBoostRegressor(iterations=7000, depth=depth, learning_rate=0.035, loss_function='MAE', l2_leaf_reg=6, random_seed=2026, thread_count=4, verbose=False, allow_writing_files=False)
                m.fit(x.iloc[tr], y[tr], eval_set=(x.iloc[va], y[va]), early_stopping_rounds=400)
                ns.append(m.tree_count_)
            else:
                m = LGBMRegressor(n_estimators=6000, num_leaves=depth, min_child_samples=15, learning_rate=0.025, objective='regression_l1', reg_lambda=4, n_jobs=4, verbosity=-1, random_state=2026)
                m.fit(x.iloc[tr].to_numpy(), y[tr], eval_set=[(x.iloc[va].to_numpy(), y[va])], callbacks=[early_stopping(400, verbose=False), log_evaluation(0)])
                ns.append(m.best_iteration_)
            o[va] = postprocess(m.predict(x.iloc[va].to_numpy() if kind == 'lgb' else x.iloc[va]), a.iloc[va])
            print(kind, depth, 'fold', mean_absolute_error(y[va], o[va]), flush=True)
        scores = []
        for w in [0.25, 0.5, 0.75, 1]:
            p = w * o + (1 - w) * old.oof_prediction.to_numpy()
            scores.append((mean_absolute_error(y[dev], p[dev]), w))
        print('RESULT', kind, depth, sorted(scores), ns, flush=True)
        np.savez(ROOT / 'reports' / ('context_' + kind + str(depth) + '.npz'), p=o, ns=ns)
        all_predictions.append(o)
        candidate_specs.append(dict(kind=kind, iterations=int(np.median(ns)), **{'depth': depth} if kind == 'cat' else {'num_leaves': depth}))
    blends = []
    for counts in itertools.product(range(5), repeat=4):
        if sum(counts) != 4:
            continue
        p = sum((weight / 4 * pred for weight, pred in zip(counts, all_predictions)))
        score = float(mean_absolute_error(y[dev], p[dev]))
        blends.append((score, counts))
    score, counts = min(blends)
    p = sum((weight / 4 * pred for weight, pred in zip(counts, all_predictions)))
    selected = [dict(spec, weight=weight / 4) for spec, weight in zip(candidate_specs, counts[1:]) if weight]
    config = dict(base_weight=counts[0] / 4, models=selected, cv_mae=score, fold_mae=[float(mean_absolute_error(y[fold['valid']], p[fold['valid']])) for fold in f['folds']], base_public_kaggle_mae=82.22664, weight_grid_step=0.25, weight_grid_size=len(blends))
    (ROOT / 'configs/context.json').write_text(json.dumps(config, indent=2))
    print('Frozen configuration', config, flush=True)
if __name__ == '__main__':
    main()
