"""Post-hoc shortlist diagnostics from frozen predictions. No model training required."""
from itertools import product
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'results' / 'unified'
OUT = HERE / 'tables'
SPLITS = (7, 21, 84)
FITS = (101, 202, 303)
CAPS = (50, 3, 2, 1)  # 50 is the unrestricted top 50
MODELS = ('gnn', 'rf')
BUDGETS = (10, 25, 50, 100)
DRAWS = 200


def choose(keys_in_rank_order, cap, k=50):
    """Indices in rank order. No labels or scores enter this filter."""
    count = {}
    keep = []
    for i, key in enumerate(keys_in_rank_order):
        if key:
            count[key] = count.get(key, 0) + 1
            if count[key] > cap:
                continue
        keep.append(i)
        if len(keep) == k:
            return np.array(keep)
    raise ValueError("Fewer than k eligible rows")


def counts(labels, keys, selection):
    positive = labels[selection].astype(bool)
    return int(positive.sum()), len(set(keys[selection][positive]) - {''})


def rarefied(keys, h):
    n = len(keys)
    return sum(1 - comb(n - int(m), h) / comb(n, h)
               for key, m in keys.value_counts().items() if key)


def tie_check(scores, keys, labels, rng):
    # Same tie permutation for all caps on the same ranked predictions.
    # Score descending is always the primary sorting variable.
    draws = np.zeros((DRAWS, len(CAPS), 2))
    for j in range(DRAWS):
        idx = np.lexsort((rng.random(len(scores)), -scores))
        for i, cap in enumerate(CAPS):
            picks = idx[choose(keys[idx], cap)]
            draws[j, i] = counts(labels, keys, picks)
    return draws.mean(axis=0)


def audit():
    df = pd.read_csv(DATA / 'wong.csv.gz', keep_default_na=False).set_index('row_id')
    ref = pd.read_csv(DATA / 'per_run.csv', dtype={'seed': str}).query(
        "task=='wong' and arm=='full'").set_index(['fold', 'model', 'seed'])
    assert df.index.is_unique and df.canonical.is_unique and len(df) == 39124
    budgets, pairs, caps, cases, concentrations, slots = [], [], [], [], [], []
    with ZipFile(DATA / 'predictions.zip') as archive:
        for split, seed in product(('random', 'scaffold'), SPLITS):
            fold = f'{split}_{seed}'
            base = df[df[fold] == 'test'][['y', 'canonical', 'scaffold']]
            assert len(base) == 3913
            pool = base.loc[base.y == 1, 'scaffold']
            ids = base.reset_index().groupby('scaffold').row_id.min()
            selected = {}
            for model, fit in product(MODELS, FITS):
                key = dict(split=split, split_seed=seed, model=model, fit_seed=fit)
                table = pd.read_csv(archive.open(f'wong/{fold}/{model}/{fit}/test.csv'),
                                    float_precision='round_trip').set_index('row_id')
                assert table.index.is_unique and set(table.index) == set(base.index)
                np.testing.assert_array_equal(table.loc[base.index].y, base.y)
                rank = base.join(table.score).sort_values(['score', 'canonical'],
                                                          ascending=[False, True])
                rank['rank'] = np.arange(1, len(rank) + 1)
                labels = rank.y.to_numpy(int)
                keys = rank.scaffold.to_numpy()
                scores = rank.score.to_numpy()
                orig = ref.loc[(fold, model, str(fit))]
                assert np.isfinite(scores).all()
                ap = average_precision_score(labels, scores)
                np.testing.assert_allclose(ap, orig.ap, atol=6e-10, rtol=0)
                selected[model, fit] = set(rank.index[:50])
                for k in BUDGETS:
                    hits, cores = counts(labels, keys, np.arange(k))
                    null = rarefied(pool, hits)
                    if k == 50:
                        assert hits == orig.hits50 and cores == orig.active_scaffolds
                        np.testing.assert_allclose(null, orig.expected_scaffolds_at_hits,
                                                   atol=6e-8, rtol=0)
                    budgets.append(dict(**key, k=k, ap=ap, hits=hits, cores=cores,
                                        expected_cores=null))
                if split != 'scaffold':
                    continue
                # IDs let the examples be checked without relying on structure drawings.
                for row in rank[rank.y == 1].itertuples():
                    same = pool[pool == row.scaffold]
                    cases.append(dict(**key, row_id=row.Index, rank=row.rank,
                                      key_min_positive_id=int(same.index.min()),
                                      positive_count_in_key=len(same)))
                top = rank.iloc[:50]
                for row in top.itertuples():
                    slots.append(dict(**key, rank=row.rank, row_id=row.Index, y=row.y,
                                      key_min_test_id=int(ids.loc[row.scaffold])))
                dominant = top.scaffold.value_counts().index[0]
                block = top[top.scaffold == dominant]
                concentrations.append(dict(**key, max_occupancy=len(block),
                                           positive_in_block=int(block.y.sum()),
                                           min_top_id=int(block.index.min()),
                                           total_in_test=int((keys == dominant).sum()),
                                           positives_in_test_block=int((pool == dominant).sum())))
                rng = np.random.default_rng([2026, seed, fit, MODELS.index(model)])
                means = tie_check(scores, keys, labels, rng)
                for i, cap in enumerate(CAPS):
                    picks = choose(keys, cap)
                    hits, cores = counts(labels, keys, picks)
                    retained = picks[picks < 50]
                    caps.append(dict(**key, cap=cap, hits=hits, cores=cores,
                                     last_rank=int(picks[-1]+1), retained=len(retained),
                                     removed_hits=int(labels[:50].sum()-labels[retained].sum()),
                                     added_hits=int(hits-labels[retained].sum()),
                                     permuted_hits=means[i, 0], permuted_cores=means[i, 1]))
            for g, r in product(FITS, repeat=2):
                a, b = selected['gnn', g], selected['rf', r]
                def positives(ids):
                    return int(base.loc[sorted(ids), 'y'].sum())
                pairs.append(dict(split=split, split_seed=seed, gnn_seed=g, rf_seed=r,
                                  shared=len(a & b), shared_pos=positives(a & b),
                                  shared_neg=len(a & b) - positives(a & b),
                                  gnn_only_pos=positives(a - b), rf_only_pos=positives(b - a)))
    result = {k: pd.DataFrame(v) for k, v in (
        ('budgets', budgets), ('pairs', pairs), ('caps', caps),
        ('positive_ranks', cases), ('concentration', concentrations), ('slots', slots))}
    assert [len(result[k]) for k in ('budgets','pairs','caps')] == [144,54,72]
    pair_ref = pd.read_csv(DATA/'overlap.csv').query("kind=='between' and arm=='full'")
    lookup = result['pairs'].set_index(['split','split_seed','gnn_seed','rf_seed'])
    for row in pair_ref.itertuples():
        assert row.model_a == 'gnn' and row.model_b == 'rf'
        pair = lookup.loc[(row.split, row.split_seed, int(row.seed_a), int(row.seed_b))]
        assert (pair.shared, pair.shared_pos) == (row.shared50, row.shared_hits)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    tables = audit()
    for name, data in tables.items():
        data.to_csv(OUT / (name+'.csv'), index=False, float_format='%.10g')
    print(tables['caps'].groupby(['model','cap'])[
        ['hits','cores','permuted_hits','permuted_cores','last_rank']].mean().round(3))
    print(tables['pairs'].groupby('split')[
        ['shared','shared_pos','shared_neg','gnn_only_pos','rf_only_pos']].mean().round(3))
