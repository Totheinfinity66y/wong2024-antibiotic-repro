"""Regression checks for the manuscript's retrospective analyses. No training."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from manuscript.analysis import audit, choose, rarefied

BASE = Path(__file__).resolve().parents[1]


class Paper(unittest.TestCase):
    def test_cap_skips_only_full_nonempty_groups(self):
        x = np.array(['a', 'a', 'a', '', '', 'b', 'b', 'c'])
        self.assertEqual(choose(x, 2, 6).tolist(), [0, 1, 3, 4, 5, 6])
        self.assertEqual(choose(x, 1, 5).tolist(), [0, 3, 4, 5, 7])
        with self.assertRaises(ValueError):
            choose(x, 1, 6)
        self.assertAlmostEqual(rarefied(pd.Series(['a','a','b','']), 2), 8/6)

    def test_tables_from_archive(self):
        tables = audit()
        for name, frame in tables.items():
            expected = pd.read_csv(BASE / 'manuscript' / 'tables' / (name+'.csv'))
            pd.testing.assert_frame_equal(frame, expected, rtol=0, atol=6e-9)
        paired = tables['pairs'].query("split == 'scaffold'")
        self.assertEqual(len(paired), 27)
        self.assertEqual(paired.shared_pos.sum(), 337)
        self.assertTrue((paired.shared_pos + paired.shared_neg == paired.shared).all())
        self.assertEqual(paired.shared.sum(), 534)
        self.assertEqual((paired.shared_pos + paired.gnn_only_pos).sum(), 3 * 171)
        self.assertEqual((paired.shared_pos + paired.rf_only_pos).sum(), 3 * 170)
        self.check_budget_and_caps(tables)
        self.check_examples(tables)

    def check_budget_and_caps(self, tables):
        x = tables['budgets'].query("split == 'scaffold' and k == 50")
        self.assertTrue((x.groupby(['model','split_seed']).cores.mean() <
                         x.groupby(['model','split_seed']).expected_cores.mean()).all())
        caps = tables['caps']
        self.assertTrue((caps.query('cap == 1').hits == caps.query('cap == 1').cores).all())
        self.assertTrue((caps.retained <= 50).all() and (caps.last_rank >= 50).all())
        key = ['split_seed','model','fit_seed']
        ref = x.set_index(key)[['hits','cores']].sort_index()
        pd.testing.assert_frame_equal(ref, caps.query("cap==50").set_index(key)[
            ['hits','cores']].sort_index())
        for _, b in caps.groupby('cap'):
            q = b.set_index(key).sort_index()
            np.testing.assert_array_equal(q.hits, ref.hits - q.removed_hits + q.added_hits)
        two = caps.query('cap==2').groupby('model')[['hits','cores']].sum()
        np.testing.assert_array_equal(two.loc[['gnn','rf']].values, [[139,110],[186,135]])
        delta = caps.query('model=="rf" and cap==2').groupby('split_seed')[
            ['added_hits','removed_hits']].sum()
        self.assertEqual((delta.added_hits-delta.removed_hits).tolist(), [0,28,-12])

    def check_examples(self, tables):
        cases = tables['positive_ranks']
        for split, ids, limits in [(21, [119,238,416], [(5,21),(115,133)]),
                                    (84, [78,261,330,343], [(25,36),(7,18)])]:
            block = cases[(cases.split_seed==split) & cases.row_id.isin(ids)]
            self.assertEqual(len(block), 6*len(ids))
            self.assertEqual(block.key_min_positive_id.nunique(), 1)
            for model, bounds in zip(['gnn','rf'],limits):
                ranks = block[block.model==model]['rank']
                self.assertEqual((ranks.min(),ranks.max()),bounds)
        slots = tables['slots'].query("split_seed==21")
        focus = slots[slots.key_min_test_id.isin([8,2808,1668])]
        self.assertTrue((focus.model=='rf').all())
        self.assertEqual(focus.groupby('fit_seed').size().tolist(),[38,38,42])
        self.assertEqual(focus.groupby('fit_seed').y.sum().tolist(),[1,2,3])


if __name__ == '__main__':
    unittest.main()
