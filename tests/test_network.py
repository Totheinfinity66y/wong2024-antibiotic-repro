import unittest

import numpy as np
import torch
from chemprop import data, featurizers
from chemprop import nn as cp
from rdkit import Chem

from unified.design import ROOT, load
from unified.network import DMPNN, Packed


class Alignment(unittest.TestCase):
    def test_outputs_and_gradients(self):
        torch.manual_seed(2024)
        encode = featurizers.SimpleMoleculeMolGraphFeaturizer()
        for task in ("esol", "wong"):
            folder = ROOT / "runs/design"
            df = load(folder, task)
            index = np.array([1, 17, 3, len(df) - 1, 0, 82, 54])
            batch = data.BatchMolGraph([encode(Chem.MolFromSmiles(df.smiles[i])) for i in index])
            pack = Packed(folder / f"{task}.npz", "cpu")
            graph = pack(index)
            for x, y in zip(
                graph[:5], [batch.V, batch.E, batch.edge_index, batch.rev_edge_index, batch.batch]
            ):
                self.assertTrue(torch.equal(x, y))
            for head in (cp.RegressionFFN, cp.BinaryClassificationFFN):
                reference = cp.BondMessagePassing(depth=3, d_h=300)
                agg = cp.NormAggregation(norm=100)
                ff = head(input_dim=300, n_layers=1)
                test = DMPNN()
                self.assertEqual(sum(p.numel() for p in test.parameters()), 318301)
                for layer in ["W_i", "W_h", "W_o"]:
                    getattr(test, layer).load_state_dict(getattr(reference, layer).state_dict())
                test.head[0].load_state_dict(ff.ffn[0][-1].state_dict())
                test.head[2].load_state_dict(ff.ffn[-1][-1].state_dict())
                z = agg(reference(batch), batch.batch)
                y = (ff.train_step(z) if head == cp.BinaryClassificationFFN else ff(z)).flatten()
                y_test = test(graph)
                torch.testing.assert_close(z, test.encode(graph), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(y, y_test, rtol=1e-5, atol=1e-6)
                y.sum().backward()
                y_test.sum().backward()
                for a, b in zip(
                    [*reference.parameters(), *ff.ffn.parameters()], test.parameters(), strict=True
                ):
                    torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=2e-6)
