import unittest
from io import StringIO

import numpy as np
import torch
from torch.utils.data import DataLoader

from torchfm.dataset.movielens import MovieLens20MDataset
from torchfm.layer import FeaturesEmbedding


class TestMovieLens(unittest.TestCase):

    def test_embedding_indices(self):
        ratings = StringIO('userId,movieId,rating\n1,3,2.5\n2,1,4.0\n')
        dataset = MovieLens20MDataset(ratings)
        items, targets = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(items.dtype, torch.long)
        self.assertEqual(items.tolist(), [[0, 2], [1, 0]])
        self.assertEqual(targets.tolist(), [0., 1.])

        layer = FeaturesEmbedding(dataset.field_dims, embed_dim=2)
        np.testing.assert_array_equal(layer.offsets, [0, 2])
        self.assertEqual(layer(items).shape, (2, 2, 2))
