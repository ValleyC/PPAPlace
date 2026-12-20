import os
import tempfile
import unittest

import numpy as np

from ppaplace.data import (
    _oriented_sizes_def,
    _transform_offsets_def,
    parse_placement_state,
)
from ppaplace.features import compute_mixed_size_spatial_grid


class MixedSizeFeatureTest(unittest.TestCase):
    def test_orientation_transforms(self):
        offsets = np.repeat([[2.0, 3.0]], 8, axis=0)
        codes = np.arange(8, dtype=np.int8)
        observed = _transform_offsets_def(offsets, codes)
        expected = np.array([
            [2.0, 3.0],
            [-2.0, -3.0],
            [-2.0, 3.0],
            [2.0, -3.0],
            [-3.0, 2.0],
            [3.0, -2.0],
            [3.0, 2.0],
            [-3.0, -2.0],
        ])
        np.testing.assert_array_equal(observed, expected)

        sizes = np.repeat([[10.0, 20.0]], 8, axis=0)
        oriented = _oriented_sizes_def(sizes, codes)
        np.testing.assert_array_equal(
            oriented[:4], np.repeat([[10.0, 20.0]], 4, axis=0))
        np.testing.assert_array_equal(
            oriented[4:], np.repeat([[20.0, 10.0]], 4, axis=0))

    def test_candidate_component_and_pin_positions(self):
        circuit = {
            '_component_names': ['macro0', 'cell0'],
            '_component_types': ['BLOCK', 'CELL'],
            '_component_sizes_def': np.array(
                [[20.0, 10.0], [4.0, 2.0]]),
            '_component_is_macro': np.array([True, False]),
            '_macro_component_indices': np.array([0], dtype=np.int32),
            '_macro_nets_def': [[(0, 2.0, 3.0)]],
            '_full_net_pin_component_indices': np.array(
                [0, 1], dtype=np.int32),
            '_full_net_pin_offsets_def': np.array(
                [[2.0, 3.0], [1.0, 0.0]]),
            '_full_net_pin_static_positions_def': np.full(
                (2, 2), np.nan),
            '_full_net_ids': np.array([0, 0], dtype=np.int32),
            '_full_net_count': 1,
            '_norm_bbox': (0.0, 0.0, 100.0, 100.0),
        }
        text = """VERSION 5.8 ;
COMPONENTS 2 ;
- macro0 BLOCK
  + FIXED ( 10 20 ) W ;
- cell0 CELL + PLACED ( 40 50 ) FN ;
END COMPONENTS
END DESIGN
"""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'candidate.def')
            with open(path, 'w', encoding='utf-8') as stream:
                stream.write(text)
            placement = parse_placement_state(path, circuit)
            from ppaplace.legalize import legalize_dreamplace_output
            circuit.update(_macro_names=['macro0'], _def_units=1000,
                           _pre_place_def='/unused/reference/with/old/guides.def')
            output = os.path.join(directory, 'legalized.def')
            result = legalize_dreamplace_output(path, circuit, output)
            self.assertTrue(result['success'])
            restored = parse_placement_state(output, circuit)
            np.testing.assert_allclose(restored['macro_positions'], placement['macro_positions'])
            np.testing.assert_array_equal(restored['component_orientations'], placement['component_orientations'])
            np.testing.assert_array_equal(restored['component_positions'][1:], placement['component_positions'][1:])

        # W swaps the macro's 20x10 base size to a 10x20 placed bbox.
        np.testing.assert_allclose(
            placement['macro_positions'][0], [-0.7, -0.4])
        np.testing.assert_allclose(
            placement['macro_sizes'][0], [0.2, 0.4])
        # Macro pin W transform: (2, 3) -> (-3, 2), added to (15, 30).
        np.testing.assert_allclose(
            placement['pin_positions'][0], [-0.76, -0.36])
        # Cell pin FN transform: (1, 0) -> (-1, 0), added to (42, 51).
        np.testing.assert_allclose(
            placement['pin_positions'][1], [-0.18, 0.02])
        self.assertEqual(
            placement['component_statuses'], ['FIXED', 'PLACED'])
        self.assertEqual(
            placement['macro_def_fixed_record_count'], 1)

    def test_mixed_grid_is_bounded_and_candidate_specific(self):
        base = {
            'component_positions': np.array(
                [[-0.4, -0.4], [0.4, 0.4]], dtype=np.float32),
            'component_sizes': np.array(
                [[0.03, 0.03], [0.4, 0.4]], dtype=np.float32),
            'component_is_macro': np.array([False, True]),
            'pin_positions': np.array(
                [[-0.4, -0.4], [0.4, 0.4]], dtype=np.float32),
            'pin_net_ids': np.array([0, 0], dtype=np.int32),
            'net_count': 1,
        }
        moved = dict(base)
        moved['component_positions'] = base['component_positions'].copy()
        moved['component_positions'][0] = [0.1, -0.2]
        moved['pin_positions'] = base['pin_positions'].copy()
        moved['pin_positions'][0] = [0.1, -0.2]

        first = compute_mixed_size_spatial_grid(base)
        second = compute_mixed_size_spatial_grid(moved)
        self.assertEqual(first.shape, (5, 64, 64))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)
        self.assertFalse(np.array_equal(first, second))
        self.assertGreater(
            float(np.abs(first[0] - second[0]).sum()), 0.0)
        self.assertGreater(
            float(np.abs(first[1] - second[1]).sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
