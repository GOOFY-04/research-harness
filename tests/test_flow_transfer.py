import pytest

np = pytest.importorskip("numpy")
from harness.benchmarks.flow_transfer import transfer_excess


def test_activation_interpolates_between_two_physical_limits():
    bulk = lambda c: 1.5 * np.log(c)
    labels = np.array([100., 100.])
    result = transfer_excess(labels, [50., 5.], [3., 3.], 400., [1., 10., 100.],
                             np.ones(3), [0., .75, 1.], bulk)
    expected = (1 + 2 * np.array([8., np.sqrt(32.), 4.]))**.75
    np.testing.assert_allclose(result, expected)


def test_log_interpolation_uses_both_neighbors_and_positive_excess():
    fn = lambda c: np.log(c)
    levels = [50., 200., 50., 200.]
    rates = [10., 100., 100., 10.]
    rf = [3., 9., 3., 9.]
    estimated = transfer_excess(levels, rates, rf, 100., [15.], [5.], [.3], fn)
    np.testing.assert_allclose(estimated, [5.])
    flat = transfer_excess(levels, rates, np.ones(4)*.95, 200., [15.], [1.], [.3], fn)
    np.testing.assert_allclose(flat, [1.])


def test_unreliable_measurements_and_missing_bulk_coverage_are_rejected():
    args = [[20., 20.], [1., 2.], [2., 2.], 50., [1., 4.], [2., 3.], [.4, .9], np.log]
    for index, bad in ((0, [20]), (1, [1, 1]), (2, [0, 3]), (3, np.inf), (4, [-1, 4]),
                       (5, [np.nan, 2]), (6, [.3, 2]), (7, lambda x: np.nan)):
        with pytest.raises(ValueError):
            transfer_excess(*(args[:index]+[bad]+args[index+1:]))
