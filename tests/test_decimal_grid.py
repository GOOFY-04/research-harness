import pytest

from harness.benchmarks.decimal_grid import DecimalGrid


def test_retain_csv_spelling_for_exact_wavelength_join():
    grid = DecimalGrid.from_labels(["4.8700040000000001e+02", "400.000", "400.000"])
    assert grid.values == (400., 487.0004)
    assert grid.labels == ("400.000", "4.8700040000000001e+02")
    grid.check(iter(grid.labels))
    for candidate in (grid.labels[:1], grid.labels[::-1], [str(k) for k in grid.values]):
        with pytest.raises(ValueError, match="Output keys"):
            grid.check(candidate)


@pytest.mark.parametrize("labels", [
    [], ["1", "1.00"], ["1.00000000000000000000001", "1"],
    ["nan"], ["0.2 "], ["sNaN"], ["1_000"], ["1e309"], ["1e-9999"], [2.5],
])
def test_ambiguous_or_lossy_coordinates_fail_before_export(labels):
    with pytest.raises(ValueError):
        DecimalGrid.from_labels(labels)
