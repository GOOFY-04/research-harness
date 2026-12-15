"""Preserve decimal grid keys when evaluating signals in floating point."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite


@dataclass(frozen=True)
class DecimalGrid:
    """Sorted coordinates and their matching source strings for exact CSV joins."""

    values: tuple[float, ...]
    labels: tuple[str, ...]

    @classmethod
    def from_labels(cls, labels):
        """Accept repeated coordinates only when all rows use the same spelling."""
        mapping = {}
        for text in labels:
            if not isinstance(text, str) or not text.isascii() or text != text.strip() or "_" in text:
                raise ValueError("Read coordinate labels as unmodified decimal strings")
            try:
                value = float(Decimal(text))
            except (ValueError, InvalidOperation, OverflowError) as exc:
                raise ValueError("Invalid grid coordinate") from exc
            if not isfinite(value) or (value == 0 and Decimal(text) != 0):
                raise ValueError("Grid coordinate is outside the finite floating point range")
            if mapping.setdefault(value, text) != text:
                raise ValueError("Distinct decimal keys share a floating point coordinate")
        if not mapping:
            raise ValueError("Empty grid")
        values = tuple(sorted(mapping))
        return cls(values, tuple(mapping[v] for v in values))

    def check(self, coordinates):
        """Catch reordered, truncated or rounded keys before joining predictions."""
        if tuple(coordinates) != self.labels:
            raise ValueError("Output keys differ from the complete sorted source grid")
