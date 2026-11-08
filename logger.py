from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

HEADER = ["nr_pokolenia", "najlepsza_ocena", "srednia_ocen", "najgorsza_ocena"]


class RunLogger:
    """Zapisuje statystyki (best/avg/worst) dla każdej generacji/iteracji.

    Format CSV: <nr_pokolenia;najlepsza_ocena;srednia_ocen;najgorsza_ocena>
    """

    def __init__(self):
        self.rows: list[tuple[int, float, float, float]] = []

    def log(self, generation: int, fitnesses: Iterable[float]) -> None:
        values = [f for f in fitnesses if f is not None]
        if not values:
            return
        self.rows.append(
            (generation, max(values), sum(values) / len(values), min(values))
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(HEADER)
            writer.writerows(self.rows)
        return path

    @property
    def best(self) -> float | None:
        return max((r[1] for r in self.rows), default=None)
