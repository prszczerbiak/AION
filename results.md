# Wyniki eksperymentu: Algorytm Genetyczny (GA) vs ML (`MLPClassifier` / Adam)

## Konfiguracja eksperymentu

| Parametr | Algorytm Genetyczny (GA) | Podejście ML (`MLPClassifier`) |
| :--- | :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) | `max_iter=300` epok, `batch_size=64` |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja (`p=0.2, p_g=0.15, σ=0.15`) | Adam (`learning_rate_init=0.01`, backpropagation) |
| Ziarno losowości (`seed`) | `42` | `42` |

## Porównanie główne: GA (500 pokoleń) vs ML (Adam)

| Architektura | Warstwy ukryte | Parametry (geny) | GA Train Acc | GA Test Acc | GA Macro-F1 | GA Czas [s] | ML Train Acc | ML Test Acc | ML Macro-F1 | ML Epoki | ML Czas [s] | Δ Test Acc (GA − ML) | Stosunek czasu (GA / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 75.02% | 68.89% | 0.6197 | 34.63 | 100.00% | 96.67% | 0.9664 | 300 | 1.10 | −27.78 pp | 31.5× |
| `64 → 16 → 10` | 1 | 1210 | 54.63% | 50.28% | 0.3905 | 56.16 | 100.00% | 96.11% | 0.9609 | 138 | 0.75 | −45.83 pp | 75.3× |
| `64 → 32 → 10` | 1 | 2410 | 84.69% | 80.28% | 0.7614 | 96.75 | 100.00% | 97.78% | 0.9776 | 77 | 0.46 | −17.50 pp | 210.7× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 58.18% | 55.56% | 0.4383 | 118.89 | 100.00% | 97.22% | 0.9719 | 72 | 0.58 | −41.67 pp | 205.4× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 48.23% | 45.83% | 0.3180 | 123.93 | 100.00% | 96.94% | 0.9691 | 66 | 0.65 | −51.11 pp | 189.4× |

## Przebieg uczenia GA: najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 19.42% | 57.34% | 67.78% | 69.45% | 74.53% | 74.74% | 75.02% |
| `64 → 16 → 10` | 20.67% | 35.70% | 37.86% | 44.75% | 52.19% | 54.00% | 54.63% |
| `64 → 32 → 10` | 22.13% | 52.54% | 62.91% | 72.44% | 79.61% | 84.34% | 84.69% |
| `64 → 32 → 16 → 10` | 18.93% | 50.80% | 54.49% | 57.83% | 58.18% | 58.18% | 58.18% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 43.77% | 47.11% | 48.23% | 48.23% | 48.23% | 48.23% |

## Przebieg uczenia GA: Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 20.83% | 54.44% | 63.06% | 64.44% | 70.00% | 70.28% | 68.89% |
| `64 → 16 → 10` | 18.61% | 33.06% | 36.11% | 41.94% | 49.17% | 49.44% | 50.28% |
| `64 → 32 → 10` | 22.22% | 49.17% | 59.17% | 70.56% | 74.44% | 78.89% | 80.28% |
| `64 → 32 → 16 → 10` | 20.83% | 48.06% | 51.94% | 55.83% | 55.56% | 55.56% | 55.56% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 41.11% | 44.17% | 45.83% | 45.83% | 45.83% | 45.83% |

## Statystyki populacji GA (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA Best Train | GA Avg Train | GA Worst Train | Luka GA (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 75.02% | 74.25% | 70.01% | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 54.63% | 53.63% | 48.64% | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 84.69% | 83.33% | 80.58% | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 58.18% | 56.54% | 49.34% | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 48.23% | 46.00% | 27.42% | +2.39 pp | +3.06 pp |
