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

---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 1 (tylko neuron startowy)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową (`mutate_nn_gradient`) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa podsieci (`p=0.2, max_connections=32, lr=0.01, max_search_nodes=50`) |
| Ziarno losowości (`seed`) | `42` |

> **Uwaga dot. architektury `64 → 10`:** operator `mutate_nn_gradient` wymaga co najmniej jednego neuronu w warstwie ukrytej (`ValueError: Gradient mutation requires at least one hidden neuron`), dlatego dla sieci bez warstw ukrytych test nie jest możliwy (`N/D`).

## Porównanie główne: GA (mutacja gradientowa, 500 pokoleń) vs GA (mutacja pierwsza) i ML (Adam)

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad) Train Acc | GA (grad) Test Acc | GA (grad) Macro-F1 | GA (grad) Czas [s] | Δ Test Acc (GA grad − GA 1) | Δ Test Acc (GA grad − ML) | Stosunek czasu (GA grad / GA 1) | Stosunek czasu (GA grad / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 27.91% | 28.06% | 0.1661 | 221.56 | −22.22 pp | −68.06 pp | 3.95× | 295.4× |
| `64 → 32 → 10` | 1 | 2410 | 37.23% | 38.89% | 0.2936 | 486.80 | −41.39 pp | −58.89 pp | 5.03× | 1058.3× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 32.99% | 30.56% | 0.2233 | 511.06 | −25.00 pp | −66.67 pp | 4.30× | 881.1× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 21.09% | 19.72% | 0.1119 | 534.63 | −26.11 pp | −77.22 pp | 4.31× | 822.5× |

## Przebieg uczenia GA (mutacja gradientowa): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 27.91% | 27.91% | 27.91% | 27.91% | 27.91% | 27.91% |
| `64 → 32 → 10` | 22.13% | 37.23% | 37.23% | 37.23% | 37.23% | 37.23% | 37.23% |
| `64 → 32 → 16 → 10` | 18.93% | 32.99% | 32.99% | 32.99% | 32.99% | 32.99% | 32.99% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 21.02% | 21.09% | 21.09% | 21.09% | 21.09% | 21.09% |

## Przebieg uczenia GA (mutacja gradientowa): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% |
| `64 → 32 → 10` | 22.22% | 38.89% | 38.89% | 38.89% | 38.89% | 38.89% | 38.89% |
| `64 → 32 → 16 → 10` | 20.83% | 30.56% | 30.56% | 30.56% | 30.56% | 30.56% | 30.56% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 19.72% | 19.72% | 19.72% | 19.72% | 19.72% | 19.72% |

## Statystyki populacji GA z mutacją gradientową (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad) Best Train | GA (grad) Avg Train | GA (grad) Worst Train | Luka GA grad (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 27.91% | 27.91% | 27.91% | −0.15 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 37.23% | 37.23% | 37.23% | −1.66 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 32.99% | 32.98% | 32.85% | +2.43 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 21.09% | 21.09% | 21.09% | +1.36 pp | +2.39 pp | +3.06 pp |


---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 2 (cała podsieć)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową całej podsieci (`mutate_nn_gradient`) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa **całej podsieci** (`p=0.2, max_connections=32, lr=0.01, max_search_nodes=50`) |
| Zakres aktualizacji | Wszystkie aktywne w masce krawędzie w każdej warstwie wyznaczonej podsieci (biasy i wagi poza maską bez zmian) |
| Ziarno losowości (`seed`) | `42` |



## Porównanie główne: GA (mutacja gradientowa — cała podsieć, 500 pokoleń) vs wariant 1, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad v2) Train Acc | GA (grad v2) Test Acc | GA (grad v2) Macro-F1 | GA (grad v2) Czas [s] | Δ Test Acc (v2 − v1) | Δ Test Acc (v2 − GA 1) | Δ Test Acc (v2 − ML) | Stosunek czasu (v2 / GA 1) | Stosunek czasu (v2 / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 27.91% | 28.06% | 0.1661 | 241.65 | +0.00 pp | −22.22 pp | −68.06 pp | 4.30× | 322.2× |
| `64 → 32 → 10` | 1 | 2410 | 37.44% | 39.17% | 0.2960 | 460.53 | +0.28 pp | −41.11 pp | −58.61 pp | 4.76× | 1001.1× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 32.92% | 30.00% | 0.2201 | 517.04 | −0.56 pp | −25.56 pp | −67.22 pp | 4.35× | 891.4× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 21.57% | 20.83% | 0.1245 | 591.49 | +1.11 pp | −25.00 pp | −76.11 pp | 4.77× | 910.0× |

## Przebieg uczenia GA (mutacja gradientowa — cała podsieć): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 27.91% | 27.91% | 27.91% | 27.91% | 27.91% | 27.91% |
| `64 → 32 → 10` | 22.13% | 37.44% | 37.44% | 37.44% | 37.44% | 37.44% | 37.44% |
| `64 → 32 → 16 → 10` | 18.93% | 32.85% | 32.85% | 32.92% | 32.92% | 32.92% | 32.92% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 21.22% | 21.22% | 21.22% | 21.22% | 21.22% | 21.57% |

## Przebieg uczenia GA (mutacja gradientowa — cała podsieć): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% |
| `64 → 32 → 10` | 22.22% | 39.17% | 39.17% | 39.17% | 39.17% | 39.17% | 39.17% |
| `64 → 32 → 16 → 10` | 20.83% | 30.00% | 30.00% | 30.00% | 30.00% | 30.00% | 30.00% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 20.00% | 20.00% | 20.00% | 20.00% | 20.00% | 20.83% |

## Statystyki populacji GA z mutacją gradientową całej podsieci (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad v2) Best Train | GA (grad v2) Avg Train | GA (grad v2) Worst Train | Luka GA grad v2 (Train − Test) | Luka GA grad v1 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 27.91% | 27.91% | 27.91% | −0.15 pp | −0.15 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 37.44% | 37.44% | 37.37% | −1.73 pp | −1.66 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 32.92% | 32.91% | 32.85% | +2.92 pp | +2.43 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 21.57% | 21.57% | 21.50% | +0.74 pp | +1.36 pp | +2.39 pp | +3.06 pp |



---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 3 (cała podsieć, `lr=1.0`)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową całej podsieci (`mutate_nn_gradient`, `lr=1.0`) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa **całej podsieci** (`p=0.2, max_connections=32, lr=1.0, max_search_nodes=50`) |
| Zakres aktualizacji | Wszystkie aktywne w masce krawędzie w każdej warstwie wyznaczonej podsieci (biasy i wagi poza maską bez zmian) |
| Ziarno losowości (`seed`) | `42` |



## Porównanie główne: GA (mutacja gradientowa — cała podsieć, `lr=1.0`, 500 pokoleń) vs wariant 2, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad v3) Train Acc | GA (grad v3) Test Acc | GA (grad v3) Macro-F1 | GA (grad v3) Czas [s] | Δ Test Acc (v3 − v2) | Δ Test Acc (v3 − GA 1) | Δ Test Acc (v3 − ML) | Stosunek czasu (v3 / GA 1) | Stosunek czasu (v3 / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 28.11% | 28.06% | 0.1686 | 231.50 | +0.00 pp | −22.22 pp | −68.06 pp | 4.12× | 308.7× |
| `64 → 32 → 10` | 1 | 2410 | 31.32% | 31.11% | 0.2411 | 435.46 | −8.06 pp | −49.17 pp | −66.67 pp | 4.50× | 946.7× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 34.31% | 33.33% | 0.2339 | 544.37 | +3.33 pp | −22.22 pp | −63.89 pp | 4.58× | 938.6× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 24.43% | 23.61% | 0.1388 | 550.58 | +2.78 pp | −22.22 pp | −73.33 pp | 4.44× | 847.0× |

## Przebieg uczenia GA (mutacja gradientowa — cała podsieć, `lr=1.0`): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 28.11% | 28.11% | 28.11% | 28.11% | 28.11% | 28.11% |
| `64 → 32 → 10` | 22.13% | 31.25% | 31.32% | 31.32% | 31.32% | 31.32% | 31.32% |
| `64 → 32 → 16 → 10` | 18.93% | 34.17% | 34.17% | 34.17% | 34.17% | 34.31% | 34.31% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 24.43% | 24.43% | 24.43% | 24.43% | 24.43% | 24.43% |

## Przebieg uczenia GA (mutacja gradientowa — cała podsieć, `lr=1.0`): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% | 28.06% |
| `64 → 32 → 10` | 22.22% | 31.11% | 31.11% | 31.11% | 31.11% | 31.11% | 31.11% |
| `64 → 32 → 16 → 10` | 20.83% | 32.78% | 32.78% | 32.78% | 32.78% | 33.33% | 33.33% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 23.61% | 23.61% | 23.61% | 23.61% | 23.61% | 23.61% |

## Statystyki populacji GA z mutacją gradientową całej podsieci, `lr=1.0` (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad v3) Best Train | GA (grad v3) Avg Train | GA (grad v3) Worst Train | Luka GA grad v3 (Train − Test) | Luka GA grad v2 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 28.11% | 28.11% | 28.04% | +0.06 pp | −0.15 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 31.32% | 31.31% | 30.97% | +0.20 pp | −1.73 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 34.31% | 34.29% | 33.82% | +0.97 pp | +2.92 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 24.43% | 24.38% | 22.76% | +0.81 pp | +0.74 pp | +2.39 pp | +3.06 pp |



---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 4 (cała podsieć, `max_connections=128`, `max_search_nodes=200`, `lr=1.0`)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową całej podsieci (`mutate_nn_gradient`, v4) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa **całej podsieci** (`p=0.2, max_connections=128, lr=1.0, max_search_nodes=200`) |
| Zakres aktualizacji | Wszystkie aktywne w masce krawędzie w każdej warstwie wyznaczonej podsieci (biasy i wagi poza maską bez zmian) |
| Optymalizacja wyszukiwania | Zoptymalizowane `_can_complete` w `ga/subnetwork.py`  |
| Ziarno losowości (`seed`) | `42` |


## Porównanie główne: GA (mutacja gradientowa v4, 500 pokoleń) vs wariant 3, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad v4) Train Acc | GA (grad v4) Test Acc | GA (grad v4) Macro-F1 | GA (grad v4) Czas [s] | Δ Test Acc (v4 − v3) | Δ Test Acc (v4 − GA 1) | Δ Test Acc (v4 − ML) | Stosunek czasu (v4 / GA 1) | Stosunek czasu (v4 / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 25.61% | 23.06% | 0.1220 | 175.95 | −5.00 pp | −27.22 pp | −73.06 pp | 3.13× | 234.6× |
| `64 → 32 → 10` | 1 | 2410 | 37.02% | 35.83% | 0.2844 | 255.95 | +4.72 pp | −44.44 pp | −61.94 pp | 2.65× | 556.4× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 25.40% | 23.61% | 0.1449 | 264.59 | −9.72 pp | −31.94 pp | −73.61 pp | 2.23× | 456.2× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 22.83% | 21.94% | 0.1322 | 269.43 | −1.67 pp | −23.89 pp | −75.00 pp | 2.17× | 414.5× |

## Przebieg uczenia GA (mutacja gradientowa v4): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 25.61% | 25.61% | 25.61% | 25.61% | 25.61% | 25.61% |
| `64 → 32 → 10` | 22.13% | 37.02% | 37.02% | 37.02% | 37.02% | 37.02% | 37.02% |
| `64 → 32 → 16 → 10` | 18.93% | 25.40% | 25.40% | 25.40% | 25.40% | 25.40% | 25.40% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 22.83% | 22.83% | 22.83% | 22.83% | 22.83% | 22.83% |

## Przebieg uczenia GA (mutacja gradientowa v4): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 23.06% | 23.06% | 23.06% | 23.06% | 23.06% | 23.06% |
| `64 → 32 → 10` | 22.22% | 35.83% | 35.83% | 35.83% | 35.83% | 35.83% | 35.83% |
| `64 → 32 → 16 → 10` | 20.83% | 23.61% | 23.61% | 23.61% | 23.61% | 23.61% | 23.61% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 21.94% | 21.94% | 21.94% | 21.94% | 21.94% | 21.94% |

## Statystyki populacji GA z mutacją gradientową v4 (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad v4) Best Train | GA (grad v4) Avg Train | GA (grad v4) Worst Train | Luka GA grad v4 (Train − Test) | Luka GA grad v3 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 25.61% | 25.59% | 25.47% | +2.55 pp | +0.06 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 37.02% | 36.97% | 34.59% | +1.19 pp | +0.20 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 25.40% | 25.37% | 24.98% | +1.79 pp | +0.97 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 22.83% | 22.67% | 20.46% | +0.88 pp | +0.81 pp | +2.39 pp | +3.06 pp |

## Obserwacje (wariant 4: `max_connections=128, max_search_nodes=200, lr=1.0` vs wariant 3)

---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 5 (pełny forward pass, maskowana aktualizacja podsieci, `max_connections=128`, `max_search_nodes=200`, `lr=1.0`)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową — pełny forward pass (`mutate_nn_gradient`, v5) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa (`p=0.2, max_connections=128, lr=1.0, max_search_nodes=200`) |
| Propagacja i aktualizacja | Forward i backward pass na **pełnej sieci** (bez zerowania wag); aktualizacja wyłącznie wag aktywnych w masce podsieci (biasy i wagi poza maską bez zmian) |
| Ziarno losowości (`seed`) | `42` |


## Porównanie główne: GA (mutacja gradientowa v5 — pełny forward pass, 500 pokoleń) vs wariant 4, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad v5) Train Acc | GA (grad v5) Test Acc | GA (grad v5) Macro-F1 | GA (grad v5) Czas [s] | Δ Test Acc (v5 − v4) | Δ Test Acc (v5 − GA 1) | Δ Test Acc (v5 − ML) | Stosunek czasu (v5 / GA 1) | Stosunek czasu (v5 / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 73.42% | 67.50% | 0.6736 | 135.55 | +44.44 pp | +17.22 pp | −28.61 pp | 2.41× | 180.7× |
| `64 → 32 → 10` | 1 | 2410 | 47.88% | 46.94% | 0.4545 | 213.82 | +11.11 pp | −33.33 pp | −50.83 pp | 2.21× | 464.8× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 26.65% | 27.22% | 0.1919 | 298.64 | +3.61 pp | −28.33 pp | −70.00 pp | 2.51× | 514.9× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 27.28% | 25.00% | 0.1379 | 276.95 | +3.06 pp | −20.83 pp | −71.94 pp | 2.23× | 426.1× |

## Przebieg uczenia GA (mutacja gradientowa v5): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 69.38% | 73.42% | 73.42% | 73.42% | 73.42% | 73.42% |
| `64 → 32 → 10` | 22.13% | 47.88% | 47.88% | 47.88% | 47.88% | 47.88% | 47.88% |
| `64 → 32 → 16 → 10` | 18.93% | 26.65% | 26.65% | 26.65% | 26.65% | 26.65% | 26.65% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 27.28% | 27.28% | 27.28% | 27.28% | 27.28% | 27.28% |

## Przebieg uczenia GA (mutacja gradientowa v5): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 64.17% | 67.50% | 67.50% | 67.50% | 67.50% | 67.50% |
| `64 → 32 → 10` | 22.22% | 46.94% | 46.94% | 46.94% | 46.94% | 46.94% | 46.94% |
| `64 → 32 → 16 → 10` | 20.83% | 27.22% | 27.22% | 27.22% | 27.22% | 27.22% | 27.22% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 25.00% | 25.00% | 25.00% | 25.00% | 25.00% | 25.00% |

## Statystyki populacji GA z mutacją gradientową v5 (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad v5) Best Train | GA (grad v5) Avg Train | GA (grad v5) Worst Train | Luka GA grad v5 (Train − Test) | Luka GA grad v4 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 73.42% | 73.35% | 73.00% | +5.92 pp | +2.55 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 47.88% | 47.75% | 46.97% | +0.93 pp | +1.19 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 26.65% | 26.05% | 20.60% | −0.57 pp | +1.79 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 27.28% | 24.47% | 12.94% | +2.28 pp | +0.88 pp | +2.39 pp | +3.06 pp |


---

# Wyniki eksperymentu: Algorytm Genetyczny z mutacją gradientową — wariant 6 (pełny forward pass, `max_connections=128`, `max_search_nodes=200`, `lr=0.05`)

## Konfiguracja eksperymentu

| Parametr | GA z mutacją gradientową — pełny forward pass (`mutate_nn_gradient`, v6) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Budżet treningu | 500 pokoleń × 100 osobników (50 000 ocen) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, BLX-α (`p=0.7, α=0.1`), mutacja gradientowa (`p=0.2, max_connections=128, lr=0.05, max_search_nodes=200`) |
| Propagacja i aktualizacja | Forward i backward pass na **pełnej sieci** (bez zerowania wag); aktualizacja wyłącznie wag aktywnych w masce podsieci (biasy i wagi poza maską bez zmian) |
| Ziarno losowości (`seed`) | `42` |



## Porównanie główne: GA (mutacja gradientowa v6 — pełny forward pass, `lr=0.05`, 500 pokoleń) vs wariant 5, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (grad v6) Train Acc | GA (grad v6) Test Acc | GA (grad v6) Macro-F1 | GA (grad v6) Czas [s] | Δ Test Acc (v6 − v5) | Δ Test Acc (v6 − GA 1) | Δ Test Acc (v6 − ML) | Stosunek czasu (v6 / GA 1) | Stosunek czasu (v6 / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 1 | 1210 | 29.37% | 28.33% | 0.1615 | 140.20 | −39.17 pp | −21.94 pp | −67.78 pp | 2.50× | 186.9× |
| `64 → 32 → 10` | 1 | 2410 | 35.98% | 35.83% | 0.2693 | 228.39 | −11.11 pp | −44.44 pp | −61.94 pp | 2.36× | 496.5× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 32.43% | 25.83% | 0.1887 | 296.50 | −1.39 pp | −29.72 pp | −71.39 pp | 2.49× | 511.2× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 26.79% | 25.00% | 0.1477 | 304.61 | +0.00 pp | −20.83 pp | −71.94 pp | 2.46× | 468.6× |

## Przebieg uczenia GA (mutacja gradientowa v6): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 20.67% | 29.37% | 29.37% | 29.37% | 29.37% | 29.37% | 29.37% |
| `64 → 32 → 10` | 22.13% | 35.98% | 35.98% | 35.98% | 35.98% | 35.98% | 35.98% |
| `64 → 32 → 16 → 10` | 18.93% | 32.43% | 32.43% | 32.43% | 32.43% | 32.43% | 32.43% |
| `64 → 32 → 16 → 8 → 10` | 21.02% | 26.79% | 26.79% | 26.79% | 26.79% | 26.79% | 26.79% |

## Przebieg uczenia GA (mutacja gradientowa v6): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | N/D | N/D |
| `64 → 16 → 10` | 18.61% | 28.33% | 28.33% | 28.33% | 28.33% | 28.33% | 28.33% |
| `64 → 32 → 10` | 22.22% | 35.83% | 35.83% | 35.83% | 35.83% | 35.83% | 35.83% |
| `64 → 32 → 16 → 10` | 20.83% | 25.83% | 25.83% | 25.83% | 25.83% | 25.83% | 25.83% |
| `64 → 32 → 16 → 8 → 10` | 19.72% | 25.00% | 25.00% | 25.00% | 25.00% | 25.00% | 25.00% |

## Statystyki populacji GA z mutacją gradientową v6 (Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (grad v6) Best Train | GA (grad v6) Avg Train | GA (grad v6) Worst Train | Luka GA grad v6 (Train − Test) | Luka GA grad v5 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | N/D | N/D | N/D | N/D | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 29.37% | 29.35% | 29.16% | +1.03 pp | +5.92 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 35.98% | 35.96% | 35.84% | +0.14 pp | +0.93 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 32.43% | 32.35% | 31.73% | +6.60 pp | −0.57 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 26.79% | 26.70% | 25.61% | +1.79 pp | +2.28 pp | +2.39 pp | +3.06 pp |









---

# Wyniki eksperymentu: GA z inicjalizacją backpropagation (3 epoki) i samym krzyżowaniem podsieci

## Konfiguracja eksperymentu

| Parametr | GA (bp 3ep + podsieć) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Inicjalizacja populacji | `initialization_nn_backprop` (`epochs=3`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`) |
| Budżet treningu | 500 pokoleń × 100 osobników + 300 epok backprop na starcie (szczegóły w tabeli budżetu poniżej) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, spójne krzyżowanie podsieci `crossover_nn_subnetwork` (`p=0.7, α=0.1, max_connections=128, max_search_nodes=200`), **brak mutacji** (`mutation_function=None`) |
| Ziarno losowości (`seed`) | `42` |

## Porównanie główne: GA (bp 3ep + podsieć) (500 pokoleń) vs grad v6, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (bp 3ep + podsieć) Train Acc | GA (bp 3ep + podsieć) Test Acc | GA (bp 3ep + podsieć) Macro-F1 | GA (bp 3ep + podsieć) Czas [s] | Δ Test Acc (nowy − grad v6) | Δ Test Acc (nowy − GA 1) | Δ Test Acc (nowy − ML) | Stosunek czasu (nowy / GA 1) | Stosunek czasu (nowy / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 93.46% | 91.67% | 0.9159 | 37.40 | N/D | +22.78 pp | −5.00 pp | 1.08× | 34.0× |
| `64 → 16 → 10` | 1 | 1210 | 94.36% | 93.61% | 0.9351 | 327.00 | +65.28 pp | +43.33 pp | −2.50 pp | 5.82× | 436.0× |
| `64 → 32 → 10` | 1 | 2410 | 95.89% | 94.72% | 0.9463 | 430.35 | +58.89 pp | +14.44 pp | −3.06 pp | 4.45× | 935.5× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 94.71% | 92.50% | 0.9232 | 589.06 | +66.67 pp | +36.94 pp | −4.72 pp | 4.95× | 1015.6× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 89.91% | 87.78% | 0.8743 | 612.78 | +62.78 pp | +41.95 pp | −9.16 pp | 4.94× | 942.7× |

## Budżet operacyjny (GA (bp 3ep + podsieć))

| Architektura | Epoki backprop (init) | Oceny fitness (forward) | Wywołania krzyżowania | Wywołania mutacji | Ekwiwalent przejść forward (`evals + 3×backprop`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 300 | 33146 | 24000 | 0 | 34046 |
| `64 → 16 → 10` | 300 | 33389 | 24000 | 0 | 34289 |
| `64 → 32 → 10` | 300 | 33339 | 24000 | 0 | 34239 |
| `64 → 32 → 16 → 10` | 300 | 33306 | 24000 | 0 | 34206 |
| `64 → 32 → 16 → 8 → 10` | 300 | 33394 | 24000 | 0 | 34294 |

## Przebieg uczenia (GA (bp 3ep + podsieć)): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 92.97% | 93.46% | 93.46% | 93.46% | 93.46% | 93.46% | 93.46% |
| `64 → 16 → 10` | 93.74% | 94.36% | 94.36% | 94.36% | 94.36% | 94.36% | 94.36% |
| `64 → 32 → 10` | 95.82% | 95.89% | 95.89% | 95.89% | 95.89% | 95.89% | 95.89% |
| `64 → 32 → 16 → 10` | 94.71% | 94.71% | 94.71% | 94.71% | 94.71% | 94.71% | 94.71% |
| `64 → 32 → 16 → 8 → 10` | 89.91% | 89.91% | 89.91% | 89.91% | 89.91% | 89.91% | 89.91% |

## Przebieg uczenia (GA (bp 3ep + podsieć)): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 91.94% | 91.67% | 91.67% | 91.67% | 91.67% | 91.67% | 91.67% |
| `64 → 16 → 10` | 92.50% | 93.61% | 93.61% | 93.61% | 93.61% | 93.61% | 93.61% |
| `64 → 32 → 10` | 94.72% | 94.72% | 94.72% | 94.72% | 94.72% | 94.72% | 94.72% |
| `64 → 32 → 16 → 10` | 92.50% | 92.50% | 92.50% | 92.50% | 92.50% | 92.50% | 92.50% |
| `64 → 32 → 16 → 8 → 10` | 87.78% | 87.78% | 87.78% | 87.78% | 87.78% | 87.78% | 87.78% |

## Statystyki populacji (GA (bp 3ep + podsieć), Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (bp 3ep + podsieć) Best Train | GA (bp 3ep + podsieć) Avg Train | GA (bp 3ep + podsieć) Worst Train | Luka nowy (Train − Test) | Luka grad v6 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 93.46% | 93.46% | 93.46% | +1.79 pp | N/D | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 94.36% | 94.36% | 94.36% | +0.75 pp | +1.03 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 95.89% | 95.89% | 95.89% | +1.17 pp | +0.14 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 94.71% | 94.71% | 94.71% | +2.21 pp | +6.60 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 89.91% | 89.91% | 89.91% | +2.13 pp | +1.79 pp | +2.39 pp | +3.06 pp |

---

# Wyniki eksperymentu: GA z inicjalizacją backpropagation (1 epoka) i samym krzyżowaniem podsieci

## Konfiguracja eksperymentu

| Parametr | GA (bp 1ep + podsieć) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Inicjalizacja populacji | `initialization_nn_backprop` (`epochs=1`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`) |
| Budżet treningu | 500 pokoleń × 100 osobników + 100 epok backprop na starcie (szczegóły w tabeli budżetu poniżej) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, spójne krzyżowanie podsieci `crossover_nn_subnetwork` (`p=0.7, α=0.1, max_connections=128, max_search_nodes=200`), **brak mutacji** (`mutation_function=None`) |
| Ziarno losowości (`seed`) | `42` |

## Porównanie główne: GA (bp 1ep + podsieć) (500 pokoleń) vs bp 3ep, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (bp 1ep + podsieć) Train Acc | GA (bp 1ep + podsieć) Test Acc | GA (bp 1ep + podsieć) Macro-F1 | GA (bp 1ep + podsieć) Czas [s] | Δ Test Acc (nowy − bp 3ep) | Δ Test Acc (nowy − GA 1) | Δ Test Acc (nowy − ML) | Stosunek czasu (nowy / GA 1) | Stosunek czasu (nowy / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 91.23% | 90.28% | 0.9021 | 27.06 | −1.39 pp | +21.39 pp | −6.39 pp | 0.78× | 24.6× |
| `64 → 16 → 10` | 1 | 1210 | 88.17% | 85.56% | 0.8519 | 316.08 | −8.06 pp | +35.28 pp | −10.55 pp | 5.63× | 421.4× |
| `64 → 32 → 10` | 1 | 2410 | 89.56% | 87.22% | 0.8702 | 472.90 | −7.50 pp | +6.94 pp | −10.56 pp | 4.89× | 1028.0× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 81.56% | 77.22% | 0.7512 | 631.49 | −15.28 pp | +21.66 pp | −20.00 pp | 5.31× | 1088.8× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 64.58% | 64.44% | 0.6382 | 626.46 | −23.33 pp | +18.61 pp | −32.50 pp | 5.05× | 963.8× |

## Budżet operacyjny (GA (bp 1ep + podsieć))

| Architektura | Epoki backprop (init) | Oceny fitness (forward) | Wywołania krzyżowania | Wywołania mutacji | Ekwiwalent przejść forward (`evals + 3×backprop`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 100 | 33167 | 24000 | 0 | 33467 |
| `64 → 16 → 10` | 100 | 33363 | 24000 | 0 | 33663 |
| `64 → 32 → 10` | 100 | 33394 | 24000 | 0 | 33694 |
| `64 → 32 → 16 → 10` | 100 | 33320 | 24000 | 0 | 33620 |
| `64 → 32 → 16 → 8 → 10` | 100 | 33367 | 24000 | 0 | 33667 |

## Przebieg uczenia (GA (bp 1ep + podsieć)): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 89.42% | 91.23% | 91.23% | 91.23% | 91.23% | 91.23% | 91.23% |
| `64 → 16 → 10` | 87.54% | 88.17% | 88.17% | 88.17% | 88.17% | 88.17% | 88.17% |
| `64 → 32 → 10` | 89.56% | 89.56% | 89.56% | 89.56% | 89.56% | 89.56% | 89.56% |
| `64 → 32 → 16 → 10` | 79.33% | 81.56% | 81.56% | 81.56% | 81.56% | 81.56% | 81.56% |
| `64 → 32 → 16 → 8 → 10` | 58.52% | 64.58% | 64.58% | 64.58% | 64.58% | 64.58% | 64.58% |

## Przebieg uczenia (GA (bp 1ep + podsieć)): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 90.83% | 90.28% | 90.28% | 90.28% | 90.28% | 90.28% | 90.28% |
| `64 → 16 → 10` | 83.89% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% |
| `64 → 32 → 10` | 87.22% | 87.22% | 87.22% | 87.22% | 87.22% | 87.22% | 87.22% |
| `64 → 32 → 16 → 10` | 73.89% | 77.22% | 77.22% | 77.22% | 77.22% | 77.22% | 77.22% |
| `64 → 32 → 16 → 8 → 10` | 55.28% | 64.44% | 64.44% | 64.44% | 64.44% | 64.44% | 64.44% |

## Statystyki populacji (GA (bp 1ep + podsieć), Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (bp 1ep + podsieć) Best Train | GA (bp 1ep + podsieć) Avg Train | GA (bp 1ep + podsieć) Worst Train | Luka nowy (Train − Test) | Luka bp 3ep (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 91.23% | 91.23% | 91.23% | +0.95 pp | +1.79 pp | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 88.17% | 88.17% | 88.17% | +2.61 pp | +0.75 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 89.56% | 89.56% | 89.56% | +2.34 pp | +1.17 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 81.56% | 81.56% | 81.56% | +4.34 pp | +2.21 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 64.58% | 64.58% | 64.58% | +0.13 pp | +2.13 pp | +2.39 pp | +3.06 pp |

---

# Wyniki eksperymentu: GA z inicjalizacją backpropagation (1 epoka), krzyżowaniem podsieci i pełną mutacją gradientową

## Konfiguracja eksperymentu

| Parametr | GA (bp 1ep + podsieć + pełny grad) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Inicjalizacja populacji | `initialization_nn_backprop` (`epochs=1`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`) |
| Budżet treningu | 500 pokoleń × 100 osobników + 100 epok backprop na starcie (szczegóły w tabeli budżetu poniżej) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, spójne krzyżowanie podsieci `crossover_nn_subnetwork` (`p=0.7, α=0.1, max_connections=128, max_search_nodes=200`), pełna mutacja gradientowa `mutate_nn_full_gradient` (`p=0.2, lr=0.05` — 1 krok gradientowy po wszystkich wagach i biasach) |
| Ziarno losowości (`seed`) | `42` |

## Porównanie główne: GA (bp 1ep + podsieć + pełny grad) (500 pokoleń) vs bp 1ep, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (bp 1ep + podsieć + pełny grad) Train Acc | GA (bp 1ep + podsieć + pełny grad) Test Acc | GA (bp 1ep + podsieć + pełny grad) Macro-F1 | GA (bp 1ep + podsieć + pełny grad) Czas [s] | Δ Test Acc (nowy − bp 1ep) | Δ Test Acc (nowy − GA 1) | Δ Test Acc (nowy − ML) | Stosunek czasu (nowy / GA 1) | Stosunek czasu (nowy / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 92.07% | 90.00% | 0.8990 | 45.80 | −0.28 pp | +21.11 pp | −6.67 pp | 1.32× | 41.6× |
| `64 → 16 → 10` | 1 | 1210 | 89.14% | 85.56% | 0.8541 | 346.62 | +0.00 pp | +35.28 pp | −10.55 pp | 6.17× | 462.2× |
| `64 → 32 → 10` | 1 | 2410 | 89.98% | 87.50% | 0.8714 | 478.61 | +0.28 pp | +7.22 pp | −10.28 pp | 4.95× | 1040.5× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 82.05% | 78.06% | 0.7574 | 656.72 | +0.83 pp | +22.50 pp | −19.16 pp | 5.52× | 1132.3× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 69.66% | 67.50% | 0.6650 | 691.05 | +3.06 pp | +21.67 pp | −29.44 pp | 5.58× | 1063.1× |

## Budżet operacyjny (GA (bp 1ep + podsieć + pełny grad))

| Architektura | Epoki backprop (init) | Kroki backprop (mutacja) | Oceny fitness (forward) | Wywołania krzyżowania | Wywołania mutacji | Ekwiwalent przejść forward (`evals + 3×backprop`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 100 | 9566 | 36354 | 24000 | 48000 | 65352 |
| `64 → 16 → 10` | 100 | 9547 | 36267 | 24000 | 48000 | 65208 |
| `64 → 32 → 10` | 100 | 9585 | 36268 | 24000 | 48000 | 65323 |
| `64 → 32 → 16 → 10` | 100 | 9459 | 36151 | 24000 | 48000 | 64828 |
| `64 → 32 → 16 → 8 → 10` | 100 | 9731 | 36239 | 24000 | 48000 | 65732 |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad)): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 89.42% | 92.07% | 92.07% | 92.07% | 92.07% | 92.07% | 92.07% |
| `64 → 16 → 10` | 87.54% | 89.14% | 89.14% | 89.14% | 89.14% | 89.14% | 89.14% |
| `64 → 32 → 10` | 89.56% | 89.98% | 89.98% | 89.98% | 89.98% | 89.98% | 89.98% |
| `64 → 32 → 16 → 10` | 79.33% | 82.05% | 82.05% | 82.05% | 82.05% | 82.05% | 82.05% |
| `64 → 32 → 16 → 8 → 10` | 58.52% | 69.66% | 69.66% | 69.66% | 69.66% | 69.66% | 69.66% |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad)): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 90.83% | 90.00% | 90.00% | 90.00% | 90.00% | 90.00% | 90.00% |
| `64 → 16 → 10` | 83.89% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% |
| `64 → 32 → 10` | 87.22% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% |
| `64 → 32 → 16 → 10` | 73.89% | 78.06% | 78.06% | 78.06% | 78.06% | 78.06% | 78.06% |
| `64 → 32 → 16 → 8 → 10` | 55.28% | 67.50% | 67.50% | 67.50% | 67.50% | 67.50% | 67.50% |

## Statystyki populacji (GA (bp 1ep + podsieć + pełny grad), Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (bp 1ep + podsieć + pełny grad) Best Train | GA (bp 1ep + podsieć + pełny grad) Avg Train | GA (bp 1ep + podsieć + pełny grad) Worst Train | Luka nowy (Train − Test) | Luka bp 1ep (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 92.07% | 92.01% | 91.79% | +2.07 pp | +0.95 pp | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 89.14% | 89.13% | 89.07% | +3.59 pp | +2.61 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 89.98% | 89.93% | 89.63% | +2.48 pp | +2.34 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 82.05% | 81.98% | 81.70% | +3.99 pp | +4.34 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 69.66% | 69.46% | 68.41% | +2.16 pp | +0.13 pp | +2.39 pp | +3.06 pp |

---

# Wyniki eksperymentu: GA z inicjalizacją backpropagation (1 epoka), krzyżowaniem podsieci i pełną mutacją gradientową (`lr=0.1`)

## Konfiguracja eksperymentu

| Parametr | GA (bp 1ep + podsieć + pełny grad lr=0.1) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Inicjalizacja populacji | `initialization_nn_backprop` (`epochs=1`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`) |
| Budżet treningu | 500 pokoleń × 100 osobników + 100 epok backprop na starcie (szczegóły w tabeli budżetu poniżej) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, spójne krzyżowanie podsieci `crossover_nn_subnetwork` (`p=0.7, α=0.1, max_connections=128, max_search_nodes=200`), pełna mutacja gradientowa `mutate_nn_full_gradient` (`p=0.2, lr=0.1` — 1 krok gradientowy po wszystkich wagach i biasach) |
| Ziarno losowości (`seed`) | `42` |

## Porównanie główne: GA (bp 1ep + podsieć + pełny grad lr=0.1) (500 pokoleń) vs pełny grad lr=0.05, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (bp 1ep + podsieć + pełny grad lr=0.1) Train Acc | GA (bp 1ep + podsieć + pełny grad lr=0.1) Test Acc | GA (bp 1ep + podsieć + pełny grad lr=0.1) Macro-F1 | GA (bp 1ep + podsieć + pełny grad lr=0.1) Czas [s] | Δ Test Acc (nowy − pełny grad lr=0.05) | Δ Test Acc (nowy − GA 1) | Δ Test Acc (nowy − ML) | Stosunek czasu (nowy / GA 1) | Stosunek czasu (nowy / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 91.93% | 89.72% | 0.8959 | 59.73 | −0.28 pp | +20.83 pp | −6.95 pp | 1.72× | 54.3× |
| `64 → 16 → 10` | 1 | 1210 | 89.56% | 85.56% | 0.8553 | 360.14 | +0.00 pp | +35.28 pp | −10.55 pp | 6.41× | 480.2× |
| `64 → 32 → 10` | 1 | 2410 | 90.81% | 88.89% | 0.8858 | 595.07 | +1.39 pp | +8.61 pp | −8.89 pp | 6.15× | 1293.6× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 83.99% | 81.11% | 0.8074 | 655.75 | +3.06 pp | +25.55 pp | −16.11 pp | 5.52× | 1130.6× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 70.56% | 68.06% | 0.6701 | 672.10 | +0.56 pp | +22.23 pp | −28.88 pp | 5.42× | 1034.0× |

## Budżet operacyjny (GA (bp 1ep + podsieć + pełny grad lr=0.1))

| Architektura | Epoki backprop (init) | Kroki backprop (mutacja) | Oceny fitness (forward) | Wywołania krzyżowania | Wywołania mutacji | Ekwiwalent przejść forward (`evals + 3×backprop`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 100 | 9606 | 36318 | 24000 | 48000 | 65436 |
| `64 → 16 → 10` | 100 | 9563 | 36331 | 24000 | 48000 | 65320 |
| `64 → 32 → 10` | 100 | 9526 | 36260 | 24000 | 48000 | 65138 |
| `64 → 32 → 16 → 10` | 100 | 9527 | 36154 | 24000 | 48000 | 65035 |
| `64 → 32 → 16 → 8 → 10` | 100 | 9674 | 36141 | 24000 | 48000 | 65463 |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad lr=0.1)): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 89.42% | 91.93% | 91.93% | 91.93% | 91.93% | 91.93% | 91.93% |
| `64 → 16 → 10` | 87.54% | 89.56% | 89.56% | 89.56% | 89.56% | 89.56% | 89.56% |
| `64 → 32 → 10` | 89.56% | 90.81% | 90.81% | 90.81% | 90.81% | 90.81% | 90.81% |
| `64 → 32 → 16 → 10` | 79.33% | 83.99% | 83.99% | 83.99% | 83.99% | 83.99% | 83.99% |
| `64 → 32 → 16 → 8 → 10` | 58.52% | 70.56% | 70.56% | 70.56% | 70.56% | 70.56% | 70.56% |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad lr=0.1)): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 90.83% | 89.72% | 89.72% | 89.72% | 89.72% | 89.72% | 89.72% |
| `64 → 16 → 10` | 83.89% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% | 85.56% |
| `64 → 32 → 10` | 87.22% | 88.89% | 88.89% | 88.89% | 88.89% | 88.89% | 88.89% |
| `64 → 32 → 16 → 10` | 73.89% | 81.11% | 81.11% | 81.11% | 81.11% | 81.11% | 81.11% |
| `64 → 32 → 16 → 8 → 10` | 55.28% | 68.06% | 68.06% | 68.06% | 68.06% | 68.06% | 68.06% |

## Statystyki populacji (GA (bp 1ep + podsieć + pełny grad lr=0.1), Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (bp 1ep + podsieć + pełny grad lr=0.1) Best Train | GA (bp 1ep + podsieć + pełny grad lr=0.1) Avg Train | GA (bp 1ep + podsieć + pełny grad lr=0.1) Worst Train | Luka nowy (Train − Test) | Luka pełny grad lr=0.05 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 91.93% | 91.82% | 91.37% | +2.21 pp | +2.07 pp | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 89.56% | 89.46% | 89.07% | +4.01 pp | +3.59 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 90.81% | 90.72% | 90.33% | +1.93 pp | +2.48 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 83.99% | 83.90% | 83.44% | +2.88 pp | +3.99 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 70.56% | 70.10% | 67.64% | +2.51 pp | +2.16 pp | +2.39 pp | +3.06 pp |

---

# Wyniki eksperymentu: GA z inicjalizacją backpropagation (1 epoka), krzyżowaniem podsieci i pełną mutacją gradientową (`lr=0.5`)

## Konfiguracja eksperymentu

| Parametr | GA (bp 1ep + podsieć + pełny grad lr=0.5) |
| :--- | :--- |
| Zbiór danych | `load_digits` (1797 próbek, 64 cechy, 10 klas) |
| Podział train / test | 80% / 20% stratyfikowany (1437 / 360, `seed=42`) |
| Aktywacje | ReLU (ukryte) + Softmax (wyjście) |
| Inicjalizacja populacji | `initialization_nn_backprop` (`epochs=1`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`) |
| Budżet treningu | 500 pokoleń × 100 osobników + 100 epok backprop na starcie (szczegóły w tabeli budżetu poniżej) |
| Optymalizator / operatory | Turniej 10%, elitaryzm 5%, spójne krzyżowanie podsieci `crossover_nn_subnetwork` (`p=0.7, α=0.1, max_connections=128, max_search_nodes=200`), pełna mutacja gradientowa `mutate_nn_full_gradient` (`p=0.2, lr=0.5` — 1 krok gradientowy po wszystkich wagach i biasach) |
| Ziarno losowości (`seed`) | `42` |

## Porównanie główne: GA (bp 1ep + podsieć + pełny grad lr=0.5) (500 pokoleń) vs pełny grad lr=0.1, GA 1 i ML

| Architektura | Warstwy ukryte | Parametry (geny) | GA (bp 1ep + podsieć + pełny grad lr=0.5) Train Acc | GA (bp 1ep + podsieć + pełny grad lr=0.5) Test Acc | GA (bp 1ep + podsieć + pełny grad lr=0.5) Macro-F1 | GA (bp 1ep + podsieć + pełny grad lr=0.5) Czas [s] | Δ Test Acc (nowy − pełny grad lr=0.1) | Δ Test Acc (nowy − GA 1) | Δ Test Acc (nowy − ML) | Stosunek czasu (nowy / GA 1) | Stosunek czasu (nowy / ML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 0 | 650 | 91.72% | 90.56% | 0.9051 | 38.72 | +0.83 pp | +21.67 pp | −6.11 pp | 1.12× | 35.2× |
| `64 → 16 → 10` | 1 | 1210 | 90.33% | 88.06% | 0.8780 | 301.62 | +2.50 pp | +37.78 pp | −8.05 pp | 5.37× | 402.2× |
| `64 → 32 → 10` | 1 | 2410 | 89.84% | 87.50% | 0.8724 | 523.71 | −1.39 pp | +7.22 pp | −10.28 pp | 5.41× | 1138.5× |
| `64 → 32 → 16 → 10` | 2 | 2778 | 84.27% | 81.94% | 0.8121 | 581.82 | +0.83 pp | +26.38 pp | −15.28 pp | 4.89× | 1003.1× |
| `64 → 32 → 16 → 8 → 10` | 3 | 2834 | 68.34% | 64.72% | 0.6243 | 604.98 | −3.33 pp | +18.89 pp | −32.22 pp | 4.88× | 930.7× |

## Budżet operacyjny (GA (bp 1ep + podsieć + pełny grad lr=0.5))

| Architektura | Epoki backprop (init) | Kroki backprop (mutacja) | Oceny fitness (forward) | Wywołania krzyżowania | Wywołania mutacji | Ekwiwalent przejść forward (`evals + 3×backprop`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 100 | 9605 | 36316 | 24000 | 48000 | 65431 |
| `64 → 16 → 10` | 100 | 9560 | 36284 | 24000 | 48000 | 65264 |
| `64 → 32 → 10` | 100 | 9542 | 36325 | 24000 | 48000 | 65251 |
| `64 → 32 → 16 → 10` | 100 | 9469 | 36136 | 24000 | 48000 | 64843 |
| `64 → 32 → 16 → 8 → 10` | 100 | 9657 | 36119 | 24000 | 48000 | 65390 |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad lr=0.5)): najlepszy Train Acc w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 89.42% | 91.72% | 91.72% | 91.72% | 91.72% | 91.72% | 91.72% |
| `64 → 16 → 10` | 87.54% | 90.26% | 90.33% | 90.33% | 90.33% | 90.33% | 90.33% |
| `64 → 32 → 10` | 89.56% | 89.84% | 89.84% | 89.84% | 89.84% | 89.84% | 89.84% |
| `64 → 32 → 16 → 10` | 79.33% | 84.27% | 84.27% | 84.27% | 84.27% | 84.27% | 84.27% |
| `64 → 32 → 16 → 8 → 10` | 58.52% | 68.34% | 68.34% | 68.34% | 68.34% | 68.34% | 68.34% |

## Przebieg uczenia (GA (bp 1ep + podsieć + pełny grad lr=0.5)): Test Acc najlepszego osobnika w funkcji pokolenia

| Architektura | Gen 0 | Gen 50 | Gen 100 | Gen 200 | Gen 300 | Gen 400 | Gen 500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 90.83% | 90.56% | 90.56% | 90.56% | 90.56% | 90.56% | 90.56% |
| `64 → 16 → 10` | 83.89% | 87.78% | 88.06% | 88.06% | 88.06% | 88.06% | 88.06% |
| `64 → 32 → 10` | 87.22% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% |
| `64 → 32 → 16 → 10` | 73.89% | 81.94% | 81.94% | 81.94% | 81.94% | 81.94% | 81.94% |
| `64 → 32 → 16 → 8 → 10` | 55.28% | 64.72% | 64.72% | 64.72% | 64.72% | 64.72% | 64.72% |

## Statystyki populacji (GA (bp 1ep + podsieć + pełny grad lr=0.5), Gen 500) i luka generalizacji (Train − Test)

| Architektura | GA (bp 1ep + podsieć + pełny grad lr=0.5) Best Train | GA (bp 1ep + podsieć + pełny grad lr=0.5) Avg Train | GA (bp 1ep + podsieć + pełny grad lr=0.5) Worst Train | Luka nowy (Train − Test) | Luka pełny grad lr=0.1 (Train − Test) | Luka GA 1 (Train − Test) | Luka ML (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 → 10` | 91.72% | 91.51% | 90.61% | +1.16 pp | +2.21 pp | +6.13 pp | +3.33 pp |
| `64 → 16 → 10` | 90.33% | 90.27% | 90.05% | +2.27 pp | +4.01 pp | +4.35 pp | +3.89 pp |
| `64 → 32 → 10` | 89.84% | 89.40% | 87.75% | +2.34 pp | +1.93 pp | +4.41 pp | +2.22 pp |
| `64 → 32 → 16 → 10` | 84.27% | 82.52% | 75.02% | +2.33 pp | +2.88 pp | +2.62 pp | +2.78 pp |
| `64 → 32 → 16 → 8 → 10` | 68.34% | 64.28% | 43.01% | +3.61 pp | +2.51 pp | +2.39 pp | +3.06 pp |
