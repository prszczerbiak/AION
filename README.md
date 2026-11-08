# Projekt AION — Ewolucyjne wyznaczanie wag sieci neuronowej

Projekt realizuje trening jednokierunkowej sieci neuronowej typu MLP (*Multi-Layer Perceptron*) przy użyciu **Algorytmu Genetycznego (GA)** zamiast klasycznej wstecznej propagacji błędu (*backpropagation*), na zbiorze ręcznie pisanych cyfr **Digits (`sklearn.datasets.load_digits`)**.

---

## 1. Opis problemu i architektura sieci

* **Zbiór danych**: `load_digits` z biblioteki `scikit-learn` (`1797` obrazów `8×8` pikseli reprezentujących cyfry `0–9`).
  * Wartości pikseli są normalizowane z zakresu `[0, 16]` do przedziału `[0.0, 1.0]`.
  * Podział na zbiór treningowy i testowy odbywa się w proporcji `80% / 20%` ze stratyfikacją (`random_state=42`).
* **Domyślna architektura sieci**: `64 → 16 → 10` (z możliwością dowolnej konfiguracji wymiarów warstw `n_inputs`, `n_hidden`, `n_outputs`):
  * **Warstwa wejściowa (`n_inputs = 64`)**: 64 znormalizowane piksele obrazu `8×8`.
  * **Warstwa ukryta (`n_hidden = 16`)**: 16 neuronów z funkcją aktywacji **ReLU** ($\max(0, z)$).
  * **Warstwa wyjściowa (`n_outputs = 10`)**: 10 neuronów odpowiadających klasom cyfr `0–9` z funkcją aktywacji **Softmax**.

---

## 2. Reprezentacja osobnika (kodowanie blokowe chromosomu)

![Schemat kodowania osobnika](schemat_osobnika.png)

W odróżnieniu od naiwnego spłaszczenia macierzy wag warstwa po warstwie, osobnik (`Individual`) koduje sieć **blokami neuronów ukrytych** (`NeuronBlock`). Zapobiega to problemowi *symetrii permutacji* (*competing conventions problem*), ponieważ każdy neuron ukryty przenosi wraz ze sobą zarówno swoje wagi wejściowe, jak i wyjściowe:

* **Pojedynczy blok neuronu ukrytego (`NeuronBlock`)**:
  $$\underbrace{w^{\text{in}}_1, \dots, w^{\text{in}}_{64}}_{64\text{ wagi wejściowe}} \;\Big|\; \underbrace{b^{\text{hid}}}_{1\text{ bias}} \;\Big|\; \underbrace{w^{\text{out}}_1, \dots, w^{\text{out}}_{10}}_{10\text{ wag wyjściowych}} \quad \Longrightarrow \quad 64 + 1 + 10 = 75\text{ genów}$$
* **Pełny chromosom osobnika (`Individual`)**:
  * $16$ bloków `NeuronBlock` (`Blok H1`, `Blok H2`, ..., `Blok H16`),
  * $10$ genów na końcu chromosomu reprezentujących biasy neuronów warstwy wyjściowej (`output_biases`).
  * **Łączna liczba genów (parametrów sieci)**:
    $$16 \times 75 + 10 = 1210\text{ genów}$$

---

## 3. Dokładny opis działania Algorytmu Genetycznego

Pętla ewolucyjna (`GeneticAlgorithm` w `ga/ga.py`) działa w kolejnych pokoleniach według schematu:

### Krok 1: Inicjalizacja populacji (`ga/initialization.py`)
Funkcja `initialization_nn` tworzy populację o zadanym rozmiarze (`population_size`). Dla każdego osobnika funkcja `create_random_individual` buduje `n_hidden` bloków `NeuronBlock` oraz wektor `output_biases`, losując początkowe wagi i biasy z rozkładu jednostajnego $\mathcal{U}(\text{low}, \text{high})$ (domyślnie `[-1.0, 1.0]`).

### Krok 2: Ocena przystosowania — Fitness (`fitness.py`)
Dla każdego osobnika, który nie ma jeszcze wyliczonego przystosowania (`individual.fitness is None`), wykonywana jest ocena `calculate_nn_fitness`:
1. **`unpack_individual_weights`**: rozpakowuje bloki `NeuronBlock` oraz `output_biases` na 4 macierze NumPy:
   * $W_1 \in \mathbb{R}^{64 \times 16}$ — macierz wag wejściowych (kolumny to `input_weights` kolejnych bloków),
   * $b_1 \in \mathbb{R}^{16}$ — wektor biasów warstwy ukrytej,
   * $W_2 \in \mathbb{R}^{16 \times 10}$ — macierz wag wyjściowych (wiersze to `output_weights` kolejnych bloków),
   * $b_2 \in \mathbb{R}^{10}$ — wektor biasów warstwy wyjściowej (`output_biases`).
2. **`forward_pass`**: wykonuje propagację w przód dla całego zbioru danych $X$:
   $$H = \text{ReLU}(X W_1 + b_1) = \max(0, X W_1 + b_1)$$
   $$P = \text{Softmax}(H W_2 + b_2)$$
3. **`evaluate_accuracy`**: wyznacza przewidywane klasy jako $\arg\max(P)$ i zwraca dokładność klasyfikacji (`accuracy` w przedziale `[0.0, 1.0]`) na zbiorze treningowym.

### Krok 3: Elitaryzm i Selekcja (`ga/selection.py`)
* **Elitaryzm (`elitism_function`)**: kopiuje odsetek najlepszych osobników (domyślnie `5%` populacji) bezpośrednio do nowej generacji, gwarantując, że najlepszy znaleziony zestaw wag nigdy nie zostanie utracony.
* **Selekcja turniejowa (`selection_nn`)**: losuje podzbiór osobników (domyślnie `10%` populacji) i wybiera spośród nich osobnika o najwyższym `fitness` jako rodzica.

### Krok 4: Krzyżowanie przez parowanie podobnych neuronów (`ga/crossover.py`)
Operator `crossover_nn` (wykonywany z prawdopodobieństwem `crossover_rate = 0.7`) uwzględnia strukturę sieci neuronowej:
1. **Parowanie najbardziej podobnych bloków (`_pair_most_similar_blocks`)**:
   * W dwóch sieciach rodzicielskich neurony pełniące tę samą funkcję (wykrywające tę samą cechę obrazu) mogą znajdować się na różnych pozycjach w warstwie ukrytej (np. `H3` u rodzica 1 i `H11` u rodzica 2).
   * Algorytm oblicza odległość euklidesową pomiędzy wszystkimi parami bloków z `parent1.blocks` i `parent2.blocks`, a następnie zachłannie łączy w pary najbardziej podobne do siebie neurony ukryte jeden-do-jednego.
2. **Mieszanie genów BLX-$\alpha$ (`_crossover_block_pair`)**:
   * Dla każdej sparowanej pary bloków $(B^{(1)}, B^{(2)})$ odpowiadające sobie wagi $v_1, v_2$ są mieszane liniowo ze współczynnikiem $\beta \sim \mathcal{U}(-\alpha, 1 + \alpha)$ (domyślnie $\alpha = 0.1$):
     $$c_1 = \beta v_1 + (1 - \beta) v_2, \qquad c_2 = (1 - \beta) v_1 + \beta v_2$$
   * Analogicznie krzyżowane są biasy wyjściowe `output_biases`, co daje dwójkę potomków `[child1, child2]`.

### Krok 5: Strukturalna mutacja wielotrybowa (`ga/mutation.py`)
Operator `mutate_nn` mutuje każdy blok neuronu ukrytego z prawdopodobieństwem `mutation_rate`. Gdy blok zostaje wybrany do mutacji, funkcja `_mutate_block` losuje jeden z trzech trybów działania:
1. **Synaptyczny szum Gaussa (70% szans)** — zaburza wybrane pojedyncze wagi w bloku (z prawdopodobieństwem `gene_mutation_rate`) rozkładem normalnym $\mathcal{N}(0, \sigma)$, co odpowiada lokalnemu dostrajaniu wag synaps.
2. **Skalowanie czułości całego neuronu (20% szans)** — mnoży wszystkie wagi wejściowe `input_weights` oraz `bias` danego neuronu przez wspólny współczynnik $s \sim \mathcal{N}(1, \sigma)$ (ucięty do $[0.5, 1.5]$). Wzmacnia lub tłumi to siłę aktywacji całego neuronu bez zmiany kierunku wykrywanej przez niego cechy w przestrzeni wejściowej.
3. **Skok Cauchy'ego o ciężkich ogonach (10% szans)** — aplikuje zaburzenie z rozkładu Cauchy'ego (`_cauchy_noise`), co pozwala wykonywać większe skoki w przestrzeni wag i uciekać z minimów lokalnych.

---

## 4. Struktura plików w projekcie

```text
AION/
├── ga/
│   ├── __init__.py          # Eksport głównych klas i operatorów pakietu GA
│   ├── config.py            # Domyślna konfiguracja hiperparametrów operatorów (partial)
│   ├── ga.py                # Klasa GeneticAlgorithm (główna pętla ewolucyjna: step, run)
│   ├── initialization.py    # Budowanie losowych osobników (create_random_individual, initialization_nn)
│   ├── selection.py         # Selekcja turniejowa (selection_nn) oraz elitaryzm (elitism_function)
│   ├── crossover.py         # Krzyżowanie blokowe z parowaniem podobnych neuronów (crossover_nn)
│   └── mutation.py          # Strukturalna mutacja wielotrybowa (mutate_nn)
├── loader/
│   ├── __init__.py
│   ├── loader.py            # Klasa DataLoader (wczytywanie, normalizacja i podział zbioru digits)
│   └── objects.py           # Klasa DataSet przechowująca dane oraz wymiary sieci
├── objects.py               # Klasy bazowe: NeuronBlock, Individual, Population
├── fitness.py               # Odtwarzanie macierzy wag, propagacja w przód (ReLU + Softmax) i funkcja celu
├── logger.py                # Klasa RunLogger do logowania statystyk pokoleń (best/avg/worst) do CSV
├── main.py                  # Punkt wejścia uruchamiający ewolucyjny trening sieci neuronowej
├── trenuj_gradientowo.py    # Punkt odniesienia (baseline): trening tej samej sieci algorytmem Adam (MLPClassifier)
├── generuj_schematy.py      # Skrypt generujący wizualizację kodowania osobnika (schemat_osobnika.png)
└── schemat_osobnika.png     # Wygenerowany schemat architektury sieci i chromosomu
```

---

## 5. Uruchomienie projektu

### Trening ewolucyjny (Algorytm Genetyczny)
```bash
python main.py
```

### Punkt odniesienia — trening gradientowy (Adam + Backpropagation)
```bash
python trenuj_gradientowo.py
```

### Wygenerowanie schematu kodowania osobnika
```bash
python generuj_schematy.py
```
