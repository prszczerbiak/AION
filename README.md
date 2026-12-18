# Projekt AION — Ewolucyjne wyznaczanie wag sieci neuronowej

Projekt realizuje trening jednokierunkowej sieci neuronowej typu MLP (*Multi-Layer Perceptron*) o **dowolnej liczbie warstw ukrytych** przy użyciu **Algorytmu Genetycznego (GA)** zamiast klasycznej wstecznej propagacji błędu (*backpropagation*), na zbiorze ręcznie pisanych cyfr **Digits (`sklearn.datasets.load_digits`)**.

---

## 1. Opis problemu i architektura sieci

* **Zbiór danych**: `load_digits` z biblioteki `scikit-learn` (`1797` obrazów `8×8` pikseli reprezentujących cyfry `0–9`).
  * Wartości pikseli są normalizowane z zakresu `[0, 16]` do przedziału `[0.0, 1.0]`.
  * Podział na zbiór treningowy i testowy odbywa się w proporcji `80% / 20%` ze stratyfikacją (`random_state=42`).
* **Architektura sieci**: dowolna konfiguracja `n_inputs → *hidden_layers → n_outputs` ustawiana w `DataLoader(hidden_layers=...)`, np.:
  * `hidden_layers=(16,)` → `64 → 16 → 10` (domyślna, 1 warstwa ukryta),
  * `hidden_layers=(32, 16)` → `64 → 32 → 16 → 10` (2 warstwy ukryte),
  * `hidden_layers=(64, 32, 16)` → `64 → 64 → 32 → 16 → 10` (3 warstwy ukryte),
  * `hidden_layers=()` → `64 → 10` (brak warstw ukrytych — klasyfikator liniowy z Softmax).
* **Funkcje aktywacji**:
  * **Warstwy ukryte**: **ReLU** ($\max(0, z)$) w każdej kolejnej warstwie ukrytej.
  * **Warstwa wyjściowa (`n_outputs = 10`)**: 10 neuronów odpowiadających klasom cyfr `0–9` z funkcją aktywacji **Softmax**.

---

## 2. Reprezentacja osobnika (warstwowe kodowanie blokowe chromosomu)

![Schemat kodowania osobnika](schemat_osobnika.png)

Osobnik (`Individual`) koduje sieć jako listę warstw trenowalnych `layers` (kolejne warstwy ukryte oraz warstwa wyjściowa), z których każda składa się z bloków pojedynczych neuronów (`NeuronBlock`). Każdy blok trzyma wyłącznie **wagi wejściowe oraz bias** danego neuronu, dzięki czemu wagi między kolejnymi warstwami ukrytymi nie są duplikowane:

* **Pojedynczy blok neuronu (`NeuronBlock`) w warstwie $l$ (o $n_{l-1}$ wejściach)**:
  $$\underbrace{w^{\text{in}}_1, \dots, w^{\text{in}}_{n_{l-1}}}_{n_{l-1}\text{ wag wejściowych}} \;\Big|\; \underbrace{b}_{1\text{ bias}} \quad \Longrightarrow \quad n_{l-1} + 1\text{ genów}$$
* **Pełny chromosom osobnika (`Individual`)** dla architektury $[n_0, n_1, \dots, n_L]$:
  $$\text{Łączna liczba genów} = \sum_{l=1}^{L} n_l \cdot (n_{l-1} + 1)$$
  * Dla `64 → 16 → 10`: $16 \cdot 65 + 10 \cdot 17 = 1210$ genów.
  * Dla `64 → 32 → 16 → 10`: $32 \cdot 65 + 16 \cdot 33 + 10 \cdot 17 = 2778$ genów.

---

## 3. Dokładny opis działania Algorytmu Genetycznego

Pętla ewolucyjna (`GeneticAlgorithm` w `ga/ga.py`) działa w kolejnych pokoleniach według schematu:

### Krok 1: Inicjalizacja populacji (`ga/initialization.py`)
Dostępne są dwie metody inicjalizacji populacji o zadanym rozmiarze (`population_size`):
* **Inicjalizacja z wsteczną propagacją błędu (`initialization_nn_backprop`, domyślna w `main.py`)**: dla każdego osobnika funkcja `create_backprop_individual` inicjalizuje wagi metodą Kaiming i wykonuje kilka wstępnych epok treningu gradientowego (domyślnie `epochs=3`, `optimizer="adam"`, `lr=0.01`, `batch_size=64`, `CrossEntropyLoss` + ReLU) wyłącznie na zbiorze treningowym `(X_train, y_train)` z niezależnymi ziarnami losowości i tasowaniem mini-batchy. Łączna liczba epok (`population_size * epochs`) jest zapisywana w `Population.backprop_epochs` na potrzeby rozliczenia budżetu operacyjnego.
* **Inicjalizacja losowa (`initialization_nn`)**: dla każdego osobnika funkcja `create_random_individual` buduje kolejne warstwy bloków `NeuronBlock` zgodnie z `layer_sizes`, losując początkowe wagi i biasy z rozkładu jednostajnego $\mathcal{U}(\text{low}, \text{high})$ (domyślnie `[-1.0, 1.0]`).

### Krok 2: Ocena przystosowania — Fitness (`fitness.py`)
Dla każdego osobnika, który nie ma jeszcze wyliczonego przystosowania (`individual.fitness is None`), wykonywana jest ocena `calculate_nn_fitness`:
1. **`unpack_individual_weights`**: rozpakowuje wszystkie warstwy `individual.layers` do listy par macierzy NumPy $[(W_1, b_1), (W_2, b_2), \dots, (W_L, b_L)]$, gdzie $W_l \in \mathbb{R}^{n_{l-1} \times n_l}$ i $b_l \in \mathbb{R}^{n_l}$.
2. **`forward_pass`**: wykonuje propagację w przód przez dowolną liczbę warstw ukrytych z aktywacją ReLU, a na warstwie wyjściowej stosuje numerycznie stabilny Softmax:
   $$A_0 = X, \qquad A_l = \text{ReLU}(A_{l-1} W_l + b_l) \;\; (l = 1, \dots, L-1)$$
   $$P = \text{Softmax}(A_{L-1} W_L + b_L)$$
3. **`evaluate_accuracy`**: wyznacza przewidywane klasy jako $\arg\max(P)$ i zwraca dokładność klasyfikacji (`accuracy` w przedziale `[0.0, 1.0]`) na zbiorze treningowym.

### Krok 3: Elitaryzm i Selekcja (`ga/selection.py`)
* **Elitaryzm (`elitism_function`)**: kopiuje odsetek najlepszych osobników (domyślnie `5%` populacji) bezpośrednio do nowej generacji, gwarantując, że najlepszy znaleziony zestaw wag nigdy nie zostanie utracony.
* **Selekcja turniejowa (`selection_nn`)**: losuje podzbiór osobników (domyślnie `10%` populacji) i wybiera spośród nich osobnika o najwyższym `fitness` jako rodzica.

### Krok 4: Wielowarstwowe krzyżowanie z wyrównaniem permutacji (`ga/crossover.py`)
Operator `crossover_nn` (wykonywany z prawdopodobieństwem `crossover_rate = 0.7`) obsługuje problem *symetrii permutacji* dla dowolnej głębokości sieci:
1. **Przejście warstwa po warstwie przez wszystkie warstwy ukryte**:
   * Jeśli poprzednia warstwa $l-1$ została dopasowana permutacją $\pi_{l-1}$, najpierw przestawiane są w tej samej kolejności `input_weights` w warstwie $l$ drugiego rodzica, aby zachować spójność połączeń.
   * Algorytm zachłannie paruje neurony w warstwie $l$ według minimalnej odległości euklidesowej (dla ostatniej warstwy ukrytej uwzględnia również jej wagi wychodzące do stałych klas wyjściowych), wyznaczając permutację $\pi_l$.
   * Sparowane neurony są mieszane metodą **BLX-$\alpha$** ($\beta \sim \mathcal{U}(-\alpha, 1+\alpha)$):
     $$c_1 = \beta v_1 + (1 - \beta) v_2, \qquad c_2 = (1 - \beta) v_1 + \beta v_2$$
2. **Warstwa wyjściowa**:
   * Klasy `0–9` mają stałe znaczenie, więc neurony wyjściowe nie są permutowane — jedynie ich `input_weights` u drugiego rodzica są dopasowywane ostatnią permutacją $\pi_{L-1}$, a następnie mieszane 1-do-1 przez BLX-$\alpha$.

#### Spójne krzyżowanie podsieci z maską (`crossover_nn_subnetwork`, domyślne w `main.py`)

Operator zaprojektowany do ewolucji **samym krzyżowaniem** (bez mutacji, `mutation_function=None`) na populacji po wstępnych epokach backpropagation:

1. **Optymalne wyrównanie neuronów (`_align_parent_optimal`)**: dopasowuje neurony ukryte `parent2` do `parent1` warstwa po warstwie metodą węgierską (`scipy.optimize.linear_sum_assignment`), minimalizując łączną kwadratową odległość euklidesową bez uśredniania wag i propagując permutację na wejścia kolejnej warstwy.
2. **Wyznaczenie podsieci (`build_subnetwork_masks`)**: losuje ukryty neuron startowy i wywołuje `build_subnetwork_masks` po jednym razie na `parent1` oraz wyrównanym `parent2` (łącznie 2 wywołania na krzyżowanie).
3. **Spójna rekombinacja BLX-$\alpha$ na unii masek podsieci**: dla każdej warstwy tworzy maskę `sub1.masks[l] | sub2.masks[l]` i losuje **jeden wspólny** współczynnik $\beta_l \sim \mathcal{U}(-\alpha, 1+\alpha)$ (domyślnie `alpha=0.3`), którym miesza wyłącznie aktywne w masce wagi oraz biasy docelowych neuronów podsieci. Wagi poza maską pozostają nienaruszone w bazowej sieci każdego potomka.

Dla sieci bez warstw ukrytych (`hidden_layers=()`) operator wykonuje spójne mieszanie BLX-$\alpha$ na warstwie wyjściowej.

#### Budżet operacyjny i tryb bez mutacji (`ga/ga.py`)

`GeneticAlgorithm` obsługuje `mutation_function=None` (samo krzyżowanie) oraz udostępnia obiekt `ga.budget` (`OperationalBudget`), który zlicza dokładnie:
* `init_backprop_epochs` — łączną liczbę epok wstecznej propagacji w inicjalizacji (`population_size * epochs`),
* `fitness_evaluations` — liczbę pełnych ocen `fitness` (przejść forward po `X_train`),
* `crossover_calls` i `mutation_calls`,
* `equivalent_forward_passes` (`fitness_evaluations + 3 * init_backprop_epochs`) ułatwiające uczciwe porównywanie budżetu operacyjnego między metodami.

Metoda `ga.run(generations, max_fitness_evaluations=...)` pozwala dodatkowo narzucić twardy limit liczby ocen przystosowania.

#### Krzyżowanie cykliczne podsieci (`crossover_nn_subnetwork_cycle`)

Alternatywny operator w `ga/crossover.py` realizuje uogólniony Cycle Crossover (CX) na domkniętych podsieciach bez uśredniania wag:

1. Wyrównuje `parent2` do `parent1` warstwa po warstwie (tym samym dopasowaniem neuronów co `crossover_nn`), zachowując oryginalne wartości wag i biasów `parent2`.
2. Losuje ukryty neuron startowy i rozszerza zbiór współzależnych neuronów ukrytych przez BFS z użyciem `build_subnetwork_masks` na obu rodzicach, pomijając warstwę wejściową i wyjściową. Rozmiar cyklu jest ograniczony do `max(1, int(liczba_neuronów_ukrytych * max_cycle_ratio))`.
3. Zamienia wyznaczone bloki `NeuronBlock` między kopiami rodziców; dla neuronów z ostatniej warstwy ukrytej zamienia również ich wagi wychodzące w warstwie wyjściowej.

Przy `random.random() > crossover_rate` lub braku warstw ukrytych zwraca kopie rodziców. Przykład podłączenia:

```python
from functools import partial
from ga.crossover import crossover_nn_subnetwork_cycle

subnetwork_crossover = partial(
    crossover_nn_subnetwork_cycle,
    max_connections=32,
    crossover_rate=0.7,
    max_search_nodes=10_000,
    max_cycle_ratio=0.6,
)
```

### Krok 5: Strukturalna mutacja wielotrybowa (`ga/mutation.py`)
Operator `mutate_nn` przechodzi po wszystkich warstwach osobnika i mutuje każdy blok neuronu z prawdopodobieństwem `mutation_rate`. Gdy blok zostaje wybrany do mutacji, funkcja `_mutate_block` losuje jeden z trzech trybów działania:
1. **Synaptyczny szum Gaussa (70% szans)** — zaburza wybrane pojedyncze wagi i bias w bloku (z prawdopodobieństwem `gene_mutation_rate`) rozkładem normalnym $\mathcal{N}(0, \sigma)$.
2. **Skalowanie czułości całego neuronu (20% szans)** — mnoży wszystkie `input_weights` oraz `bias` danego neuronu przez wspólny współczynnik $s \sim \mathcal{N}(1, \sigma)$ (ucięty do $[0.5, 1.5]$), zmieniając siłę aktywacji neuronu bez zmiany kierunku wykrywanej cechy.
3. **Skok Cauchy'ego o ciężkich ogonach (10% szans)** — aplikuje zaburzenie z rozkładu Cauchy'ego (`_cauchy_noise`), ułatwiając ucieczkę z minimów lokalnych.

---

### Pełna mutacja gradientowa (`mutate_nn_full_gradient` w `ga/gradient_mutation.py`)

Wykonuje jeden pełny krok gradientowy (`CrossEntropyLoss` + ReLU na `X_train`/`y_train`) po **wszystkich wagach i biasach całego osobnika** (`w -= lr * grad`, `b -= lr * grad`). Działa dla dowolnej architektury (również bez warstw ukrytych `64 → 10`) i z prawdopodobieństwem `mutation_rate` (domyślnie w `ga/config.py`: `mutation_rate=0.2`, `lr=0.05`). Po przekazaniu `budget=ga.budget` zlicza każdy wykonany krok w `OperationalBudget.mutation_backprop_steps`.

### Mutacja gradientowa podsieci (`ga/gradient_mutation.py`)

Konfiguracja ustawia `mutation_rate=0.2`, `max_connections=128`, `lr=0.05` i `max_search_nodes=200`;
`main.py` przekazuje dane treningowe przez `partial(..., dataset=data)`.
Operator działa następująco:

Mutacja jest wykonywana z prawdopodobieństwem `mutation_rate` na potomka. Losowanie następuje
przed wyszukiwaniem podsieci i obliczaniem gradientu; pominięcie zwraca niezmienioną
kopię wraz z dotychczasowym fitness. Bez konfiguracji funkcja ma `mutation_rate=1.0`.

1. Losuje jednostajnie jeden neuron spośród wszystkich neuronów ukrytych.
2. `build_subnetwork_masks` (`ga/subnetwork.py`) szuka spójnego podgrafu
   nieskierowanego z co najwyżej `max_connections` krawędziami. Podgraf zawiera
   ziarno, wszystkie wyjścia i co najmniej jedną skierowaną ścieżkę wejście–wyjście.
   Maksymalizowana jest suma `abs(w) / max(abs(W_l))`; warstwa o zerowych wagach
   otrzymuje zerowe oceny. Wagi zerowe są dopuszczalnymi krawędziami i zajmują budżet.
3. Iteracyjne Branch and Bound rozpatruje włączenie/wyłączenie krawędzi.
   Górne ograniczenie dodaje do bieżącej oceny największe pozostałe oceny krawędzi
   mieszczące się w budżecie, z pominięciem ograniczeń spójności. Odrzucane są też
   gałęzie, których nie można już połączyć lub uzyskać w nich ścieżki wejście–wyjście.
4. Forward pass i propagacja wsteczna działają na pełnej sieci (`W_l`,
   oryginalnych biasach i ReLU). PyTorch oblicza `CrossEntropyLoss` na logitach
   wszystkich klas, a następnie `loss.backward()`. Używane są wyłącznie
   `X_train` i `y_train` z wyniku `DataLoader.load()`.
5. Jeden krok `w -= lr * grad` zmienia wszystkie aktywne w masce wagi całej
   wyznaczonej podsieci. Wszystkie biasy i pozostałe (niemaskowane) wagi są
   zachowane dokładnie. Zmiana wag unieważnia cache `fitness`; przy zerowym
   gradiencie fitness pozostaje aktualny.

Maski mają układ `(liczba wejść, liczba wyjść)` zgodny z `fitness.py`.
`seed_neuron=(layer_index, neuron_index)` w funkcji budującej maskę indeksuje
`individual.layers` od zera; operator mutacji sam losuje ziarno.
Nie ma wymogu skierowanej ścieżki do **każdego** wyjścia: zgodnie z ograniczeniami
podgraf jest spójny nieskierowanie, zawiera wszystkie wyjścia i przynajmniej jedną
ścieżkę skierowaną wejście–wyjście.

Minimalny budżet to `liczba warstw ukrytych + liczba wyjść`.
Mniejszy budżet lub brak warstw ukrytych powoduje `ValueError`.
Budżet większy od liczby wag oznacza możliwość użycia wszystkich krawędzi.

Wyszukiwanie domyślnie działa bez limitu (`max_search_nodes=None`) i potwierdza
optimum z tolerancją numeryczną `1e-12`. Jego koszt może rosnąć wykładniczo.
Opcjonalny limit `max_search_nodes` ogranicza liczbę odwiedzonych stanów;
w razie przerwania operator używa poprawnej znalezionej maski i emituje
`RuntimeWarning` o braku gwarancji optimum. Samodzielne `build_subnetwork_masks`
zwraca pola `masks`, `score`, `optimal` i `explored_nodes`.

Operator wymaga dodatkowo PyTorch (`pip install torch`); dotychczasowa mutacja
nie wymaga tej biblioteki. Przykład podłączenia po `data = loader.load()`:

```python
from functools import partial
from ga.gradient_mutation import mutate_nn_gradient

gradient_mutation = partial(
    mutate_nn_gradient,
    dataset=data,
    mutation_rate=0.05,
    max_connections=32,
    lr=0.01,
    max_search_nodes=10_000,  # Pomiń, aby szukać do potwierdzenia optimum.
)
# W konstruktorze GeneticAlgorithm użyj: mutation_function=gradient_mutation
```

Testy: `python -m unittest discover -s tests -v`. Obejmują porównanie wyszukiwania
z enumeracją wszystkich dopuszczalnych podgrafów małych sieci oraz numeryczną
weryfikację gradientu i niezmienności pozostałych parametrów.

## 4. Struktura plików w projekcie

```text
AION/
├── ga/
│   ├── __init__.py          # Eksport głównych klas i operatorów pakietu GA
│   ├── config.py            # Domyślna konfiguracja hiperparametrów operatorów (partial)
│   ├── ga.py                # Klasa GeneticAlgorithm (pętla ewolucyjna, tryb bez mutacji) i OperationalBudget
│   ├── initialization.py    # Inicjalizacja losowa (initialization_nn) oraz przez backprop (initialization_nn_backprop)
│   ├── selection.py         # Selekcja turniejowa (selection_nn) oraz elitaryzm (elitism_function)
│   ├── crossover.py         # Krzyżowanie blokowe (crossover_nn), spójne podsieciowe (crossover_nn_subnetwork) i cykliczne (crossover_nn_subnetwork_cycle)
│   ├── mutation.py          # Strukturalna mutacja wielotrybowa (mutate_nn)
│   ├── gradient_mutation.py # Mutacje gradientowe: podsieci (mutate_nn_gradient) i pełnej sieci (mutate_nn_full_gradient)
│   └── subnetwork.py        # Maski spójnej podsieci: Branch and Bound
├── loader/
│   ├── __init__.py
│   ├── loader.py            # Klasa DataLoader (wczytywanie, normalizacja i konfiguracja hidden_layers)
│   └── objects.py           # Klasa DataSet przechowująca dane oraz wymiary wszystkich warstw
├── objects.py               # Klasy bazowe: NeuronBlock, Individual, Population
├── fitness.py               # Odtwarzanie macierzy wag warstw, propagacja w przód (ReLU + Softmax) i fitness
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
