# 🧠 Podstawy sztucznej inteligencji

<div align="center">

**Praktyczne laboratoria z uczenia maszynowego i inteligencji komputacyjnej**

`Python` · `PyTorch` · `NumPy` · `Jupyter` · `Logika rozmyta` · `LLM`

[Lekcje](#-lekcje-i-laboratoria) · [Szybki start](#-szybki-start) · [Mapa kursu](#-mapa-kursu)

</div>

---

## ✨ O repozytorium

To zestaw praktycznych zajęć z podstaw sztucznej inteligencji. Materiały prowadzą krok po kroku — od perceptronu i Adaline, przez optymalizację i sieci neuronowe w PyTorch, aż po logikę rozmytą i porównanie ELIZY z nowoczesnymi modelami językowymi.

Większość laboratoriów zawiera gotową strukturę ćwiczeń z miejscami `TODO`, testami i eksperymentami do samodzielnego uzupełnienia.

## 🗺️ Mapa kursu

| Etap | Temat | Co ćwiczysz |
|:---:|---|---|
| 1 | [ELIZA](#1-eliza--od-reguł-do-złudzenia-rozumienia) | Wyrażenia regularne i konwersację opartą na regułach |
| 2 | [ELIZA kontra LLM](#2-eliza-kontra-llm) | API modeli językowych i granice podejścia regułowego |
| 3 | [Perceptron](#3-perceptron) | Najprostszy neuron i uczenie przez korektę błędu |
| 4 | [Adaline](#4-adaline-i-spadek-gradientu) | Funkcję straty i spadek gradientu |
| 5 | [Standaryzacja i mini-batch](#5-standaryzacja-sgd-i-mini-batch) | Skalowanie danych i sposoby optymalizacji |
| 6 | [PyTorch — jeden neuron](#6-pytorch--jeden-neuron) | Tensory, `nn.Module`, stratę i pętlę uczenia |
| 7 | [Klasyfikacja w PyTorch](#7-klasyfikacja-w-pytorch) | Sigmoidę, BCE i klasyfikację binarną |
| 8 | [Sieć neuronowa w PyTorch](#8-sieci-neuronowe-w-pytorch) | Warstwy ukryte i problem XOR |
| 9 | [Zbiory rozmyte](#9-zbiory-i-operacje-rozmyte) | Funkcje przynależności i operacje rozmyte |
| 10 | [Sterownik rozmyty](#10-logika-rozmyta-w-praktyce) | Rozmycie, wnioskowanie i wyostrzanie decyzji |

---

## 📚 Lekcje i laboratoria

### 1. ELIZA — od reguł do złudzenia rozumienia

📓 [`eliza_student.ipynb`](eliza_student.ipynb)

Budowa pierwszego systemu konwersacyjnego opartego na prostych wzorcach tekstowych.

- poznanie historii ELIZY i jej ograniczeń,
- dopasowanie tekstu za pomocą wyrażeń regularnych,
- obsługa grup przechwytywania i wybór odpowiedzi,
- normalizacja tekstu przed analizą,
- testowanie, jak proste reguły tworzą złudzenie rozumienia.

### 2. ELIZA kontra LLM

📓 [`eliza_llm_student.ipynb`](eliza_llm_student.ipynb)

Porównanie dialogu generowanego regułami z odpowiedziami modelu językowego.

- przygotowanie połączenia z API modelu językowego,
- bezpieczne wczytanie klucza i konfiguracja środowiska,
- porównanie deterministycznych i generatywnych odpowiedzi,
- analiza halucynacji, kontekstu i ograniczeń obu podejść.

### 3. Perceptron

📓 [`lab_perceptron.ipynb`](lab_perceptron.ipynb)

Implementacja i test klasycznego klasyfikatora liniowego.

- uczenie perceptronu na danych Iris,
- obliczanie liniowej kombinacji cech i biasu,
- zastosowanie reguły aktualizacji wag,
- sprawdzanie granicy decyzyjnej,
- obserwowanie procesu uczenia i jego ograniczeń.

### 4. Adaline i spadek gradientu

📓 [`lab_adaline.ipynb`](lab_adaline.ipynb)

Rozszerzenie perceptronu o ciągłą funkcję błędu i spadek gradientu.

- obliczanie błędu średniokwadratowego,
- implementacja aktualizacji wag i biasu,
- dobór współczynnika uczenia,
- porównanie Adaline z perceptronem,
- eksperymenty na danych Iris.

### 5. Standaryzacja, SGD i mini-batch

📓 [`lab_minibatch.ipynb`](lab_minibatch.ipynb)

Poznanie technik poprawiających stabilność i szybkość optymalizacji.

- standaryzacja cech i jej wpływ na poziomice straty,
- pełny gradient — batch gradient descent,
- stochastyczny spadek gradientu — SGD,
- uczenie mini-batchami,
- porównanie przebiegu treningu i eksperymenty na Breast Cancer.

### 6. PyTorch — jeden neuron

📓 [`PAI_PyTorch_jeden_neuron (1).ipynb`](PAI_PyTorch_jeden_neuron%20%281%29.ipynb)

Pierwszy kontakt z PyTorchem i pełna pętla uczenia neuronu.

- tensory i operacje na danych,
- budowa modelu z `torch.nn`,
- liniowa suma wejść i parametr `bias`,
- funkcja straty oraz optymalizator,
- przepływ: przewidywanie → strata → gradient → aktualizacja wag.

### 7. Klasyfikacja w PyTorch

📓 [`PAI_PyTorch_klasyfikacja.ipynb`](PAI_PyTorch_klasyfikacja.ipynb)

Budowa i interpretacja modelu do klasyfikacji binarnej.

- sigmoida jako zamiana logitu na prawdopodobieństwo,
- binary cross-entropy jako funkcja straty,
- granica decyzyjna modelu,
- próg klasyfikacji i końcowa predykcja,
- porównanie regresji logistycznej z prostą regresją.

### 8. Sieci neuronowe w PyTorch

📓 [`PyTorch_sieci.ipynb`](PyTorch_sieci.ipynb)

Budowa sieci z warstwą ukrytą i nieliniową funkcją aktywacji.

- demonstracja ograniczeń jednego neuronu,
- problem XOR jako przykład nieliniowej granicy,
- warstwa ukryta i aktywacja ReLU,
- przepływ sygnału przez dwuwarstwowy model,
- wizualizacja wyginania granicy decyzyjnej.

### 9. Zbiory i operacje rozmyte

📓 [`PAI_zaj3_studenci.ipynb`](PAI_zaj3_studenci.ipynb)

Wprowadzenie do reprezentowania nieostrych pojęć i łączenia warunków.

- funkcje przynależności i zbiory rozmyte,
- trójkątne oraz inne typy funkcji,
- operatory: i, lub, negacja i implikacja,
- reguły t-norm i t-konorm,
- ćwiczenia z prędkością i określeniami „trochę” oraz „bardzo”.

### 10. Logika rozmyta w praktyce

📓 [`PAI_uczelnia_pralka_studenci.ipynb`](PAI_uczelnia_pralka_studenci.ipynb)

Budowa dwóch przykładowych problemów sterowania rozmytego.

- wybór uczelni na podstawie ceny, rankingu i odległości,
- modelowanie czterech sposobów podejmowania decyzji,
- sterowanie czasem prania na podstawie zabrudzenia i ciężaru,
- rozmycie wejść, działanie reguł i agregacja,
- wyostrzanie środkiem ciężkości.

📄 [Materiał dodatkowy: sterownik wentylatora](PAI_wentylator_FCL_studenci.ipynb%20-%20Colab.pdf)

- [`wentylator_h.fcl`](wentylator_h.fcl)
- [`wentylator_h2.fcl`](wentylator_h2.fcl)
- [`wentylator_k1.fcl`](wentylator_k1.fcl)
- [`wentylator_k2.fcl`](wentylator_k2.fcl)
- [`wentylator_k3.fcl`](wentylator_k3.fcl)

---

## 🚀 Szybki start

### Google Colab

Większość notatników ma przycisk **Open in Colab**. Po otwarciu wybierz środowisko Python i uruchamiaj komórki kolejno od góry.

### Uruchomienie lokalne

```bash
python -m venv .venv
source .venv/bin/activate
pip install jupyter numpy pandas matplotlib scikit-learn torch
jupyter notebook
```

Następnie otwórz wybrany plik `.ipynb`. Niektóre laboratoria wymagają dodatkowych bibliotek lub kluczy API — sprawdzaj sekcję przygotowawczą na początku notatnika.

## 🧰 Struktura repozytorium

| Plik | Rola |
|---|---|
| `lab_*.ipynb` | Klasyczne modele neuronowe i proces optymalizacji |
| `PAI_PyTorch_*.ipynb` | Wprowadzenie do PyTorch i sieci neuronowych |
| `PyTorch_sieci.ipynb` | Sieci z warstwą ukrytą i nieliniowe granice |
| `eliza*.ipynb` | Systemy regułowe i modele językowe |
| `PAI_zaj3_studenci.ipynb` | Funkcje i operacje logiki rozmytej |
| `PAI_uczelnia_pralka_studenci.ipynb` | Praktyczne sterowniki rozmyte |
| `wentylator*.fcl` | Konfiguracje reguł i zmiennych rozmytych |

<div align="center">

### „Najpierw zrozum mały model. Potem złożony system.”

</div>
