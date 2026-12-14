# SIECI NEURONOWE – laboratorium

Architektura Transformer (Self-Attention) oraz douczanie przez preferencje (RLHF / DPO) na poziomie znaków

Repozytorium: [https://github.com/mateusz-kow/neural-networks-list-6](https://github.com/mateusz-kow/neural-networks-list-6)

Autor: Mateusz Kowalski 280543

---

## Część 1: Trening modelu bazowego

### Wnioski

W tej części udało się wytrenować model bazowy na imionach polskich, brytyjskich oraz amerykańskich. Finalny loss na zbiorze treningowym wynosił 2.3297.

#### Logi

```text
Załadowano 31268 imion (żeńskich: 14937, męskich: 16288).
Epoch 03 | Train Loss: 2.3846 | Test CE: 2.3768 | Test PPL: 10.77
Epoch 06 | Train Loss: 2.3552 | Test CE: 2.3491 | Test PPL: 10.48
Epoch 09 | Train Loss: 2.3429 | Test CE: 2.3385 | Test PPL: 10.37
Epoch 12 | Train Loss: 2.3342 | Test CE: 2.3334 | Test PPL: 10.31
Epoch 15 | Train Loss: 2.3297 | Test CE: 2.3281 | Test PPL: 10.26

--- Porównanie parametrów generacji (Temperature & Top-K) ---
Temp=0.5, top_k=5: ['Samen', 'Karie', 'Karta', 'Alisha', 'Sulia', 'Shar', 'Kande', 'Charisti']
Temp=0.8, top_k=10: ['Betty', 'Kersy', 'Karan', 'Minko', 'Shar', 'Kirain', 'Cunia', 'Laimonn']
Temp=1.2, top_k=None: ['Derona', 'Gugurmen', 'Bral', 'Lihca', 'Neynu', 'Serman', 'Cleyn', 'Thuvin']
```

## Część 2: Generacja tekstu (Temperature, Top-K) i DPO

### 2A. Symulacja DPO (preferencja: imiona żeńskie)

#### Wnioski

DPO został poprawnie zaimplementowany, gdyż w logach widać wyraźną preferencję modelu. Wraz ze wzrostem wartości `p`, imion żęńskich jest coraz więcej.

#### Logi

```text
Stan bazowy przed DPO:
  All: CE=2.328 (PPL=10.26) | Pref(F): CE=2.213 (PPL=9.14) | Rej(M): CE=2.360 (PPL=10.59)

>>> Eksperyment DPO dla prawdopodobieństwa preferencji p = 60% <<<
  [DPO Epoch 01] DPO Loss: 0.6939 | All: CE=2.346 (PPL=10.45) | Pref(F): CE=2.192 (PPL=8.95) | Rej(M): CE=2.402 (PPL=11.04)
  [DPO Epoch 02] DPO Loss: 0.6575 | All: CE=2.369 (PPL=10.68) | Pref(F): CE=2.199 (PPL=9.02) | Rej(M): CE=2.433 (PPL=11.39)
  [DPO Epoch 03] DPO Loss: 0.6369 | All: CE=2.389 (PPL=10.90) | Pref(F): CE=2.211 (PPL=9.12) | Rej(M): CE=2.461 (PPL=11.72)
  [DPO Epoch 04] DPO Loss: 0.6247 | All: CE=2.411 (PPL=11.14) | Pref(F): CE=2.227 (PPL=9.27) | Rej(M): CE=2.482 (PPL=11.96)
  [DPO Epoch 05] DPO Loss: 0.6145 | All: CE=2.429 (PPL=11.35) | Pref(F): CE=2.246 (PPL=9.45) | Rej(M): CE=2.498 (PPL=12.15)
  [DPO Epoch 06] DPO Loss: 0.5939 | All: CE=2.450 (PPL=11.59) | Pref(F): CE=2.257 (PPL=9.55) | Rej(M): CE=2.522 (PPL=12.45)
  Przykładowe generacje (p=60%): ['Marilie', 'Kyssala', 'Marina', 'Arisha', 'Piethira', 'Subryst', 'Marily', 'Peele', 'Peessie', 'Deessy']

>>> Eksperyment DPO dla prawdopodobieństwa preferencji p = 75% <<<
  [DPO Epoch 01] DPO Loss: 0.6666 | All: CE=2.394 (PPL=10.96) | Pref(F): CE=2.179 (PPL=8.84) | Rej(M): CE=2.515 (PPL=12.36)
  [DPO Epoch 02] DPO Loss: 0.6152 | All: CE=2.443 (PPL=11.50) | Pref(F): CE=2.194 (PPL=8.97) | Rej(M): CE=2.591 (PPL=13.34)
  [DPO Epoch 03] DPO Loss: 0.5927 | All: CE=2.479 (PPL=11.93) | Pref(F): CE=2.209 (PPL=9.11) | Rej(M): CE=2.638 (PPL=13.98)
  [DPO Epoch 04] DPO Loss: 0.5781 | All: CE=2.511 (PPL=12.31) | Pref(F): CE=2.225 (PPL=9.26) | Rej(M): CE=2.680 (PPL=14.58)
  [DPO Epoch 05] DPO Loss: 0.5569 | All: CE=2.527 (PPL=12.51) | Pref(F): CE=2.238 (PPL=9.37) | Rej(M): CE=2.690 (PPL=14.73)
  [DPO Epoch 06] DPO Loss: 0.5390 | All: CE=2.557 (PPL=12.90) | Pref(F): CE=2.253 (PPL=9.51) | Rej(M): CE=2.726 (PPL=15.27)
  Przykładowe generacje (p=75%): ['Canang', 'Narisa', 'Blienta', 'Andelia', 'Angella', 'Ceenelle', 'Anchlia', 'Fisha', 'Aniska', 'Sianna']

>>> Eksperyment DPO dla prawdopodobieństwa preferencji p = 90% <<<
  [DPO Epoch 01] DPO Loss: 0.6213 | All: CE=2.523 (PPL=12.47) | Pref(F): CE=2.232 (PPL=9.32) | Rej(M): CE=2.721 (PPL=15.20)
  [DPO Epoch 02] DPO Loss: 0.5128 | All: CE=2.611 (PPL=13.61) | Pref(F): CE=2.269 (PPL=9.67) | Rej(M): CE=2.864 (PPL=17.53)
  [DPO Epoch 03] DPO Loss: 0.4755 | All: CE=2.672 (PPL=14.47) | Pref(F): CE=2.293 (PPL=9.91) | Rej(M): CE=2.959 (PPL=19.27)
  [DPO Epoch 04] DPO Loss: 0.4629 | All: CE=2.743 (PPL=15.53) | Pref(F): CE=2.325 (PPL=10.23) | Rej(M): CE=3.068 (PPL=21.50)
  [DPO Epoch 05] DPO Loss: 0.4422 | All: CE=2.759 (PPL=15.78) | Pref(F): CE=2.331 (PPL=10.29) | Rej(M): CE=3.093 (PPL=22.04)
  [DPO Epoch 06] DPO Loss: 0.4347 | All: CE=2.792 (PPL=16.32) | Pref(F): CE=2.352 (PPL=10.51) | Rej(M): CE=3.132 (PPL=22.91)
  Przykładowe generacje (p=90%): ['Charia', 'Chrisiala', 'Nataina', 'Alyna', 'Micia', 'Mataria', 'Liesha', 'Somana', 'Maria', 'Korrona']

>>> Eksperyment DPO dla prawdopodobieństwa preferencji p = 100% <<<
  [DPO Epoch 01] DPO Loss: 0.5740 | All: CE=2.579 (PPL=13.18) | Pref(F): CE=2.262 (PPL=9.60) | Rej(M): CE=2.805 (PPL=16.53)
  [DPO Epoch 02] DPO Loss: 0.4162 | All: CE=2.825 (PPL=16.86) | Pref(F): CE=2.385 (PPL=10.86) | Rej(M): CE=3.173 (PPL=23.89)
  [DPO Epoch 03] DPO Loss: 0.3461 | All: CE=3.003 (PPL=20.15) | Pref(F): CE=2.479 (PPL=11.93) | Rej(M): CE=3.435 (PPL=31.02)
  [DPO Epoch 04] DPO Loss: 0.3121 | All: CE=3.108 (PPL=22.37) | Pref(F): CE=2.539 (PPL=12.66) | Rej(M): CE=3.579 (PPL=35.84)
  [DPO Epoch 05] DPO Loss: 0.2855 | All: CE=3.186 (PPL=24.20) | Pref(F): CE=2.584 (PPL=13.25) | Rej(M): CE=3.684 (PPL=39.80)
  [DPO Epoch 06] DPO Loss: 0.2706 | All: CE=3.244 (PPL=25.63) | Pref(F): CE=2.615 (PPL=13.66) | Rej(M): CE=3.757 (PPL=42.80)
  Przykładowe generacje (p=100%): ['Asaila', 'Natisa', 'Marca', 'Alisata', 'Lita', 'Maritha', 'Shelia', 'Nica', 'Serria', 'Ainna']
```

### 2B. Douczanie na własnych parach z probabilistycznych generacji

#### Wnioski

Po zaimplementowaniu zasady, która preferuje imiona mające od 5 do 8 liter oraz takie, które kończą się na samogłoskę, model zaczął generować imiona zbliżone do tej preferencji.

#### Logi

```text
Wygenerowani kandydaci z modelu bazowego:
['Dyrych', 'Astomara', 'Shima', 'Kuczy', 'Chun', 'Sanika', 'Rodrenio', 'Shilu', 'Kisek', 'Sharis', 'Kasa', 'Lisze', 'Marthrej', 'Alindis', 'Kiska', 'Jamer', 'Kylek', 'Jeamina', 'Lisha', 'Remara', 'Stary', 'Mari', 'Chond', 'Sucha', 'Andeeta', 'Jaszett', 'Javin', 'Silo', 'Balanch', 'Bralingo']

Zbudowano 16 własnych par (chosen, rejected):
  + Jeamina       >  - Shilu
  + Andeeta       >  - Jaszett
  + Sanika        >  - Javin
  + Shima         >  - Jamer
  + Sucha         >  - Kylek
  + Lisze         >  - Chond
  + Astomara      >  - Chun
  + Lisha         >  - Rodrenio

Douczanie DPO na własnych parach:
  [DPO Epoch 01] DPO Loss: 0.6726 | All: CE=2.329 (PPL=10.27)
  [DPO Epoch 02] DPO Loss: 0.5913 | All: CE=2.332 (PPL=10.30)
  [DPO Epoch 03] DPO Loss: 0.4940 | All: CE=2.337 (PPL=10.35)
  [DPO Epoch 04] DPO Loss: 0.4348 | All: CE=2.344 (PPL=10.43)
  [DPO Epoch 05] DPO Loss: 0.3848 | All: CE=2.354 (PPL=10.53)
  [DPO Epoch 06] DPO Loss: 0.3037 | All: CE=2.367 (PPL=10.66)
  [DPO Epoch 07] DPO Loss: 0.2649 | All: CE=2.380 (PPL=10.81)
  [DPO Epoch 08] DPO Loss: 0.2514 | All: CE=2.396 (PPL=10.98)
  [DPO Epoch 09] DPO Loss: 0.2084 | All: CE=2.413 (PPL=11.17)
  [DPO Epoch 10] DPO Loss: 0.1802 | All: CE=2.432 (PPL=11.38)
  [DPO Epoch 11] DPO Loss: 0.1677 | All: CE=2.452 (PPL=11.61)
  [DPO Epoch 12] DPO Loss: 0.1420 | All: CE=2.472 (PPL=11.85)
  [DPO Epoch 13] DPO Loss: 0.1282 | All: CE=2.493 (PPL=12.10)
  [DPO Epoch 14] DPO Loss: 0.1228 | All: CE=2.515 (PPL=12.36)
  [DPO Epoch 15] DPO Loss: 0.1021 | All: CE=2.536 (PPL=12.63)

Generacje PO douczeniu na własnych parach:
['Sisea', 'Cieka', 'Mieatanna', 'Samiema', 'Sutana', 'Emiania', 'Mallie', 'Kayay', 'Cuniea', 'Kaiaisa', 'Kisha', 'Meemanie', 'Samunde', 'Aleie', 'Kiszy']
```

---

Wykorzystanie generatywnej sztucznej inteligencji w ramach zadania ograniczało się głównie do wygenerowania kodu odpowiadającego za część drugą polecenia.
