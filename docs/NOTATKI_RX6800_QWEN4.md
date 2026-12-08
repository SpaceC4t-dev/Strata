# Notatki: Qwen4 na RX 6800 (2026-12-08)

Prywatne notatki do forka. Cel: przyspieszyć **czytanie prompta** na tym komputerze. Porównujemy tylko z własnym
buildem, nie z oficjalnym wydaniem.

## Sprzęt i konfiguracja

- RX 6800 16 GB (gfx1030, PCIe 4.0 x16), Ryzen 7 3700X, 31 GiB RAM, Linux 7.3.7.
- rocBLAS z systemu: pakiet 7.2.0, biblioteka przedstawia się jako `5.2.0.`.
- `/home` (model, PLE, cache rozmów) i swap leżą na dysku TOSHIBA TR200 podpiętym przez USB. Jest też NVMe
  Samsung 970 EVO.
- Model: Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, kontekst 128K, `--kv int8 --kv-resident 32768 --prefill 4096`, MTP `--spec 3`.
- Wszystkie 10 240 ekspertów mieści się w VRAM (wolne ok. 870 MiB).
- Kod: `main` @ `3f72fa282` (silnik 0.1.77).

## Build

Silnik ma kształt modelu wkompilowany. `build-hip` to `flash_next`; dla Qwen4 jest `build-q4lite`
(`STRATA_GEOMETRY=q4_lite`, `STRATA_ENABLE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES=gfx1030`, Release).

```sh
cmake --build build-q4lite --target strata -j 10
```

## Stan serwera

- Profil `launch-gsq-rco-iq3_xxs-128k`, `http://127.0.0.1:8080`.
- Konfiguracja: `~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.json`. Zmienione:
  `exe` na `build-q4lite-8738/strata` (przebudowany z `main`, zawiera #8738 i #8397), w `env`
  `STRATA_ROCBLAS_TUNING` i `STRATA_PATTN_SM60=1`. Przebudowa: `cmake --build build-q4lite-8738 --target strata`.
  Wyłączenie #8397: usunąć `STRATA_PATTN_SM60` i uruchomić ponownie.
- Oryginał: ten sam plik z końcówką `.before-fresh-build`.
- Ponowne `strata launch` może nadpisać te zmiany (niesprawdzone).
- Po edycji konfiguracji działający serwer restartuje się tak:
  `strata runtime restart --profile … --plan --allow-source-migration`, potem to samo bez `--plan`
  z `--if-source-sha256` z planu. Zatrzymany wystarczy `strata runtime start --profile …`.

## Tabela rocBLAS (zrobiona, włączona)

Plik: `terminal/tools/hip/gfx1030-rocblas-5.2.0.txt` (182 wiersze, 149 z szybszym kernelem).

`strata_bench.py --long`, mediany z 3 przebiegów, bez tabeli i z tabelą jeden po drugim:

| Pomiar | Bez | Z tabelą |
|---|---|---|
| Prompt 4K | 1251 tok/s | 1429 tok/s |
| Prompt 16K | 1247 tok/s | 1435 tok/s |
| Prompt 32K | 1238 tok/s | 1413 tok/s |
| Agent, do 1. tokenu | 3,33 s | 2,82 s |
| Dekodowanie czat / agent | 85 / 92 tok/s | 90 / 92 tok/s |

Odpowiedzi w 6 próbach kontrolnych identyczne. Szerszego testu jakości nie było. Z tabelą jedna z 15 tur agenta
czekała 10,9 s (reszta 1,7–5,8 s), przyczyna nieznana.

**Po aktualizacji rocBLAS skalibrować od nowa.** Wersja `5.2.0.` nie zmienia się przy przebudowie pakietu.

Domyślna lista rozmiarów w `tune_rocblas` jest dla Flash-Next i nie pasuje do Qwen4. Rozmiary `N,K,ldy` dla Qwen4:

```
1,2048,1        4,8192,4        32,2048,64      128,2048,128    256,2048,256    256,8192,256    512,2048,512
1024,2048,1024  2048,512,2048   2048,2048,2048  2048,4096,2048  4096,2048,4096  8192,256,8192   8192,2048,8192
```

Progi `T`: 32 64 128 256 512 768 1024 1536 2048 3072 4096 8192 12288. Kalibracja (serwer zatrzymany):

```sh
cmake --build build-q4lite --target tune_rocblas
./build-q4lite/tune_rocblas --case T,N,K,ldy ... --tuning-out tabela.txt   # --case dla każdej pary rozmiar x T
```

Które rozmiary woła silnik, pokazuje `STRATA_ROCBLAS_VERBOSE=1` przy ustawionym `STRATA_ROCBLAS_TUNING`.

## Profil czytania prompta

`STRATA_PREFILL_TIMING=1`, tabela włączona, zapis cache na dysk wyłączony. Prompt 32K, 1390 tok/s:

| Blok | Udział | Największe części |
|---|---|---|
| Eksperci (MoE) | ok. 33% | gemm gate/up 17%, gemm down 10%, dequant 4% |
| Attention QSA | ok. 31% | qsa attn 22%, qsa proj 5%, qsa select 4% |
| GDN | ok. 21% | gdn 10%, recurrence 7%, out proj 3% |
| Hyper-connections | ok. 12% | |
| Reszta | ok. 3–5% | PLE 0,5% |

## Otwarte: pauzy GPU

Log: `the graphics driver paused the GPU for N ms ... while Linux moved memory the GPU uses`.

- Pierwsze zapytanie po starcie (4K): 24,2 s, czyli 150 tok/s zamiast ok. 1300.
- Prompt 16K w profilu, dwa razy: ok. 2,4 s (ok. 1170 zamiast ok. 1430 tok/s).
- 32K i drugie 4K: 0,2–0,3 s.

Przyczyna nieznana. Do sprawdzenia: swap, kompaktowanie pamięci, THP (`enabled=always`, `defrag=madvise`).

## Wyjaśnione: wolne krótkie odpowiedzi

Zapis na dysk USB spowalnia dekodowanie. Qwen4 czyta w tym czasie PLE z tego samego dysku (to wyjaśnienie
mechanizmu jest hipotezą; sam wpływ zapisu jest zmierzony).

| Wariant (200 tokenów) | Mediana |
|---|---|
| Domyślnie, po długich promptach (cache spada na dysk) | 33 tok/s |
| `--conversation-spill-mib 0` | 87 tok/s |
| `--ple-io mmap`, zapis cache włączony | 70 tok/s |
| Bez cache na dysku, sztuczny zapis na `/home` | 23 tok/s |
| Bez cache na dysku, taki sam zapis do tmpfs | 90 tok/s |

Nic w profilu nie zostało zmienione. Opcje: wyłączyć zapis cache (rozmowy wypchnięte z RAM czyta się od nowa) albo
przenieść cache i PLE na NVMe (niezmierzone).

Swap nie był przyczyną tego spowolnienia (prawie nie pracował w próbce, wariant B z tym samym swapem był szybki).

## Test `--prefill` (rozmiar porcji)

Skrócony test: jeden start serwera na wariant, 2 powtórzenia, zapis cache na dysk wyłączony, tabela rocBLAS włączona
(bez wierszy dla 16384, silnik bierze najbliższy próg 12288). W nawiasie przebieg z pauzą GPU.

| `--prefill` | Prompt 16K | Prompt 32K | Dekodowanie (1 próba) | Cache pożyczony na czas prompta |
|---|---|---|---|---|
| 4096 (obecne) | 1456 (670) | 1426, 1357 | 83 | 1,79 GiB |
| 8192 | 1518 (1212) | 1471 (1302) | 84 | 2,85 GiB |
| 16384 | 1576, 1583 | 1567, 1563 | 81 | 4,97 GiB |

16384 daje ok. +9-10% względem najlepszego czystego przebiegu 4096. Wszyscy eksperci zostają w VRAM, test hasła
przeszedł we wszystkich wariantach. Mała próbka: przed zmianą na stałe warto powtórzyć, dostroić tabelę dla 16384
(kalibracja tych rozmiarów trwa wyraźnie dłużej) i sprawdzić turę agenta (pożyczone sloty trzeba potem uzupełnić).
**Profil nadal ma 4096.**

## Przegląd forków i PR-ów upstream (2026-12-08)

Czytane były opisy i częściowo diffy. **Nic nie zostało nałożone ani zmierzone u nas.** Przejrzane: otwarte PR-y
`Niko1221/Strata` przefiltrowane po słowach w tytule, jeden raport z `docs/bench-results` i lista ostatnio aktywnych
forków (bez przeglądania ich gałęzi). Liczby niżej są autorów, nie nasze.

### Warte wzięcia (prompt)

1. **#8738, int8 dla ekspertów z "down" w i-kwantach.** Najlepszy trop. U nas log mówi
   `every chunk runs 40 of 40 layers on the FP16 path`, a `i8_d_type` w `engine/src/kernels/cuda/i8_expert.cuh` nie
   zawiera typów IQ (m.in. 18 = IQ3_XXS). Autor: GSQ-RCO-IQ3_XXS, +29-38% świeżego prefillu, ale na TITAN Xp (CUDA);
   HIP tylko się kompiluje. `git apply --check` przechodzi czysto (3 pliki, +19/-6). Eksperci to ok. 33% czasu prompta.
   Do zrobienia: nałożyć, `native_i8_parity` na gfx1030, pomiar, test jakości (int8 zmienia zaokrąglenia).
2. **#8397, `STRATA_PATTN_SM60=1` na HIP.** Cel: `qsa attn` (22% czasu). Autor na RX 6750 XT: +15-17% prefillu,
   24/24 needle. Poprawka G=8 z tego PR jest już w `main` (#7795), więc zostają dwa małe fragmenty w
   `qsa_pattn.cu`: warunek `STRATA_PATTN_BUILT` dla HIP i `sm6x_device()` sprawdzające wave32. Sam diff się nie
   nakłada. Sprawdzić `qsa_pattn_parity`.
3. **#7519, gęste GEMM-y jako W8A8 int8 (`STRATA_DENSE_I8=1`).** Autor: +8% (4K) i +20% (32K) na 2x RX 6900 XT, ale
   Flash-Next. Większy (+1259 linii, 9 plików), draft, nie bitowo zgodny. Nie sprawdzałem, czy się nakłada ani czy
   obsługuje kształty q4_lite.

### Raczej nie teraz

- #8400: tabela rocBLAS dla gfx1031. Mamy własną dla gfx1030.
- #8346 (`STRATA_Q4_OPT` na HIP): głównie dekodowanie, +5% na RX 7900 XTX.
- #8319 (`STRATA_IDX_FP16`): oszczędza VRAM przy długim kontekście, nie przyspiesza prompta.
- #8322 (`STRATA_Q6K_RDNA2`): tylko Q6_K, nasz model to IQ3_XXS.
- #8559: RX 6800 XT, `spec_min_p` 0.50 vs 0.70, +5,8% dekodowania dla 0.50 (tyle mamy).
- Raport RX 6900 XT (`docs/bench-results/2026-12-06-community-rx-6900-xt-...-q6k-384k`, fork `unixyo/Strata`,
  przepis `unixyo/strata-rdna2-gfx1030-recipe`): 2457 tok/s prompta na 16K, ale inny model (Q6_K) i autor nie
  zmierzył `main`, więc nie wiadomo, ile dają same łatki.

## #8738 nałożone i zmierzone (2026-12-08)

Gałąź `q4-i8-iq-down` (3 pliki), build w `build-q4lite-8738` (z `STRATA_BUILD_TESTS=ON`).
`native_i8_parity` na RX 6800: `all ok`. W logu: `40 of 40 layers on the int8 kernels` (wcześniej FP16).

Mediany z 3 powtórzeń, tabela rocBLAS włączona, zapis cache na dysk wyłączony:

| Wariant | 4K | 16K | 32K | Dekodowanie (1 próba) |
|---|---|---|---|---|
| bez łatki, `--prefill 4096` | zaburzone pauzami | 1456 | 1425 | 84 |
| z łatką, 4096 | 1689 | 1685 (+16%) | 1639 (+15%) | 84 |
| z łatką, 16384 | 1699 | 1708 | 1662 | 84 |

Hasło w długim tekście i 6 prób kontrolnych: poprawne, odpowiedzi identyczne z wariantem bez łatki. Z łatką
`--prefill 16384` daje już tylko ok. 1%, więc zostaje 4096. Nie zrobione: szerszy test jakości, długi kontekst,
włączenie w profilu.

### Test jakości narzędziami z repo i włączenie (2026-12-08)

Wyniki w `~/strata-quality-8738/`.

| | Bez łatki | Z łatką |
|---|---|---|
| `needle_bench.py` (32K x3, 128K głębokość 10%) | 4/4 | 4/4 |
| `strata bench run`, kontrole poprawności | 10/12 | 10/12 (te same I2, R4: format JSON) |
| `strata bench run`, prompt 4K / 16K | 1308 / 1194 tok/s | 1712 / 1676 tok/s |

Prompt 16K bez łatki w tym przebiegu był niżej niż w teście kontrolowanym (1456), więc za zysk przyjąć ok. 15%
z tamtego testu, nie z tego. Głębokości 128K 50% i 90% oraz 128K poza 10% nie były mierzone z łatką.

**Włączone w profilu:** `exe` = `build-q4lite-8738/strata`. Kopia sprzed zmiany: konfiguracja z końcówką
`.before-8738`. Łatka jest zacommitowana na gałęzi `q4-i8-iq-down`; po przebudowie z innej gałęzi w tym katalogu zniknie
z binarki.

## #8397 przeniesione, zmierzone i włączone (2026-12-08)

Scalone z `main`. Z PR wzięte dwa fragmenty
`qsa_pattn.cu` (poprawka G=8 była już w `main`), do tego test dla HIP w CMake i poprawione założenie w
`qsa_pattn_parity.cpp` (uznawał uruchomienie poza sm_6x za błąd). `qsa_pattn_parity` na RX 6800: 468 przypadków,
0 różnic.

Ta sama binarka, mediany z 3 powtórzeń, `STRATA_PREFILL_TIMING=1` w obu, zapis cache na dysk wyłączony:

| `STRATA_PATTN_SM60` | 4K | 16K | 32K | Dekodowanie (1 próba) |
|---|---|---|---|---|
| 0 | 1670 | 1686 | 1628 | 84 |
| 1 | 1691 | 1970 (+17%) | 1906 (+17%) | 84 |

Hasło i 6 prób kontrolnych: identyczne. `qsa attn` na 32K: 4961 -> 1994 ms.

Profil 32K po #8738 i #8397 (16,4 s GPU): GDN ok. 29%, eksperci ok. 25%, QSA ok. 25% (z tego attn 12%),
hyper-connections ok. 16%, router i shared ok. 4%. Następne cele: GDN i gęste mnożenia (`STRATA_GDN_PAIR`, #7519).

## PolyStrata i RedStrata (sprawdzone 2026-12-08)

Czytane README i wybrane dokumenty, nie kod. Nic nie przeniesione, nic nie zmierzone u nas.

- **PolyStrata** (`simplexai-labs/PolyStrata`): fork na silniku Straty z wieloma modelami (`strata-poly`). Qwen4 na
  AMD HIP: autorzy piszą, że nie mierzyli go na własnym sprzęcie. Jedna rzecz do wzięcia:
  **`STRATA_GDN_PAIR`** (`docs/models/qwen4.md`, "GDN prompt scan on AMD"): skan stanu GDN po dwie kolumny na falę,
  wynik bit w bit taki sam. Na RX 5700 XT skany 30 warstw 769 -> ok. 395 ms. U nas tego przełącznika nie ma;
  `gdn recurrence` to ok. 7% czasu prompta, więc zysk rzędu 3% (szacunek).
- **RedStrata** (`0FL01/RedStrata`, fork PolyStraty pod RDNA2/RDNA3, RX 6700 XT):
  `docs/goals/H-qwen4-prefill-roofline-1k`. Przejście ekspertów i gęstych produktów na int8 (MMQ) z `--prefill 4096`:
  ok. 280 -> 900 tok/s (UD-IQ3_S, nie bit w bit). Potwierdza kierunek int8 (nasze #8738). Ich druga zmiana
  (wsadowe dopisywanie warstwy MTP po prompcie, +15%) u nas raczej nic nie da: w profilu ten etap to 138 ms z 22,8 s.
- Upstream issue #8206 (RDNA2 prefill, Radeon 660M): na pakietach `.strata` ścieżka int8 jest na gfx1030 pusta.
  Dotyczy innego formatu niż nasz GGUF.

## Co zostało sprawdzone (dziennik)

| Sprawdzone | Wynik |
|---|---|
| Świeży build q4_lite z `main` | działa, 6/6 prób poprawnych |
| `strata_bench --long` na świeżym buildzie | prompt ok. 1240 tok/s, dekodowanie 83-90 tok/s |
| Domyślne rozmiary `tune_rocblas` | nie pasują do Qwen4 |
| Własna tabela rocBLAS | +14% prompta, włączona |
| Profil prompta | bez jednego dominującego bloku |
| Wolne krótkie odpowiedzi | zapis na dysk USB |
| Swap jako przyczyna powyższego | nie |
| `--prefill` 8192 / 16384 | 16384 obiecujące, ok. +10% |
| Pauzy GPU | zmierzone, przyczyna niezbadana (odłożone) |
| Forki i PR-y | trzy tropy na prompt (wyżej) |

## Następne kroki (kolejność)

1. ~~#8738~~ zrobione i włączone.
2. `--prefill 16384`: z int8 prawie nic nie daje, odłożone.
3. ~~#8397~~ zmierzone, +17%.
4. `STRATA_PF_FUSED=1`, `STRATA_SELECT_SIMT` 0/1/2 (domyślnie 2 na RDNA2), `STRATA_RDNA23` (czy dotyczy tej karty).
5. #7519 (dense int8).
6. Taktowanie: `power_dpm_force_performance_level=high` (`sudo`).
7. Poprawność: długi kontekst blisko 128K (dotąd mierzone najwyżej 32K), szerszy test jakości, `python tools/check`.

Odłożone: pauzy GPU, dekodowanie (`STRATA_HC_PERSIST=1`, MTP, drafting), przeniesienie cache i PLE na NVMe.

## Jak mierzyć

```sh
~/.local/share/strata/terminal/0.1.77/python/bin/python3.12 terminal/tools/strata_bench.py \
    --url http://127.0.0.1:8080 --long --out KATALOG_POZA_REPO
```

- Pierwsze zapytanie po starcie jest zawyżone przez pauzę GPU: najpierw rozgrzać serwer.
- Przy pomiarze sprawdzić w logu `paused the GPU` i `spilled`.
- Log silnika: `~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.engine.log`.
- Pierwszy benchmark (bez tabeli): `~/strata-bench-q4-0.1.77-fresh/`.
