# Notatki: Qwen4 na RX 6800 (2026-12-08)

Notatki do forka (repo jest publiczne). Cel: przyspieszyć Qwen4 na tym komputerze, najpierw **czytanie prompta**. Porównujemy tylko z własnym
buildem, nie z oficjalnym wydaniem.

## Sprzęt i konfiguracja

- RX 6800 16 GB (gfx1030, PCIe 4.0 x16), Ryzen 7 3700X, 31 GiB RAM, Linux 7.3.7.
- rocBLAS z systemu: pakiet 7.2.0, biblioteka przedstawia się jako `5.2.0.`.
- `/home` (model, PLE, cache rozmów) i swap leżą na dysku TOSHIBA TR200 podpiętym przez USB. Jest też NVMe
  Samsung 970 EVO.
- Model: Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, kontekst 128K, `--kv int8 --kv-resident 32768 --prefill 4096`, MTP `--spec 3`.
- Wszystkie 10 240 ekspertów mieści się w VRAM (wolne ok. 870 MiB).
- Kod bazowy: `3f72fa282` (silnik 0.1.77).

## Stan na teraz (2026-12-08)

**Od 2026-12-12 w użyciu jest Swift IQ3_S, nie IQ3_XXS:** patrz sekcja „Swift IQ3_S” niżej. Tabela poniżej opisuje
profil IQ3_XXS; te same przełączniki są w profilu Swift.

Profil `launch-gsq-rco-iq3_xxs-128k`, port 8080, **dostępny w sieci lokalnej** (patrz niżej), konfiguracja
`~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.json`.

| Zmiana | Gdzie w konfiguracji | Zysk na prompcie (zmierzony osobno) |
|---|---|---|
| tabela rocBLAS | `env STRATA_ROCBLAS_TUNING` | +14% |
| #8738 int8 ekspertów | w binarce | +15% |
| #8397 attention QSA | `env STRATA_PATTN_SM60=1` | +17% |
| rekurencja GDN | `env STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=1` | +2-3% |
| #7519 gęste int8 | binarka + 6 x `env STRATA_DENSE_I8*` | +12% |
| bez zapisu cache na dysk | `args --conversation-spill-mib 0` | (krótkie odpowiedzi, nie prompt) |
| krótkie czaty nie wypychają długich | `args --conversation-cache-min-tokens 2000` | (cache rozmów) |
| fused router/plan | `env STRATA_Q4_OPT=1` | dekodowanie +5-10% |

Prompt 32K: ok. 1240 tok/s na świeżym buildzie, ok. 2200 tok/s po zmianach (z różnych przebiegów, orientacyjnie).
Dekodowanie: `Q4_OPT` daje +5-10%; mieszanka z MTP ok. 109 tok/s (zmierzone z włączonym `Q4_OPT`).

**Start (np. po restarcie komputera):** `strata runtime start --profile launch-gsq-rco-iq3_xxs-128k --wait 600`;
stop: `strata runtime stop --profile …`. Autostartu nie ustawiałem.

**MTP w użyciu:** warstwa drafta wbudowana w GGUF od ISTA-DASLab (`blk.40`, pliki w `prepared/…/mtp-rt-blk40`):
eksperci Q4_K, projekcje Q8_0, hyper-connections BF16; ok. 540 MiB VRAM; `--spec 3 --spec-min-p 0.5`.

**Binarka:** `build-q4lite-main/strata`, przebudowana z `main` (`bc15b47c3`) i wpisana w `exe`. Sprawdzona: 6/6 prób z `t.py` poprawnych.
Poprzednia: `build-q4lite-q4opt/strata`, kopia
konfiguracji `.before-rebuild`. Przebudowa: `cmake --build build-q4lite-main --target strata`.

**Start przez SSH:** konto `user` jest w grupie `render` (dodane 2026-12-08). W sesjach otwartych wcześniej
(np. stary serwer tmux) uruchamiać przez `sg render -c '…'`.

**Git:** na `main` (i na GitHubie) są #8738, #8397, #7519, tabela rocBLAS, test GDN i te notatki. Dekodowanie
(`Q4_OPT`) też jest na `main`.

**Cofanie:** kopie konfiguracji z końcówką `.before-fresh-build` (oryginał), `.before-8738`, `.before-8397`,
`.before-gdn`, `.before-7519`, `.before-lan`, `.before-main-build`, `.before-mintokens`. Kopie `.before-7519`
do `.before-main-build` mogą wskazywać na usunięty katalog `Strata-dense`: po przywróceniu poprawić `exe`. Zatrzymać serwer, przywrócić plik, `strata runtime start --profile …`.
Ponowne `strata launch` może nadpisać zmiany (niesprawdzone). Działający serwer po edycji konfiguracji restartuje się
przez `strata runtime restart --profile … --plan --allow-source-migration`, potem bez `--plan` z
`--if-source-sha256` z planu.

**Nie sprawdzone:** pełne `python tools/check` (przeszły tylko kroki host-* i docs, reszta przerwana na życzenie),
długie zadania z kodem, praca przez wiele godzin ze wszystkimi zmianami naraz.

## Dostęp z sieci (2026-12-08)

- Słucha na `0.0.0.0:8080`; z innej maszyny `http://<adres-tego-komputera>:8080` (adres: `ip -4 addr`; z DHCP może się zmienić).
- Wymaga klucza API. Klucz jest w polu `api_key` konfiguracji (plik ma prawa 600). Odczyt:
  `python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.json")))["api_key"])'`
- Połączenie jest po HTTP (bez szyfrowania): tylko w zaufanej sieci, nie przekierowywać portu z routera.
- Adres ustawia **drugi plik**: `~/.config/strata/profiles/launch-gsq-rco-iq3_xxs-128k.json`, `overrides.host`.
  Samo `host` w konfiguracji silnika nie działa przy `strata runtime start`.
- Powrót do tylko lokalnego: `overrides.host` = `127.0.0.1` w tym pliku, restart. Kopie sprzed zmiany:
  `…/launch/gsq-rco-iq3_xxs-128k.json.before-lan` i `…/launch/profile-gsq.before-lan`.
- `strata launch --status` i `runtime` nadal pokazują `127.0.0.1`; faktyczny nasłuch pokaże `ss -tln`.

## Inne karty (raporty społeczności z `docs/bench-results`, nie sprawdzane przeze mnie)

Różne wersje modelu, silnika i narzędzia, więc tylko orientacyjnie.

| Karta | Model | Prompt 16K | Dekodowanie |
|---|---|---|---|
| RTX 5090 | UD-Q4_K_XL | 8400 | 233 (MTP 293) |
| RTX 4090 | IQ3_XXS | 5400 | 258 |
| RTX 4070 | UD-Q4_K_XL | 4580 | 133 |
| RTX 3090 | UD-Q4_K_M | 4410 | 144 |
| RX 7900 XTX | UD-Q4_K_XL | 3400-3770 | 116 (MTP) |
| R9700 | GSQ-RCO IQ3_XXS | ok. 3200 | ok. 85 |
| RX 6900 XT | Q6_K | 2460 | 104 |
| **RX 6800 (ta)** | GSQ-RCO IQ3_XXS | ok. 2250 | ok. 90 czat, ok. 110 mieszanka |
| RTX 2080 Ti | Q4_K_M | 1740 | 90 |
| Radeon VII | IQ3_XXS | 515 | 50 |

## Build

Silnik ma kształt modelu wkompilowany (`build-hip` to `flash_next`). Dla Qwen4:

```sh
cmake -S engine -B build-q4lite-X -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build build-q4lite-X --target strata -j 10
```

Testy kerneli (serwer zatrzymany): `native_i8_parity`, `STRATA_PATTN_SM60=1 qsa_pattn_parity`, `hip_gdn_rec_head`.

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

## Pauzy GPU: pierwsze obserwacje (badanie niżej)

Log: `the graphics driver paused the GPU for N ms ... while Linux moved memory the GPU uses`.

- Pierwsze zapytanie po starcie (4K): 24,2 s, czyli 150 tok/s zamiast ok. 1300.
- Prompt 16K w profilu, dwa razy: ok. 2,4 s (ok. 1170 zamiast ok. 1430 tok/s).
- 32K i drugie 4K: 0,2–0,3 s.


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

Zapis cache jest teraz **wyłączony** (rozmowy wypchnięte z RAM czyta się od nowa). Przeniesienie cache i PLE na NVMe:
niezmierzone, na razie brak dostępu do NVMe.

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
**Profil ma 4096** (z #8738 zysk z 16384 spadł do ok. 1%).

## Przegląd forków i PR-ów upstream (2026-12-08)

Stan z chwili przeglądu (przed nakładaniem łatek; wyniki u nas są w kolejnych sekcjach). Czytane były opisy i częściowo diffy. Przejrzane: otwarte PR-y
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
`.before-8738`. Scalone z `main`.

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

## Rekurencja GDN: własne przełączniki silnika (2026-12-08, włączone)

Nie trzeba przenosić `STRATA_GDN_PAIR` z PolyStrata: silnik ma `STRATA_GDN_HEAD=1` i `STRATA_GDN_PP`.
`hip_gdn_rec_head` (po przestawieniu wymiarów w teście na te z kompilacji) na q4_lite: 32/32 identyczne.

| Ustawienie | 16K | 32K | Rekurencja GDN na 32K |
|---|---|---|---|
| bez | 1977 | 1921 | 1740 ms |
| `HEAD=1` | 1992 | 1940 | 1295 ms |
| `HEAD=1 PP=1` (włączone) | 2016 | 1971 | 972 ms |
| `HEAD=1 PP=2` | 2013 | 1971 | 996 ms |

W profilu `env`: `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=1`. Kopia sprzed zmiany: `.before-gdn`.

## #7519: gęste mnożenia w int8 (2026-12-08, włączone)

Gałąź `q4-dense-i8` (kopia `~/repos/Strata-dense`, build `build-q4lite-dense`), konflikty rozwiązane ręcznie.
Przełączniki: `STRATA_DENSE_I8=1` + `_ROT`, `_QV2`, `_ROT64`, `_F32O`, `_UPMIX`. Ta sama binarka, mediany z 3:
4K 1961 -> 2206, 16K 2029 -> 2268, 32K 1976 -> 2209 tok/s (+12%), dekodowanie bez zmian. 6 prób kontrolnych
identycznych.

Test jakości (`~/strata-quality-7519/`, int8 wył. / wł.): `needle_bench.py` 32K i 128K na 10/50/90: 6/6 / 6/6;
`strata bench run`: kontrole 10/12 / 11/12 (I2 w obu: format JSON), narzędzia 4/4 w obu; prompt 4K 2001 / 2244,
16K 1941 / 2157 tok/s; dekodowanie bez zmian. To mały test; długich zadań z kodem nie sprawdzano.

**Włączone w profilu:** `exe` = `~/repos/Strata-dense/build-q4lite-dense/strata` (kod na `main`; nie usuwać
tej kopii roboczej, dopóki `exe` na nią wskazuje) i sześć zmiennych `STRATA_DENSE_I8*`.
W `args` dodane `--conversation-spill-mib 0` (zapis cache rozmów na dysk USB spowalniał krótkie odpowiedzi).
Kopia sprzed obu zmian: `.before-7519`.

## Pauzy GPU: badanie (2026-12-08)

**Mechanizm.** Sterownik (KFD) wstrzymuje kolejki GPU procesu, gdy Linux rusza strony pamięci hosta, które karta
mapuje. Czas widać w `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`; silnik zgłasza go w logu
(`the graphics driver paused the GPU for N ms`). Zwykłe logi jądra nic o tym nie mówią (brak resetów, OOM, błędów).

**Warunki.** 31 GiB RAM, swap 2 GiB na dysku USB zapełniony w 100%, THP `always`, `compaction_proactiveness=20`.
Silnik ma ok. 16 GiB RSS, w tym ok. 11,3 GiB kopii ekspertów zarejestrowanej w sterowniku, choć wszystkie 10240
ekspertów jest w VRAM.

**Kto wywołuje** (kprobe na `kfd_process_evict_queues`, 235 zdarzeń; to liczba, nie czas):

| Źródło | Udział |
|---|---|
| kompaktowanie pamięci (`kcompactd0`, `khugepaged`) | ok. 63% |
| `munmap` przez sam silnik (ścieżka SVM) | ok. 31% |
| odzyskiwanie pamięci / swap (`kswapd0`) | ok. 3% |
| zamykanie procesu i inne | ok. 3% |

**`STRATA_ARENA_PIN_GIB=none`** (nie rejestruje kopii ekspertów w sterowniku), łączny czas pauz na przebieg:

| Przebieg | obecnie | bez rejestracji |
|---|---|---|
| 1 | 723 ms | 269 ms |
| 2 | 1555 ms | 5432 ms |

Rozrzut większy niż różnica: **brak wykazanego efektu, nie włączone.** Prompt 32K bez zmian (1966-1988 tok/s).

**Czego nie wiadomo.** Długich pauz 7-40 s (pierwsze zapytanie po starcie) nie odtworzono. Nie zmierzono czasu
poszczególnych źródeł. Nie ustalono, które `munmap` w silniku wywołują wstrzymania.

**Do sprawdzenia (zmiany systemowe, za zgodą):** `vm.compaction_proactiveness=0`, THP `madvise`. Po kilka
przebiegów na wariant. Priorytet niski.

**Pliki:** `~/strata-pauses-2026-12-08/` (`trace.sh` uruchamiany przez sudo: `sh trace.sh wynik.txt plik-stop`;
`abpin.sh`, `abpin.out`, `evmon.py`, `evmon.out`, `trace.out.gz`, `ptrace.py` czyta `./trace.out`).
`abpin.sh` odwołuje się do katalogu tymczasowego (`pf.py`, `t.py`), więc po restarcie trzeba je podmienić.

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

## Dekodowanie (rozpoczęte 2026-12-08)

- #8346 w wersji z PR już nie pasuje: `main` ma te ścieżki pod `STRATA_Q4_OPT`, ale na AMD włącza je tylko
  `STRATA_RDNA23` (silnik przyjmuje wyłącznie RX 7900 XT i RX 6700 XT; część wymaga AVX-512, którego 3700X nie ma).
- Gałąź `q4-decode-opt` (kopia `~/repos/Strata-decode`, build `build-q4lite-decode`, na bazie `q4-dense-i8`):
  połączone kernele router+plan kompilowane na HIP wave32 (emulacja `__match_any_sync` z #8346), części PDL/MTP-pick
  zostają tylko dla CUDA, nowy opt-in `STRATA_Q4_OPT=1` w `q4_opt.hpp`.
- Zmierzone, ta sama binarka, 2 przebiegi na wariant na przemian (`~/strata-decode-q4opt/`), `Q4_OPT` 0 -> 1:
  krótka odpowiedź 91 -> 97 tok/s, po prompcie 4K 86 -> 95, po 16K 86 -> 90, 1200 tokenów 116-120 -> 128-130.
  Prompt bez zmian, kontrole 11/12 w obu. Odpowiedzi różnią się sformułowaniami (inne zaokrąglenia); wariant
  włączony jest powtarzalny. Nie zrobiono testu hasła ani testu zgodności samych kerneli.
- **Włączone** (`env STRATA_Q4_OPT=1`, `exe` = `build-q4lite-q4opt/strata`). Test na działającym serwerze
  (`~/strata-decode-q4opt/live.out`): hasło 6/6 (32K i 128K), kontrole 11/12, narzędzia 4/4, `stab.py` 0 problemów,
  `evict.py` ok, log bez błędów. Cofanie: kopia `.before-q4opt`. Kod jest na `main`.
- Autor #8346 na RX 7900 XTX: ok. +5% bez MTP, 1,6-4% z MTP.

## Co zostało sprawdzone (dziennik)

| Sprawdzone | Wynik |
|---|---|
| Świeży build q4_lite z `main` | działa, 6/6 prób poprawnych |
| `strata_bench --long` na świeżym buildzie | prompt ok. 1240 tok/s, dekodowanie 83-90 tok/s |
| Domyślne rozmiary `tune_rocblas` | nie pasują do Qwen4 |
| Własna tabela rocBLAS | +14% prompta, włączona |
| Wolne krótkie odpowiedzi | zapis na dysk USB; zapis cache wyłączony |
| Swap jako przyczyna powyższego | nie |
| `--prefill` 8192 / 16384 | bez #8738 ok. +10%, z nim ok. 1%; zostaje 4096 |
| #8738 | +15%, włączone |
| #8397 | +17%, bit w bit, włączone |
| `STRATA_GDN_HEAD` / `PP` | +2-3%, bit w bit, włączone |
| `STRATA_GDN_PAIR` (PolyStrata) | niepotrzebny, mamy odpowiednik |
| #7519 | +12%, test jakości bez pogorszenia, włączone |
| Pauzy GPU | głównie kompaktowanie i `munmap`; brak naprawy |
| `STRATA_ARENA_PIN_GIB=none` | brak wykazanego efektu |

## MTP (2026-12-08)

`~/strata-mtp-2026-12-08/mtp.py`: 8 różnych zapytań, łączne tokeny / łączny czas dekodowania, 2 przebiegi.

| `--spec` (próg 0,5) | tok/s | drafty przyjęte |
|---|---|---|
| bez MTP (`--spec 2`) | 76 | ok. 56% |
| 2 | 101-103 | 3061/3500 |
| **3 (domyślne, zostaje)** | **108-110** | 3650/4490 |
| 4 | 105-106 | 3738/4955 |
| 6 | 101-104 | 3700/5200 |

Progu `--spec-min-p` **nie udało się zmierzyć**: serwer dla Qwen4 GGUF zawsze wpisuje 0,5 (`gguf_spec_args` w
`strata_control/qwen4_family.py`), a podanie `--mtp` wprost w `args` kończy się wycięciem MTP. Wymagałoby to zmiany
kodu; odpuszczone jako mało obiecujące.

## Stabilizacja (2026-12-08)

Na włączonej konfiguracji, binarka z `main` (`~/strata-stability-2026-12-08/`):

- Testy kerneli: `native_i8_parity` all ok, `qsa_pattn_parity` 468/0, `hip_gdn_rec_head` 0 błędów. 6 prób kontrolnych
  identycznych.
- `stab.py` (rozmowa do ok. 127K, kod kontrolny z dowolnej wcześniejszej tury, narzędzia, krótkie rozmowy obok):
  wszystkie kody i wywołania narzędzi poprawne, silnik się nie restartował, RAM +ok. 350 MiB, dwie pauzy GPU
  po ok. 0,46 s. Przebieg do 114K z zadaniem z kodem: 0 problemów (kodu nie uruchamiano, tylko składnia).
- Powyżej 128K serwer odmawia (poprawnie; nie obcina).
- **Znalezione i naprawione:** bez zapisu na dysk 5 krótkich rozmów wypychało długą z cache (limit 4 rozmów), więc
  była czytana od nowa (114K: ok. 52 s). Dodane `--conversation-cache-min-tokens 2000`; test `evict.py`:
  po 6 krótkich 40543 z 40573 tokenów z cache. Cztery inne **długie** rozmowy nadal wypchną piątą.
- Nie sprawdzone: wiele godzin pracy, prawdziwy agent na dużym repozytorium, obrazy.

## `STRATA_PF_FUSED` i realny sufit (2026-12-08)

**`STRATA_PF_FUSED=1`: brak zysku, nie włączone.** Ta sama binarka, warianty na przemian po 2 przebiegi, po 3
powtórzenia, `STRATA_PREFILL_TIMING=1` w obu (`~/strata-pffused-2026-12-08/`):

| Prompt | bez | z |
|---|---|---|
| 4K | ok. 2090-2290 | ok. 2070-2270 |
| 16K | ok. 2160-2270 | ok. 2230-2280 |
| 32K | ok. 2190-2200 | ok. 2190-2200 (jeden odczyt 1866) |

W logu nie ma komunikatu o fused kernelach, więc przełącznik prawdopodobnie nic tu nie zmienia (w kodzie nie
sprawdzone). Próby kontrolne czwartego przebiegu przerwał limit czasu; w pierwszych trzech odpowiedzi identyczne.

`STRATA_SELECT_SIMT=2` jest już włączone domyślnie na tej karcie (log: `FP32 tiled scorer`).
`STRATA_HC_PERSIST=1` dotyczy weryfikacji przy dekodowaniu, nie prompta.

**Profil czytania prompta po wszystkich zmianach** (32K, 14,4 s GPU, czas całkowity 14,41 s, więc ogranicza karta):

| Blok | Udział |
|---|---|
| Eksperci | ok. 32% (w tym `gemm gate/up` 25%) |
| Attention QSA | ok. 26% (`attn` 14%, `select` 6%, `proj` 5%) |
| GDN | ok. 20% |
| Hyper-connections | ok. 20% |

### Realny sufit

To **szacunek**, nie zmierzona ani wyliczona granica: prompt ok. 2400-2500 tok/s (teraz ok. 2200). Nie ma jednego
wąskiego gardła: 20% szybszy największy blok to ok. 7% całości i wymaga pisania kerneli. Limit mocy 203 W jest już
maksymalny (`power1_cap_max`); zostaje overclocking, raczej kilka procent. Dekodowanie: najwyżej kilka procent.
W pracy z agentem więcej da cache rozmów (ponowne czytanie 114K to ok. 52 s), czyli dysk NVMe.

### Gdzie został największy zysk: NVMe (wniosek, niezmierzone)

Tylko dla długich rozmów, które wypadają z cache (np. więcej niż 4 długie naraz): dziś są czytane od nowa (114K to
ok. 52 s). Na NVMe można by znów włączyć zapis cache na dysk (usunąć `--conversation-spill-mib 0`). Nie przyspieszy
to czytania nowego prompta, a przy jednej rozmowie nic nie da. Czas odczytu rozmowy z NVMe i wpływ zapisu na
dekodowanie trzeba zmierzyć. Zmierzone jest tylko to, że zapis na dysk USB spowalnia (87 -> 33 tok/s), a zapis do
tmpfs nie. Na razie brak dostępu do NVMe.

## Swift IQ3_S (od 2026-12-12)

**Model w użyciu od 2026-12-12:** Swift-Qwen4-35B-A3B GSQ-RCO-IQ3_S (UkisAI). Profil `launch-swift-iq3_s-128k`,
konfiguracja `~/.local/state/strata/launch/swift-iq3_s-128k.json`, start/stop: `./serwer.sh [start|stop|status]` w repo.
Słucha tylko na `127.0.0.1:8080`, bez klucza API.

- Te same przełączniki `env` co w profilu IQ3_XXS (tabela rocBLAS, `PATTN_SM60`, `GDN_HEAD/PP`, 6 x `DENSE_I8*`, `Q4_OPT`),
  binarka `build-q4lite-main/strata`. W logu: `40 of 40 layers on the int8 kernels`, tabela rocBLAS wczytana.
- **Nie wszyscy eksperci w VRAM:** 9525 z 10240 (ok. 93%), wolne ok. 680 MiB. IQ3_XXS mieścił wszystkich.
- Warstwa MTP i profil ekspertów są **pożyczone** z katalogu IQ3_XXS (`mtp-rt-blk40`, `expert-profile-40x256.bin`).
- Profil IQ3_XXS już nie wystartuje: brak `~/gguf/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` (PLE), w jego
  konfiguracji nie ma też `api_key`. Porównania obu modeli tego samego dnia przez to nie ma.

### Pomiar (2026-12-13)

`strata_bench.py --long`, mediany z 3 przebiegów, po rozgrzewce, w czasie pomiaru 0 pauz GPU
(`~/strata-bench-swift-2026-12-13/`):

| Pomiar | Swift IQ3_S | IQ3_XXS z 2026-12-08 (inne skrypty) |
|---|---|---|
| Prompt 4K | 2247 tok/s (pierwszy przebieg 1722) | ok. 2090-2290 |
| Prompt 16K | 2267 tok/s | ok. 2160-2270 |
| Prompt 32K | 2196 tok/s | ok. 2190-2200 |
| Dekodowanie czat | 86 tok/s (78-111) | ok. 97 (krótka odpowiedź, `Q4_OPT`) |
| Agent: cache / do 1. tokenu / dekodowanie | 71% / 1,64 s / 89 tok/s | |

Prompt na tym samym poziomie. Dekodowanie wygląda na ok. 10% niższe (brakujący eksperci w VRAM, pożyczone MTP?),
ale to inne skrypty i inny dzień, więc niepewne.

### Przegląd PR-ów i forków pod RDNA2 (2026-12-13)

PR-y upstream od 2026-12-07 i commity forków AMD od 2026-12-08 (pancake-strata, RedStrata, GCNStrata, Strata-Red, unixyo,
PolyStrata, Lokza, schmittcn). Liczby są autorów, nie nasze.

| PR | Co | Dla nas |
|---|---|---|
| #9544 | `STRATA_RDNA23` przyjmuje RX 6800 XT (gfx1030). Autor (6800 XT, Windows, IQ3_XXS, bez AVX-512): `RDNA23=1` prompt +10%; z `RDNA23_EXACT=1` dekodowanie +9%, prompt -4% | **najlepszy trop**; RX 6800 (60 CU) PR celowo odrzuca, trzeba dopisać |
| `STRATA_SPEC_COST=1` | w `qwen4_family.py` wpisane dla wierszy IQ3_S i IQ2_S (MTP z kosztem) | w konfiguracji Swift brak (robiona ręcznie) |
| #9580 | EXPDEC: wiersze down IQ3_S/IQ3_XXS dla q4_lite, dekodowanie | działa tylko z `RDNA23`; autor nie mierzył |
| #9516 | `STRATA_GR_DOWN_PF=2`, dekodowanie +3-6% na 7900 XT | słabe, na granicy szumu |
| #9510 | kernele IQ2/IQ3 wave32 | tylko kompilowane, nieuruchomione |
| #9204 | GDN commit bez martwych obliczeń | bit w bit, zysk w szumie |
| #9674 | +27% prompta na RX 6900 XT | silnik Qwen3.6 (`q36`), nie q4_lite |
| #9561 | tabela rocBLAS 5.8.0 | mamy 5.2.0 |
| #9492, #9531, #9518, #9506, #9509 | RDNA3 (gfx11, WMMA) | nie dla RDNA2 |

Forki: od 2026-12-08 nic nowego pod gfx1030. Nasz `main` jest 181 commitów za `upstream/main` (0.2.30, silnik 0.1.79);
nic konkretnego pod RDNA2 tam nie widać (poprawka wyścigu `--kv-grow` na HIP, której nie używamy).

### `STRATA_SPEC_COST=1` (2026-12-13): brak zysku, nie włączone

`strata_bench.py --long`, mediany z 3 (`~/strata-bench-speccost-2026-12-13/B-speccost`). Bez: poranny pomiar wyżej
(przebieg kontrolny `A-bez` przerwany, żeby nie tracić czasu).

| | bez (rano) | `SPEC_COST=1` |
|---|---|---|
| Prompt 4K / 16K / 32K | 2247 / 2267 / 2196 | 2151 (jeden przebieg 1106) / 2265 / 2195 |
| Dekodowanie czat | 86,1 (78-111) | 82,9 (75-110) |
| Agent: dekodowanie / do 1. tokenu | 89,1 / 1,64 s | 88,5 / 1,67 s |

W szumie. Zmienna przekazywana do silnika (sprawdzone w `/proc/<pid>/environ` dla innych zmiennych), silnik jej nie loguje.
Konfiguracja przywrócona z `.before-speccost`. Wrócić tylko, jeśli coś innego (np. `RDNA23`) zmieni zachowanie MTP.

**Zasada od teraz:** zmiany z zyskiem w granicach szumu nie są włączane, chyba że razem z innymi dają wyraźny zysk.

### Szybki test (od 2026-12-13)

`~/strata-rdna23-2026-12-13/quick.py ETYKIETA`: rozgrzewka (krótka + prompt 2K), 3 świeże prompty ok. 8K (tekst
`strata_bench`: mało różnych tokenów, więc wynik nie zależy od czytania PLE z dysku; pierwsza wersja z tekstami `docs/` zależała), 4 pytania x 256 tokenów x 2 rundy, `temperature 0`, bez myślenia; prędkości z `timings` silnika; wynik w
`ETYKIETA.json` (z odpowiedziami do porównania). Ok. 1 min na wariant zamiast ok. 12 min `strata_bench --long`.
`ab.sh` w tym samym katalogu przełącza warianty (`exe`, `env`), restartuje serwer i sprawdza `env` silnika w `/proc`.

### `STRATA_RDNA23` na RX 6800 (2026-12-13, w toku)

Gałąź `q4-rdna23-rx6800`: diff #9544 nałożony czysto, do tego blok dla RX 6800 w `engine/include/strata/core/rdna23_opt.hpp`
(gfx1030, 30 lub 60 CU, 14-18 GiB, nazwa `RX 6800` bez ` XT` albo nazwa ogólna z PCI 0x73BF) i 4 przypadki w
`rdna23_match_test.cpp`. Karta przedstawia się jako `AMD Radeon RX 6800`, gfx1030, 60 CU (`rocminfo`). Na RX 6800 trafia na
ścieżkę RX 6700 XT, strojoną pod 40 CU. Build: `build-q4lite-rdna23` (działająca binarka `build-q4lite-main` bez zmian).
Build i `rdna23_match_test`: ok. Silnik przyjmuje kartę (`armed CPU share on AMD Radeon RX 6700 XT (gfx1031)`, nazwa
z kodu, bo karta idzie ścieżką 6700 XT), bez `refused`.

Szybki test (`~/strata-rdna23-2026-12-13/ab.sh`, `ab.out`, `*.json`), ta sama binarka, kolejność jak w tabeli:

| Wariant | Dekodowanie (mediana z 8) | Prompt ok. 8K | Eksperci w VRAM |
|---|---|---|---|
| bez (1.) | 82,8 | 969 (zimny) | 9526 |
| `RDNA23=1` | **87,9** | 1416 | 9741 |
| `RDNA23=1 EXACT=1` | 83,0 | 1216 | 9524 |
| bez (2.) | 81,2 | 1471 | 9526 |

- Dekodowanie z `RDNA23=1` szybsze w każdym z 8 pytań (+4 do +10%, ok. +6-8%); między dwoma „bez” ok. 2%.
- `EXACT` nic nie daje (u autora PR na 6800 XT +9%).
- Prompt: z `RDNA23` raczej wolniej. **Liczby prompta z tego testu są niewiarygodne:** teksty z `docs/` mają wiele
  różnych tokenów i czas zależy od czytania PLE z dysku (patrz „Sufit wydajności”), nie od wariantu.
- Odpowiedzi przy `temperature 0` różnią się nawet między dwoma startami bez zmian (1/8 identycznych), więc z odpowiedzi
  nie da się ocenić, czy ścieżka coś zmienia.
- Powtórka (`ab2.sh`, `ab2.out`, `v2-*.json`): `quick.py` z tekstem `strata_bench` (36 różnych słów, PLE bez
  znaczenia) i rozgrzewką promptem 2K, warianty na przemian:

  | Wariant | Prompt 8K (mediana z 3) | Dekodowanie (mediana z 8) |
  |---|---|---|
  | bez (1.) | 2282 | 81,7 |
  | `RDNA23=1` (1.) | 2101 | 80,3 |
  | bez (2.) | 2277 | 80,2 |
  | `RDNA23=1` (2.) | 2115 | 83,6 |

  Prompt **-7%** w obu parach. Dekodowanie: średnio ok. +1%, w szumie (pierwszy test +6-8% się nie powtórzył).
- **Wniosek: `RDNA23` na RX 6800 odrzucone, nie włączone.** Ścieżka jest strojona pod RX 6700 XT (40 CU). Odpada też #9580
  (działa tylko z `RDNA23`). Zmiany kodu odłożone w `git stash` („proba RDNA23 na RX 6800 …”; gałąź `q4-rdna23-rx6800` nie ma commita), build `build-q4lite-rdna23` zostaje jako zapis próby.
  Serwer wrócił na `build-q4lite-main`, konfiguracja z `.before-rdna23`.

## Sufit wydajności: sesja badawcza (2026-12-13)

Pliki: `~/strata-ceiling-2026-12-13/` (`prof.sh`, `prof.py`, `prof.out`, `engine-prof.log`). Przebieg: Swift IQ3_S,
binarka `build-q4lite-main`, `STRATA_PREFILL_TIMING=1` i `STRATA_VERIFY_PROFILE=1`, jeden świeży prompt 29 751 tokenów
z tekstów `docs/*.md`, potem 4 pytania x 256 tokenów; zegar i moc z `hwmon` co 0,2 s. Profilu dekodowania silnik nie
wypisał (raport pojawia się prawdopodobnie przy zatrzymaniu, a log był zebrany wcześniej): część o dekodowaniu to
**rachunek**, nie pomiar sekcji.

### Najważniejsze: PLE z dysku USB to 42% czasu prompta (zmierzone)

Prompt 29 751 tokenów: **1221 tok/s, 24,4 s, z czego PLE 10,1 s (41,8%)**. Bez PLE GPU liczy 14,1 s (ok. 2110 tok/s,
zgodnie z `strata_bench`).

- Tabela PLE (`per_layer_token_embd`) to plik `~/gguf/Swift-…-00002-of-00002.gguf`: 38,15 GiB, BF16, 20,5 mld wartości,
  ok. 160 KiB na każdy token słownika (wszystkie 40 warstw). Leży na dysku USB TOSHIBA TR200.
- Silnik ostrzega przy starcie: `--ple-io direct measures slow here (14936 rows/s, about 61 MB/s of random 4 KiB reads)`.
  Tryb `direct` omija page cache.
- `strata_bench` używa tekstu z małą liczbą różnych tokenów, więc PLE prawie nie widać (dlatego 8.12 w profilu było
  0,5%). W prawdziwej pracy (kod, różnorodny tekst) PLE jest największym pojedynczym kosztem prompta.
- Możliwości (niezmierzone): `--ple-io mmap` (page cache, ok. 13 GiB wolnego RAM; silnik pisze, że na SATA SSD bywa
  7x wolniejsze, więc trzeba zmierzyć); PLE skwantowane do Q8_0 lub mniejszego (#9410: porównanie PLE Q8_0 z Q4_K_XL; mniej
  bajtów do przeczytania, Q4 mogłoby się zmieścić w RAM jako `--ple-io ram`; wpływ na jakość do sprawdzenia); plik na NVMe
  (970 EVO; dziś partycje systemu Windows, brak dostępu). **Bez pisania kerneli: do ok. 1,7x na różnorodnych promptach.**

### Karta pod obciążeniem (zmierzone)

- Prompt: zegar mediana **2181 MHz** przy **202 W** (limit 203 W), czyli karta jest ograniczona mocą. Undervolting
  mógłby dać wyższy zegar przy tej samej mocy (kilka procent, niezmierzone, wymaga `sudo`).
- Dekodowanie: 2325 MHz, 166 W: nie jest ograniczone mocą ani zegarem.
- Teoretyczne maksima przy 2181 MHz (60 CU x 64 linie): FP32 16,7 TFLOPS, FP16 33,5 TFLOPS, int8 (`v_dot4_i32_i8`)
  67 TOPS; pamięć 512 GB/s (GDDR6 16 Gb/s, 256 bit), Infinity Cache 128 MiB. Brak rdzeni macierzowych.

### Rachunek prompta: ile każdy blok wykorzystuje kartę

Ilość mnożeń z kształtu modelu (`engine/include/strata/core/geometries/q4_lite.hpp`) i rozmiarów tensorów w GGUF.
Mnożenia-dodawania (MAC) na token: eksperci (8 z 256) 1007 mln, GDN projekcje 1010 mln, QSA projekcje 286 mln, HC 339 mln,
wspólny ekspert 126 mln, router 21 mln, PLE klucze 21 mln; razem ok. 2,8 mld MAC = **5,6 GFLOP na token**, do tego
attention i rekurencja GDN ok. 0,5 GFLOP przy 32K. Teraz (bez PLE) ok. 13 TOPS, czyli ok. 20% int8.

| Blok (29 751 tokenów) | Czas | Wykorzystanie | Co by pomogło | Możliwa oszczędność (szacunek) |
|---|---|---|---|---|
| Eksperci gate/up (+down, dequant, combine) | 4,4 s | ok. 15 TOPS, 22% int8 | lepszy kernel int8 dla IQ (kodowniki, kafelki pod wave32) | ok. 2 s |
| QSA attention | 1,8 s | ok. 5,5 TOPS (kernele dekodowania użyte do prompta, `PATTN_SM60`) | prawdziwy kafelkowy kernel prompta dla rzadkiej uwagi | ok. 0,9 s |
| HC down+silu, up, write, inject | 2,6 s | ok. 10 TOPS, 15% int8 (niewygodne kształty 8192->256->8192) | fuzja całego HC w jeden kernel | ok. 1-1,3 s |
| QSA select | 0,9 s | wybór top-k, nie mnożenia | szybszy top-k | ok. 0,4 s |
| Rekurencja GDN | 0,9 s | ok. 26% FP32 | forma chunkowa na mnożeniach macierzy | ok. 0,5 s |
| GDN projekcje (in/out) | 1,7 s | 45-57% int8 | już dobrze | mało |
| QSA proj, router+shared | 1,3 s | 21-36% | drobne | ok. 0,3 s |
| Reszta | 0,5 s | | | |

- Suma oszczędności przy przepisaniu wszystkiego: ok. 5,5 s z 14,1 s, czyli **ok. 3400 tok/s** (dziś ok. 2100-2250).
  To górna granica przy dużej pracy (tygodnie, nowe kernele dla wave32), nie obietnica.
- **Realnie przy umiarkowanej pracy: ok. 2600-2900 tok/s (+25-35%)**, głównie eksperci i HC.
- Dla porównania (z tabeli kart wyżej): RX 7900 XTX z rdzeniami WMMA 3400-3770, R9700 ok. 3200. 3000+ na RX 6800 byłoby
  na poziomie tych kart, więc 3400 to raczej sufit niż cel.
- Absolutna granica teoretyczna (100% int8): ok. 11 000 tok/s, nieosiągalna.
- Ta ocena zastępuje wcześniejszy szacunek 2400-2500 tok/s (był bez rozbicia na wykorzystanie bloków).

### Rachunek dekodowania (bez pomiaru sekcji)

- Krok weryfikacji MTP (okno ok. 4 tokenów) czyta ok. 3 GB: eksperci ok. 1,1 GB (ok. 22 różnych na warstwę), gęste wagi
  ok. 1,5 GB, głowica wyjściowa 0,4 GB. Przy 512 GB/s to **ok. 6-7 ms**.
- Zmierzone: 256 tokenów, 108 draftów przyjętych, czyli 148 kroków w 3,5 s, **ok. 24 ms na krok**. Pamięć wykorzystana
  w ok. 25-30%.
- 7% ekspertów spoza VRAM czyta procesor z RAM: ok. 75 MB na krok, ok. 3 ms przy DDR4 (równolegle z GPU).
- Reszta czasu to opóźnienia: ok. 40 warstw x kilkadziesiąt małych kerneli, synchronizacje. Pomogłyby fuzje i
  megakernele (upstream ma wersję dla CUDA: PR 3.4 „Mirage-style megakernels”). **Realny sufit ok. 1,5-2x
  (ok. 130-170 tok/s)**, przy bardzo dużej pracy. Inne karty też są daleko od granicy pamięci (RTX 3090 144 tok/s przy
  936 GB/s), więc to ograniczenie silnika, nie RX 6800.

### Wnioski

1. **Najpierw PLE** (bez kerneli): `--ple-io mmap`, PLE Q8_0/Q4, ewentualnie NVMe. Na różnorodnym tekście do ok. 1,7x.
2. Kernele: największy zysk z ekspertów (int8 IQ) i fuzji HC. Razem realnie +25-35% prompta, tygodnie pracy.
3. Dekodowanie: fuzje/megakernele, do ok. 1,5-2x, najtrudniejsze.
4. Undervolting: prompt jest ograniczony limitem mocy (202 W), kilka procent.

## Kernele: HC (hyper-connections), 2026-12-13

Gałąź `q4-hc-kernels`, plik `engine/src/prefill/dense_i8.cu` (+2 linie w `dense_i8.h`). Program pomiarowy:
`~/strata-hc-2026-12-13/hc_bench.hip` (dołącza `dense_i8.cu`, kształty Qwen4 q4_lite, flagi jak w profilu, zapisuje wyniki
do `down_*.bin` / `up_*.bin` do porównania bit w bit; kompilacja: polecenie `clang++ -x hip …` jak w notatce niżej).
Serwer zatrzymany na czas pomiarów kerneli.

**Co liczy HC w prompcie** (każda połówka warstwy, 80 na token): norma R (T x 8192 FP32) -> `xn16`; **down** 8192 -> 256
(int8, `i8_gemm_f16o` MODE 1) + SiLU; **up** 256 -> 8192 (int8, MODE 2, epilog `gr_mix_r` czyta R i pisze `mixed`);
**inject** 8192 -> 4 (rocBLAS FP16, N=4); zapis R po warstwie.

**Pomiar kerneli przed zmianą (T=4096, jedna porcja):**

| | Czas | Uwagi |
|---|---|---|
| down: całość | 1,19 ms | kwant. aktywacji 0,33 ms, GEMM 0,80 ms (21 TOPS, 32% int8) |
| up + mix: całość | 1,72 ms | sam GEMM 0,54 ms, epilog z mieszaniem ok. 1,1 ms; minimum pamięci 0,39 ms |

Przyczyny:
- **down:** plasterki po 2048 wierszy x kafelki 128x128 = **32 grupy robocze na 60 CU**, każda przez całe K=8192.
- **up:** przy T=4096 R ma 134 MB, **więcej niż Infinity Cache (128 MB)**; kolejność kafelków (`GROUP_M=8`) sprawia, że
  karta czyta R rozrzuconymi kawałkami po 64-128 B z wierszy co 32 KB: ok. 120 GB/s. Przy T=2635 (R 86 MB, w IC) ten
  sam kernel był ok. 3x szybszy na token.

**Zmiany (opt-in, obie bit w bit):**
- `STRATA_DENSE_I8_SPLITK=1`: iloczyn z siatką < 120 kafelków dzielony wzdłuż K (do 8 części, tu 8 x 1024), sumy int32
  (dokładne w każdej kolejności: 8192 x 127 x 127 < 2^31) do bufora, potem `i8_splitk_reduce` z tym samym zaokrągleniem
  co MODE 0/1. Bufor `buf.acc` do 16 MiB VRAM.
- `STRATA_DENSE_I8_UPMIX_ROWS=1`: kernel up (MODE 2) z `GM=1` (kafelki wiersz po wierszu), nowy parametr szablonu.
- Sprawdzone i **odrzucone**: epilog mieszania przez LDS z odczytem `float4` (MODE 4): bit w bit, ale bez zysku
  (0,76 ms z kolejnością, sama kolejność 0,65 ms). Usunięty z kodu.

| T | down przed -> po | up + mix przed -> po | Wynik |
|---|---|---|---|
| 4096 | 1,19 -> 0,86 ms | 1,73 -> 0,65 ms (2,7x) | identyczny bit w bit (`cmp`) |
| 2635 | 0,90 -> 0,60 ms | 0,50 -> 0,38 ms | identyczny |
| 1000 | 0,37 -> 0,27 ms | 0,21 -> 0,17 ms | identyczny |

Szacunek w silniku: ok. 1,4 ms na połówkę warstwy przy porcji 4096, ok. 110 ms na porcję, **ok. +6% prompta**.
**Pomiar w serwerze (2026-12-13).** Szybki test `ab_hc.sh` (bez / HC / bez / HC): zaburzony pauzami GPU (1-4 na
wariant, jeden prompt 910 tok/s); czyste przebiegi ok. 2280-2290 -> 2330-2390 tok/s. Rozstrzyga profil
`~/strata-hc-2026-12-13/pf_hc.sh` (`pf_hc.out`): `STRATA_PREFILL_TIMING=1`, binarka `build-q4lite-hc`, prompt 15 664
tokenów tekstem `strata_bench`, drugi przebieg każdego wariantu:

| Faza | bez | HC (`SPLITK=1`, `UPMIX_ROWS=1`) |
|---|---|---|
| `hc read: up` | 506 ms | **219 ms** |
| `hc read: down+silu` | 506 ms | 434 ms |
| `hc read: inject` | 116 ms | 120 ms |
| eksperci `gemm gate/up`, `qsa attn` | 1844 / 929 ms | 1871 / 929 ms |
| GPU razem | 6780 ms | **6473 ms (-4,5%)** |
| Prompt | 2255 tok/s | **2360 tok/s (+4,7%)** |

Down zyskał mniej niż w programie pomiarowym (71 zamiast ok. 100 ms): reszta to kwantyzacja aktywacji, SiLU i
dekwantyzacja wag HC z Q8_0 przy każdej połówce. **Nie włączone w profilu** (czeka na decyzję i commit gałęzi).
**Włączone w profilu Swift (2026-12-13):** commit `ac20bb146` (gałąź `q4-hc-kernels`), `exe` =
`build-q4lite-hc/strata` (nie usuwać tego katalogu, dopóki `exe` na niego wskazuje), `env`
`STRATA_DENSE_I8_SPLITK=1`, `STRATA_DENSE_I8_UPMIX_ROWS=1`. Kopia konfiguracji sprzed: `.before-hc-on`.

### Inject (8192 -> 4): sprawdzone, odrzucone

Własny kernel `small_n_f16` (`STRATA_DENSE_SMALLN=1`, jedna fala na token, sumy FP32, wynik zaokrąglony do FP16 jak
rocBLAS + `widen_rows_f16`). Program `~/strata-hc-2026-12-13/inj_bench.hip`: 3,8x (T=4096) do 10x (T=512) szybszy od
rocBLAS + widen; **nie bit w bit**: 0,66% wyników inne, zwykle o 1 ULP FP16. W silniku (`pf_inj.sh`, `pf_inj.out`,
binarka `build-q4lite-hc2`, HC włączone w obu): `hc read: inject` 120 -> 93 ms na 15 664 tokenów, GPU 6450 vs 6487 ms
(w szumie). Zysk ok. 0,4% i nie bit w bit: **odrzucone**, zmiana w `gemm.cu` cofnięta. Większość z 93 ms to nie samo
mnożenie (w tym odcinku pomiaru jest też konwersja wag BF16 -> FP16 i inne kroki).

## Kernele: eksperci (int8, kafelek 8), 2026-12-13

Eksperci to największy blok prompta (`gemm gate/up` 1,86 s z 6,45 s GPU na 15 664 tokenach). Swift IQ3_S ma pary
gate/up / down: 25 warstw IQ3_S / IQ3_S, 7 IQ3_XXS / IQ3_S, reszta pojedyncze (IQ2_S, IQ2_XXS, IQ1_M, IQ2_XS; `ggsum`
po tensorach `ffn_*_exps`). Obie główne pary dopisane do `hip_prefill_expert_paths_bench` (`--i8` włącza kolumnę
int8; bez tej flagi program pisze „no path covers this pair”).

**Pomiar wyjściowy** (program, kształt 2048 x 512, 256 ekspertów, top 8, routing równomierny, `i8b_kernel` = kafelek 8,
który silnik sam wybiera od ok. 3072 tokenów):

| Porcja | Czas | Na 4096 tok. | TOPS |
|---|---|---|---|
| 1024 | 5,33 ms | 21,3 ms | 9,7 |
| 2048 (kafelek 4) | 8,11 ms | 16,2 ms | 12,7 |
| 3072 | 8,40 ms | 11,2 ms | 18,4 |
| 4096 | 11,36 ms | 11,4 ms | 18,2 |
| 8192 | 24,30 ms | 12,2 ms | 17,0 |

Szczyt int8 karty ok. 67 TOPS; sufit tej konstrukcji (8 dp4a + 4 instrukcje skal na 32 wartości) ok. 4,6 ms przy 4096.
Kafelki 2-4 (`--i8-tm`) są wolniejsze (15-19 ms). 177 VGPR, 55,8 KB LDS: 2 bloki na WGP. Brak profilera z licznikami,
więc **ablacje** (każda to przebudowa programu, 4096 tokenów, IQ3_S / IQ3_S):

| Wariant | Czas | Wniosek |
|---|---|---|
| pełny kernel | 11,35 ms | |
| bez mnożeń (sam odczyt, dekodowanie, bariery) | 5,57 ms | nie sumuje się z resztą (bez obliczeń nic nie ukrywa opóźnień) |
| bez dekodowania wag | 10,38 ms | dekodowanie IQ3_S to tylko ok. 1 ms |
| (po poprawce niżej) bez odczytów aktywacji z LDS | 8,62 ms (z 10,44) | odczyty aktywacji ok. 17% |
| (po poprawce) bez instrukcji skal | 9,73 ms (z 10,44) | skale ok. 7%: pętla nie jest ograniczona obliczeniami |

**Przyczyna znaleziona w asemblerze:** test `if (ebase + j < nv)` przy każdym z 16 wpisów robił z każdego wpisu osobny
blok podstawowy, więc kompilator nie mógł czytać aktywacji następnego wpisu z LDS w trakcie liczenia bieżącego (jedno
odsłonięte `s_waitcnt lgkmcnt` na wpis). **Poprawka `I8B_WAVE_GUARD`** (`engine/src/kernels/cuda/i8_expert.cuh`): jeden
jednolity test na falę (fala bez wpisów pomija pętlę), wpisy za końcem kafelka liczą na wierszu wpisu 0 i odpadają w
epilogu, który już je odrzuca. Sumy zachowanych wpisów: te same składniki w tej samej kolejności. Po poprawce
kompilator ładuje ok. 20 odczytów naprzód.

| | przed | po |
|---|---|---|
| program, 4096 | 11,36 ms | **10,41 ms (-8%)**, skróty wyników identyczne (`064e09f6e07979cc`, `f3e3278a56ebeb5d`) |
| program, 8192 | 24,30 ms | 22,8 ms |
| `native_i8_parity` (wszystkie formaty, rozmiary grup, kafelki) | | all ok |
| serwer, `pf_exp.sh` / `pf_exp.out`, 15 664 tok., HC włączone w obu | `gemm gate/up` 1863 ms, GPU 6523 ms, 2343 tok/s | **1699 ms, 6365 ms, 2390 tok/s (+2,0%)** |

Szum programu: ±0,5% (trzy przebiegi tej samej wersji: 10,40-10,46 ms).

**Sprawdzone i odrzucone** (wszystkie dawały te same bity):
- jeden bufor LDS zamiast dwóch (30 KB, druga bariera na etap): 10,95 ms, gorzej;
- to samo i `amdgpu_waves_per_eu(6)`: 11,7 ms; sam limit rejestrów: 13,4 ms (rozlewanie). Zajętość nie jest ograniczeniem;
- aktywacje przez pamięć skalarną (`s_load_dwordx8` z przestrzeni stałej, adres jednolity na falę) zamiast LDS:
  11,6 ms, gorzej: opóźnienie pamięci skalarnej jest odsłonięte.

Nie próbowane: łączenie skali wiersza z wagą w float (ok. -5% kernela, nie bit w bit: zgodnie z zasadą zysku
marginalnego pominięte).

**Włączone w profilu Swift (2026-12-13):** commit `91a316538`, `exe` = `build-q4lite-hc2/strata` (HC i ta poprawka;
nie usuwać katalogu). Kopia konfiguracji sprzed: `.before-hc2-on`.

## Kernele: QSA attention, 2026-12-13 (bez zmian w kodzie)

Faza `qsa attn` (0,93 s na 15 664 tokenach, 14% GPU) to ścieżka `STRATA_PATTN_SM60` (`qsa_pattn.cu`):
`ps_score_x_kernel` (blok = zapytanie x głowica KV x porcja 64 komórek, FP32 po dekwantyzacji int8 K) i
`ps_value_d4_kernel`. Kafelkowa `qsa_prompt_attn_batch` na HIP działa tylko na RDNA3/4 (WMMA); jej wariant
`qsa_prompt_attn_rx6700_batch` to kod RDNA23, już odrzucony (-7%).

Program `~/strata-qsa-2026-12-13/qsa_bench.hip` (włącza `qsa_pattn.cu`, czasy obu kerneli osobno, `SEL=` czyta
prawdziwe wybory zrzucone przez `STRATA_QSA_DUMP` + `_LAYER=5` + `_LAST=4096` + `_STEPS=1`, `sel.bin`: warstwa 5,
porcja od 13 912, 3477 zapytań, cap 2051, 33 porcje):

| Wariant | score | value | Wynik |
|---|---|---|---|
| obecny | 9,06 ms (6,4 TF) | 7,30 ms (8,0 TF) | |
| score bez obliczeń ocen (tylko ładowanie K, softmax) | 1,65 ms | | obliczenia ocen to ok. 80% |
| siatka zapytanie po zapytaniu (`ORD`, sąsiednie zapytania razem w L2) | 9,22 ms | | bez zysku, te same bity |
| oceny int8 (`dp4a`, q zaokrąglone do int8 na wątek) | 9,82 ms | | wolniej, błąd wyjścia RMS 0,65% |
| wymiany między wątkami przez DPP `row_xmask` / `v_permlanex16` zamiast `ds_bpermute` | **8,60 ms (-5%)** | | te same bity |
| int8 + DPP | 9,61 ms | | wolniej |

Wspólne komórki 16 sąsiednich zapytań (`STRATA_SEL_OVERLAP=1`, tekst DETAILS.md): kafelek czytałby 7-30% komórek, ale
przy 12K tokenów liczyłby ok. 5x więcej par (zapytanie, komórka): kafelkowy kernel w FP32 się nie opłaca.

DPP daje ok. 0,5 ms na warstwę i porcję, ok. +0,4% prompta: **marginalne, cofnięte** (kopia:
`~/strata-qsa-2026-12-13/qsa_pattn_dpp.cu`). Ani mniej instrukcji (int8), ani lepsze trafienia w cache nie pomagają:
ograniczeniem wygląda na opóźnienie odczytów LDS i wymian w pętli par komórek przy małej pracy na blok (64 komórki).
Dalszy krok wymagałby przebudowy kernela (więcej komórek na blok, zapytanie w rejestrach na kilka porcji), z
niepewnym wynikiem.

## GDN: pomiar, 2026-12-13 (bez zmian w kodzie)

Profil fazy prompta (`STRATA_PREFILL_TIMING=1`, `build-q4lite-hc2`, 15 659 tokenów tekstem `strata_bench`, 2422 tok/s,
GPU 6306 ms; plik `~/strata-hc-2026-12-13/pf_full.txt`): eksperci 1700 ms (27%), qsa attn 927, **gdn (projekcje
wejściowe) 629, rekurencja 466, projekcja wyjściowa 262, conv+bramki 116 (GDN razem 1473 ms, 23%)**, hc down 435,
qsa proj 377, router+shared 254, qsa select 232, hc up 220, hc write 206, combine 141, inject 120.

Projekcje GDN (warstwa 0): `attn_qkv` IQ4_XS 2048 -> 8192, `attn_gate` IQ4_XS 2048 -> 4096, `ssm_alpha` / `ssm_beta`
BF16 2048 -> 32, `ssm_out` IQ4_XS 4096 -> 2048. Program `~/strata-hc-2026-12-13/gdn_bench.hip` (ścieżka int8
`strata_dense_i8_f16o` z przełącznikami profilu, porcja 3915 tokenów):

| Kształt | Całe wywołanie | Kwant. wag / aktywacji | GEMM |
|---|---|---|---|
| qkv, N=8192 K=2048 | 2,94 ms | 0,14 / 0,08 ms | 2,86 ms = 46 TOPS |
| gate, N=4096 K=2048 | 1,50 ms | 0,09 / 0,08 ms | 1,30 ms = 51 TOPS |
| out, N=2048 K=4096 | 1,72 ms | 0,09 / 0,14 ms | 1,42 ms = 46 TOPS |

To 69-76% szczytu int8 (67 TOPS): niewiele do wzięcia. Suma z programu (ok. 533 ms dla qkv+gate i 206 ms dla out na
16K) zgadza się z profilem; resztę (ok. 96 i 56 ms) robi dekwantyzacja IQ4_XS i alpha/beta. alpha/beta (rocBLAS,
`~/strata-hc-2026-12-13/nb_bench.hip`): 0,13 ms za N=32, razem ok. 31 ms na 16K; połączenie w jedno N=64 jest
wolniejsze (0,46 ms).

Rekurencja: `gdn_rec_quad_pp_kernel` (`STRATA_GDN_HEAD=1`, `PP=1`; `PP=2` zmierzone 2026-12-08, bez zysku) liczy
token po tokenie, ok. 3,7 TFLOPS efektywnie (22% FP32). Wersja porcjowana (chunked, mnożenia macierzy) jest tylko
dla kart z WMMA (gfx11/gfx12). Przeniesienie jej na RDNA2 (FP32 lub `v_dot2_f32_f16`) to duży projekt; szacunek:
rekurencja 466 -> ok. 200 ms, ok. +4% prompta, inne bity (FP16 jak na RDNA3/4).

## GDN porcjowany na RDNA2: przeniesiony, wolniejszy, cofnięty (2026-12-13)

Przeniosłem porcjowaną rekurencję (forma WY, FP32, porcje po 32 tokeny) jako `STRATA_GDN_R2=1`. Są dwa kernele:

- `gdn_r2_prep_kernel`: kopia CUDA-owego `gdn_chunk_prep_kernel`, liczy T, P i sumę bramki dla każdej porcji.
- `gdn_r2_scan_kernel`: nowy, stan w rejestrach, iloczyny kafelkowane z LDS.

Test `hip_gdn_r2` porównywał go z kernelem token po tokenie na wymiarach q4_lite. Sprawdzał ogony, granice superbloku
2048, podział wywołania, wolny i szybki zanik bramki oraz krótkie wywołanie. Wszystkie przypadki przeszły: wyjście FP16
RMS ok. 1e-5 (najwyżej 1 krok FP16), stan RMS ok. 2e-7. Liczy więc poprawnie, ale wolniej.

Czas jednej warstwy (rekurencja + norma) dla porcji 3915 tokenów, na tym samym buildzie:

| Wersja | Czas | Uwagi |
|---|---|---|
| Obecny kernel (`quad_pp`) | 3,49 ms | punkt odniesienia |
| R2 v1: 2 kolumny × 32 wiersze na wątek, 128 wątków | 5,03 ms | prep 0,85+0,58, scan 1,76+1,61 ms |
| R2 v1 + siatka prep z głowicami na szybkiej osi | ok. 4,4 ms | prep 0,33+0,30 ms |
| R2 v2: 1 kolumna × 32 wiersze, 256 wątków | 6,52 ms | scan 2,89+2,68 ms |
| R2 v3: 4 kolumny × 16 wierszy, 128 wątków | 8,10 ms | scan 3,72+3,39 ms, spill 1164 B |

Wnioski:

- **Prep: 2,5× szybciej po zmianie kolejności bloków.** Wcześniej bloki uruchamiane razem czytały tę samą głowicę
  z wierszy co 32 KB, czyli ten sam kanał pamięci. Same odczyty trwały 0,47 ms (ok. 70 GB/s). Gdy głowica jest na
  szybkiej osi siatki, trwają 0,14 ms. Tę samą pułapkę warto sprawdzić w innych kernelach, które czytają jedną
  głowicę z wielu tokenów.
- **Scan nie wygra w FP32 na tej karcie.** Forma porcjowana ma w FP32 tyle samo mnożeń co token po tokenie: ok. 3
  na element stanu na token. Zysk na RDNA3/4 bierze się z WMMA, a RDNA2 nie ma WMMA. Równoległość to 32 głowice ×
  128 kolumn, czyli ok. 1 fala na SIMD, więc opóźnienia LDS nie da się ukryć. Najlepszy scan (v1) liczy ok. 4,3
  TFLOPS, tyle co obecny kernel, a do tego dochodzi prep. Więcej kolumn na wątek daje spill, mniej kolumn daje więcej
  odczytów LDS na mnożenie. Oba warianty są wolniejsze.
- Szacunek „466 -> 200 ms” był błędny. Zakładał wyższą wydajność FP32, niż ta liczba fal pozwala.
- Jedyna niesprawdzona droga to `v_dot2_f32_f16` (iloczyny w FP16, 2× przepustowość). Przy 1 fali na SIMD i tak
  ograniczają opóźnienia, a wynik miałby inne bity. To projekt na kilka dni z niepewnym zyskiem: odłożony.

Kod cofnięty. Łatki i test są w `~/strata-gdn-2026-12-13/`:

- `gdn_r2_v3_2x32.patch`: v1 z poprawioną siatką prep.
- `gdn_r2_v4_4x16.patch`: v3, razem z tymczasowym przełącznikiem `R2DBG` do pomiarów.
- `gdn_r2.cpp`: test i bench (`--bench T`).

## Kanały pamięci: przegląd kerneli (2026-12-13)

**Mikrotest** (`~/strata-gdn-2026-12-13/camp.hip`). Bloki czytają po 32 wiersze, z każdego pasmo SEG bajtów. W trybie
„razem” bloki uruchamiane jednocześnie czytają to samo pasmo kolumn (głowica na wolnej osi siatki). W trybie
„rozłożone” sąsiednie bloki czytają różne pasma. Łącznie czytają tyle samo bajtów.

| Wiersz | Pasmo 256 B | Pasmo 512 B | Pasmo 1 KB | Rozłożone (każdy wariant) |
|---|---|---|---|---|
| 2 KB | 65 GB/s | 130 GB/s | 254 GB/s | ok. 500 GB/s |
| 4 KB | 34 | 68 | 136 | ok. 500 |
| 8 KB | 36 | 72 | 138 | ok. 500 |
| 32 KB | 71 | 139 | 264 | ok. 500 |
| 64 KB | 116 | 235 | 395 | ok. 500 |

Problem dotyczy więc każdego wiersza, nie tylko 32 KB. Gdy bloki uruchamiane razem czytają wąskie pasmo kolumn,
przepustowość spada 2–15 razy. Bezpieczna zasada: bloki uruchamiane razem powinny czytać cały wiersz, czyli głowica
albo pasmo kolumn powinno być na szybkiej osi siatki.

**Które kernele naprawdę działają przy prompcie.** Serwer uruchomiłem na chwilę z `AMD_LOG_LEVEL=3`, prompt 4070
tokenów. Adresy kerneli przetłumaczyłem przez `nm` z binarki `build-q4lite-hc2`. Skrypt to `kern_list.sh`, lista
kerneli z siatkami to `kl_names.txt`, oba w `~/strata-gdn-2026-12-13/`. Konfiguracja profilu została przywrócona.

Przegląd kerneli z listy:

- **Bez wąskiego pasma:**
  - `gdn_conv_tiled` (64 bloki kanałów na szybkiej osi), `gdn_l2` (głowice na szybkiej osi).
  - `gdn_rec_quad_pp` (128 bloków, wszystkie naraz), `gdn_out_norm_loop`.
  - `ps_score_x` (porcje na szybkiej osi, rzędy z wyboru), `ps_value_d4`, `block_scores` (bloki kluczy na szybkiej osi).
  - `gr_*`, `widen_rows`, `quant_rows`, `i8_splitk_reduce` (całe wiersze).
  - `i8_gemm_f16o` i `i8_kernel`/`i8b_kernel` (eksperci): cała siatka mieści się na karcie w 1–2 rundach, wagi są
    ciągłe, aktywacje czytane całymi wierszami.
- **Jedyne trafienie: `kv_append_kernel`** (siatka T × 2 × 8, token na szybkiej osi). Czyta pasmo 256 B z wierszy
  2 KB, czyli według tabeli ok. 65 zamiast ok. 500 GB/s. To jednak tylko K i V warstw QSA, ok. 17 MB na warstwę na
  4K tokenów. Szacunek: ok. 10 ms zamiast ok. 1 ms na prompt 16K, czyli ok. 9 ms z 6306 ms GPU (ok. 0,14%). Zysk jest
  marginalny i nie ma z czym go zestackować, więc nic nie zmieniałem. Poprawka to sama zmiana kolejności bloków, ze
  stałymi bitami, gdyby kiedyś się przydała.
- **Prep porcjowanego GDN** (wyżej) był jedynym dużym przypadkiem, a ten kernel nie wszedł do kodu.

Wniosek: w obecnej ścieżce prompta nie ma do wzięcia nic wartego zmiany.

## Kernele: QSA attention przebudowana (2026-12-13)

Zmiany, wszystkie z tymi samymi bitami wyniku:

1. **q ładowane raz na zapytanie** (`qsa_pattn.cu`, HIP). Wcześniej był blok na porcję 64 komórek i każdy blok
   ładował q od nowa. Teraz jeden blok liczy wszystkie porcje zapytania (`cpb = n_chunks`). CUDA ma `cpb = 1`, czyli
   siatkę jak dawniej.
2. **Wymiany przez DPP / `v_permlanex16`** zamiast `ds_bpermute` (`qsa_pattn.cu`, HIP).
3. **Większe porcje zapytań** (`prefill.cpp`, HIP z `STRATA_PATTN_SM60`). Wcześniej serwer liczył uwagę porcjami po
   ok. 100 zapytań: bufor był liczony dla 32 zapytań w układzie kernela dekodowania. Siatka oceny miała więc 200
   bloków, a siatka wartości 200 bloków po 64 wątki, czyli za mało na kartę.
   - Region wspólny dla połowy uwagi i połowy MoE ma rozmiar największego zestawu buforów (GDN / MoE). Wolne miejsce,
     które zostawia w nim zestaw QSA, idzie teraz na bufor pattn.
   - Przy prompcie 15 664 tokenów daje to 1340 zapytań na porcję przy porcji 4096 tokenów (+205 MiB z wolnego
     miejsca) i 666 przy 2304 tokenach.
   - Silnik nie zajmuje więcej pamięci. W logu: `pattn scratch for N queries a batch`.
   - Wyłącznik: `STRATA_PATTN_ROOM=0`.
   - **Pułapka (znaleziona i poprawiona):** przy `STRATA_PF_HC_REGION` bufor `xn16` leży na końcu regionu i żyje
     w czasie uwagi. Pierwsza wersja zajmowała miejsce aż do końca regionu i nadpisywała `xn16`. Skutek: odpowiedzi
     tej samej binarki różniły się między uruchomieniami. Teraz bufor kończy się przed `xn16`.

Bench `~/strata-qsa-2026-12-13/qsa_bench4.hip` (kernele z silnika, prawdziwe wybory z warstwy 5: 3477 zapytań, cap
2051, RX 6800, wszystkie zapytania w jednej porcji). `mk.sh` buduje go z flagami builda:

| Wariant | score | value | Razem |
|---|---|---|---|
| przed zmianami | 9,07 ms | 7,34 ms | 16,41 ms |
| zmiana 1 bez DPP | 8,76 ms | | |
| zmiany 1+2 | 7,82 ms | 7,10 ms | 14,92 ms (-9%), te same bity |

Ile porcji dzieliło q (bez DPP): 1: 9,33, 2: 10,62, 4: 8,97, 8: 8,83, 33: 8,76 ms.

Sprawdzenie bitów:

- `qsa_pattn_parity` (zbudowany ręcznie na HIP, `~/strata-qsa-2026-12-13/pattn_parity`): 468 przypadków, 0 różnic.
- Bench: wyjście identyczne z wyjściem sprzed zmian.
- Serwer (`lp.sh`): logprob pierwszego tokenu (top 20) po 6 długich promptach 3K–24K. Nowa binarka daje to samo co
  stara, co do bitu; każda z binarek daje to samo w dwóch uruchomieniach.

Profil prompta (`STRATA_PREFILL_TIMING=1`, 15 664 tokenów, druga z dwóch prób, `pf_qsa.sh`):

| Wariant | qsa attn | GPU | Prompt |
|---|---|---|---|
| binarka sprzed zmian (`strata.live-91a3`) | 926 ms | 6434 ms | 2373 tok/s |
| zmiany 1+2, porcje ok. 100 zapytań | 915 ms | 6404 ms | 2357 tok/s |
| zmiany 1+2+3 (pierwsza wersja, z nadpisywaniem `xn16`) | 686 ms | 6093 ms | 2503 tok/s |
| zmiany 1+2+3 (ostateczne, `pf_qsa3.out`) | 687 ms | 6094 ms | **2503 tok/s (+5,5%)** |

Pierwsza próba po starcie jest zawsze wolniejsza (rozgrzewanie), więc do tabeli idzie druga.

**W profilu:** `exe` = `build-q4lite-hc2/strata`, przebudowany z tymi zmianami (bity jak przedtem, więc bez nowej
zmiennej). Binarka sprzed zmian: `build-q4lite-hc2/strata.live-91a3`.

**FP16: sprawdzone i odrzucone.** `STRATA_PATTN_F16` liczył iloczyny przez `v_dot2_f32_f16` (sumy w FP32, kody int8
w FP16 dokładne). Łatka: `~/strata-qsa-2026-12-13/qsa_pattn_f16.patch`.

- Uzasadnienie: w pętli ocen tylko 112 z 247 instrukcji to FMA. Po zmianie pętla miała 168 instrukcji, w tym 64
  `dot2`.
- Bench: razem 11,39 ms (-31%), na losowych K/V błąd RMS wyjścia tylko 4e-4.
- Serwer: 539 ms `qsa attn`, 2560 tok/s (z nadpisywaniem `xn16`).
- Na prawdziwym modelu wynik zmienia się wyraźnie, a needle 32K i 128K przechodzi 6/6:

| Wariant | Najbardziej prawdopodobny pierwszy token (6 promptów) | Maks. zmiana logprob w top 20 |
|---|---|---|
| ocena i wartości w FP16 | inny w 3 z 6 | do 3,7 |
| tylko wartości w FP16 | ten sam | do 4,3 |

Prawdziwe oceny uwagi są duże i mocno się znoszą, więc zaokrąglenie q do FP16 je przekłamuje. Bench na losowych danych
tego nie pokazał.

Wnioski na przyszłość:

- Porównanie odpowiedzi greedy z 400 tokenów nie wystarcza jako test: sama stara binarka dawała różne odpowiedzi na
  krótkie prompty między uruchomieniami (dekodowanie).
- Dobra miara zmian w prefillu to logprob pierwszego tokenu po długim prompcie (`lp.py`).

## Kernele: wybór bloków QSA (2026-12-13)

Faza `qsa select` (232 ms na 15 664 tokenach) to oceny bloków indeksera (`qsa_block_scores`) i top-k
(`qsa_block_topk`), porcjami po 256 zapytań (`sel_batch`). Pomiar z tymczasowymi przełącznikami (`pf_sel.sh`, wyniki
`pf_sel.out` w `~/strata-sel-2026-12-13/`):

- bez ocen: 73 ms, czyli oceny to ok. 160 ms, a top-k ok. 73 ms;
- bez top-k: serwer pada (śmieciowe indeksy; to tylko wariant pomiarowy);
- porcja 1024 (`sel_batch`): serwer pada (błąd dostępu do pamięci GPU), nie badane dalej.

**Oceny.** Na RX 6800 działał `block_scores_kernel`: warp na parę (zapytanie, blok kluczy), klucz czytany od nowa dla
każdej pary i 20 wymian przez LDS. W kodzie jest `block_scores_thread_kernel` (port PR1825: 4 wątki na zapytanie,
klucze w LDS dla 64 zapytań naraz). Ma to samo wyrażenie i to samo drzewo sum, czyli te same bity. Był jednak
włączany tylko na gfx1100 (na żądanie) i gfx12 (domyślnie), od 16 385 aktywnych bloków.

Zmiana (`qsa_select.cu`):

- gfx1030 może go użyć na żądanie: `STRATA_SCORES_THREAD=1`;
- nowy próg `STRATA_SCORES_THREAD_MIN` (domyślnie 16 385 jak dawniej);
- na gfx1030 64 bloki kluczy na CTA zamiast 512. Przy porcjach po 256 zapytań i kontekście 16K, 512 daje tylko ok.
  32 CTA na całą kartę.

Profil (15 664 tokenów, druga z dwóch prób, `pf_sel2.out`):

| Wariant | qsa select | GPU | Prompt |
|---|---|---|---|
| bez zmian | 232 ms | 6079 ms | 2510 tok/s |
| `thread`, 512 bloków na CTA | 188 ms | 6012 ms | 2536 tok/s |
| `thread`, 128 | 135 ms | 6025 ms | 2529 tok/s |
| `thread`, 64 | 129 ms | 6007 ms | 2537 tok/s |
| ostatecznie (64 tylko na gfx1030, `pf_sel3.out`) | 129 ms | 6073 ms | 2511 tok/s |

Faza wyboru stale spada o ok. 100 ms (232 -> 129 ms), ale czas GPU i prompt zmieniają się o 0–1% (6079 -> 6007 / 6073
ms, 2510 -> 2537 / 2511 tok/s). Zysk ginie w szumie innych faz (`qsa attn` waha się o ±20 ms) i w oczekiwaniu na
kopie ekspertów, które oś czasu GPU też liczy. Logprob pierwszego tokenu po 6 długich promptach (`lp4.sh`, `lp5.sh`)
jest identyczny co do bitu.

**Ocena:** marginalne, **cofnięte** (2026-12-14). Łatka zapisana w
`~/strata-sel-2026-12-13/qsa_select_thread_gfx1030.patch` (`git apply`, żeby wrócić). Może się przydać przy dłuższych
kontekstach, gdzie oceny rosną z długością (niezmierzone).

## Kernele: eksperci, druga runda (2026-12-14): bez zmian w kodzie

Pliki: `~/strata-exp-2026-12-14/` (`b.sh` pomiar, `dp4a.hip` i `loop.hip` mikrotesty, `i8b_w16_pf_ablacje.patch` łatka z
ablacjami i wariantami). Osobny katalog budowania `build-q4lite-exp` (przebudowa programu ok. 2,5 min).
Program `hip_prefill_expert_paths_bench`, IQ3_S / IQ3_S, 4096 tokenów, mediana z 7: **10,54-10,57 ms**, skrót `064e09f6e07979cc`.

**Szczyt karty (mikrotest `dp4a.hip`).** `v_dot4c_i32_i8` idzie z pełną szybkością: 8,8 bln operacji na linię na
sekundę (ok. 70 TOPS int8). Zależny łańcuch: 1 łańcuch przy 4 falach na SIMD 42% szczytu, 4 łańcuchy 82%.
Cała praca ekspertów przy 4096 tokenach to 25,8 mld `v_dot4` na linię: **ok. 2,9 ms** samych mnożeń, ok. 4,4 ms z
instrukcjami skal (pętla ma 8 `v_dot4` + 4 instrukcje skal na 32 wartości).

**Ablacje kernela** (tymczasowe punkty `STRATA_I8_BISECT` w `i8b_kernel`):

| Wariant | Czas | Sama arytmetyka (szacunek) |
|---|---|---|
| całość | 10,57 ms | 4,4 ms |
| tylko gate/up | 6,79 ms | 2,9 ms |
| tylko down | 4,14 ms | 1,5 ms |
| same mnożenia (bez przygotowania kolejnych etapów) | 9,24 ms | |

Przygotowanie etapu (odczyt i dekodowanie wag, aktywacje) kosztuje tylko ok. 1,3 ms. **Wolna jest sama pętla mnożeń:**
ok. 2-2,8x dłużej, niż wynika z liczby instrukcji. Asembler pętli jest czysty (512 `v_dot4`, 256 instrukcji skal,
51 odczytów LDS na pół etapu). Kernel ma 177 rejestrów i 55,8 KB LDS, czyli 2 bloki na WGP i **4 fale na SIMD**.

**Mikrotest pętli (`loop.hip`**, sama pętla z LDS jak w kernelu, procent szczytu `v_dot4`):

| Wariant | Wynik |
|---|---|
| jak w kernelu | 35% |
| bez odczytów aktywacji z LDS | 46% |
| bez epilogu float (`cvt`, `mul`, `fma`) | 46% |
| oba naraz | 59% |
| aktywacje czytane 1 / 2 / 4 wpisy naprzód | 38 / 35 / 36% |
| kafelek 8 wpisów x 8 wierszy | 41% |
| **16 fal po 8 wpisów (512 wątków, 109 rejestrów, 8 fal na SIMD)** | **44% (-20% czasu pętli)** |

**Przeniesione do kernela i odrzucone** (wszystkie warianty dawały ten sam skrót, czyli te same bity):

| Wariant w `i8b_kernel` | Rejestry | Czas |
|---|---|---|
| obecny | 177 | 10,57 ms |
| 16 fal po 8 wpisów (fale 0-7 ładują wagi, 8-15 aktywacje) | 165 (1 blok na WGP) | 13,10 ms |
| to samo z `amdgpu_waves_per_eu(8)` | 126, bez rozlewania | 11,84 ms (same mnożenia 10,48 zamiast 9,24) |
| to samo i aktywacje 1 wpis naprzód | | 13,54 ms |
| tylko aktywacje 1 wpis naprzód (stary układ) | 203 | 11,71 ms |

Przy limicie 128 rejestrów kompilator czyta aktywacje każdego wpisu do tych samych rejestrów i od razu czeka na LDS,
więc wyższa zajętość nie odrabia straty. Zysku z mikrotestu nie udało się przenieść. Kod cofnięty (łatka w katalogu).

**Wniosek:** pętla ma ok. 43% sprawności wydawania instrukcji, ale proste przeróbki (zajętość, kafelek, pobieranie
naprzód) jej nie poprawiają: kompilator już dobrze układa obecną wersję. Dalej zostaje tylko ręczne pisanie pętli
(asembler / sterowanie kolejnością instrukcji), czyli duża praca z niepewnym wynikiem. Bez zmian w profilu.

## PLE na NVMe (2026-12-14): prompt +9% na różnorodnym tekście, włączone

Użytkownik udostępnił partycję `/dev/nvme0n1p5` (ext4, 128 GiB) na Samsungu 970 EVO, zamontowaną w `/mnt/nvme`
(`noatime`). Reszta tego dysku (p1–p4) to Windows 10: nie ruszać. Partycja nie ma wpisu w `/etc/fstab`, więc po
restarcie trzeba ją zamontować ręcznie, inaczej serwer nie wystartuje (brak pliku PLE).

- Kopia pliku PLE `Swift-…-00002-of-00002.gguf` (41,0 GB) z USB do `/mnt/nvme/gguf/`: 1 min 40 s (ok. 410 MB/s).
- Pomiar: `~/strata-nvme-2026-12-14/` (`run.sh`, `ple.py`, `*.out`, `*.engine.log`). Build `build-q4lite-hc2`,
  profil `swift-iq3_s-128k` z `STRATA_PREFILL_TIMING=1`. Po starcie rozgrzewka, potem 2 świeże prompty z tekstów
  `docs/*.md` (te same fragmenty w każdym wariancie), potem 1 pytanie x 256 tokenów. Jedna seria na wariant.

| Wariant | Próba odczytu przy starcie | Prompt 34 241 tok | Prompt 28 772 tok | PLE w profilu | Dekodowanie |
|---|---|---|---|---|---|
| USB `direct` | 25 063 wierszy/s | 2140 tok/s (16,00 s) | 2104 tok/s (13,68 s) | 1365 / 1339 ms | 83,3 tok/s |
| NVMe `direct` | 108 984 wierszy/s | **2339 tok/s (14,64 s)** | **2282 tok/s (12,61 s)** | 104 / 230 ms | 84,5 tok/s |
| NVMe `mmap` | (brak próby) | 2316 tok/s (14,78 s) | 2243 tok/s (12,83 s) | 220 / 207 ms | 84,3 tok/s |

- NVMe `direct`: prompt **+9%** i +8% względem USB w tych samych warunkach. PLE spada z ok. 9% do 1–2% czasu prompta.
- `mmap` na NVMe nie jest lepsze od `direct` (o 1–2% wolniej, w szumie). Zostaje `direct`.
- Dekodowanie bez zmian (jedno pytanie, w szumie).
- **Rozbieżność z 2026-12-13:** wczoraj PLE z USB zajmowało 10,1 s (42%), dziś 1,3 s (9%). Próba odczytu przy
  starcie: wczoraj 14 936 wierszy/s, dziś 25 063. Inny tekst (`docs/` się zmieniły), inny build (`main` → `hc2`), a
  wczoraj swap na tym samym dysku USB był pełny w 100%. Dziś swap był prawie pusty, a pomiar USB szedł zaraz po
  przeczytaniu całego pliku przy kopiowaniu. Przyczyny nie sprawdziłem. Możliwe, że w gorszych warunkach USB zysk
  z NVMe jest znacznie większy niż 9%.
- **Włączone:** w profilu `--ple-gguf` wskazuje teraz `/mnt/nvme/gguf/Swift-…-00002-of-00002.gguf` (`args`,
  `args_written`, `args_derived`). Konfiguracja sprzed zmiany: `swift-iq3_s-128k.json.before-nvme`. Serwer wstał,
  `generation checked`.
- Kopia na USB (`~/gguf/…-00002-of-00002.gguf`) zostaje jako zapas.

## Cache rozmów na NVMe (2026-12-14): powrót do rozmowy 0,8 s zamiast 11–13 s, włączone

Pliki: `~/strata-spill-2026-12-14/` (`run.sh`, `spill.py`, `*.out`, `*.engine.log`). Build `build-q4lite-hc2`, PLE z
NVMe. Test: 6 długich rozmów (26–30K tokenów z `docs/*.md`); RAM mieści 4 (ok. 4,9–5,1 GiB, ok. 550 MB na rozmowę 30K).
Po każdej długiej rozmowie krótkie pytanie x 200 tokenów (dekodowanie w czasie zapisu w tle). Na końcu drugie pytanie
w rozmowach 0 i 1, które wypadły z RAM. Jedna seria na wariant.

| Wariant | Dekodowanie krótkich (mediana z 6) | Powrót do rozmowy 0 (26K) | Powrót do rozmowy 1 (29K) |
|---|---|---|---|
| `--conversation-spill-mib 0` (bez dysku) | 78,7 tok/s | 11,26 s (liczona od nowa) | 12,71 s (od nowa) |
| `--conversation-spill-dir /mnt/nvme/conversation-spill` | 78,0 tok/s | **0,82 s** | **0,85 s** |

- Zapis rozmowy (ok. 510–550 MiB) na NVMe w tle: 0,95–1,08 s; odczyt: 0,41–0,43 s. Silnik dał warstwie dysku limit
  20 597 MiB (z wolnego miejsca).
- Dekodowanie bez zmian (różnica 0,7 tok/s w szumie; na USB zapis spowalniał 87 -> 33 tok/s).
- Powrót do wypchniętej rozmowy ok. **14x szybciej**. Dla 114K (wcześniej ok. 52 s od nowa) niezmierzone; z rozmiaru
  ok. 2 GiB odczyt powinien trwać ok. 2 s.
- **Włączone:** w `args` usunięte `--conversation-spill-mib 0`, dodane `--conversation-spill-dir
  /mnt/nvme/conversation-spill`. Konfiguracja sprzed zmiany: `swift-iq3_s-128k.json.before-spill-on`. Bez
  `--conversation-spill-persist` (rozmowy na dysku nie przeżywają restartu silnika).

## QSA attention: analiza sufitu (2026-12-14), bez zmian w kodzie

Cel: sprawdzić, ile jeszcze da się zyskać na `qsa attn` (1557 ms z 14 512 ms GPU przy prompcie 34K, PLE z NVMe).
Bez nowych kerneli: ISA obecnych kerneli (`qsa_bench4.hip` z `-S`, licznik `isa.py` z `~/strata-qsa-2026-12-13/`)
i wybory z `sel.bin` (warstwa 5, 3477 zapytań, cap 2051, 13 912 komórek wcześniej). Skrypt nakładania:
`ov.py` (katalog tymczasowy sesji, nie zachowany; logika opisana niżej).

**Pętle kernela są ograniczone wydawaniem instrukcji FP32, nie pamięcią** (rachunek z liczby instrukcji i czasu z
bencha: 7,82 ms ocen, 7,10 ms wartości; 120 SIMD, ok. 2,2 GHz):

| Kernel | Instrukcji w pętli | Z tego FMA/mnożenia iloczynów | Wykorzystanie wydawania VALU |
|---|---|---|---|
| ocena (`ps_score_x`), para komórek | 219 | 128 (58%); reszta: kwantyzacja 32, redukcja 32 | ok. 75% |
| wartość (`ps_value_d4`), 4 komórki | 260 | 128 (49%); reszta: kwantyzacja 32, adresy ok. 30, LDS 10 | ok. 99% |

- Wcześniejszy szacunek z „Sufitu wydajności” (5,5 TOPS, „mało wykorzystana”, ok. 0,9 s oszczędności) był **błędny**:
  liczył tylko mnożenia, a kernele w tych samych bitach FP32 muszą też zamieniać kody int8 i sumować między liniami.
- **Kafelkowy kernel dla wielu zapytań się nie opłaca.** Sąsiednie zapytania mają mało wspólnych komórek: unia
  wyborów 4 kolejnych zapytań to 1,72x komórek jednego, 8 zapytań 2,23x, 16 zapytań 2,87x. Okno lokalne (ciągły ogon
  wyboru) ma medianę tylko 70 z 2051 komórek. Kafelek liczyłby więc 1,7–2,9x więcej iloczynów.
- Co zostaje w tych samych bitach: adresy w kernelu wartości (32-bitowe przesunięcia wierszy zamiast 64-bitowych
  adresów przez `readfirstlane`, ok. -8% kernela) i łączenie DPP z dodawaniem w ocenach (ok. -4%). Razem ok. 5–6%
  `qsa attn`, czyli ok. 90 ms z 14,5 s (**ok. 0,6% prompta**): marginalne, nie robione.
- Większy zysk wymaga mniejszej precyzji (FP16 / int8 q), a ta została już odrzucona (logprob do 3,7–4,3).
- **Wniosek:** QSA attention jest blisko swojego sufitu na RX 6800 bez rdzeni macierzowych. Odpada z listy.

## HC down: kwantyzacja aktywacji `quant_rows_v3` (2026-12-14): prompt ok. +3%, te same bity, włączone

Pliki: `~/strata-hcdown-2026-12-14/` (`prof.out`, `prof.engine.log`, `qv3_bench.hip`, `ab.sh`, `ab.out`, `q*.out`,
`lp_*.json`).

**Rozbicie fazy w silniku.** Tymczasowe znaczniki w `prefill.cpp` / `dense_i8.cu` (usunięte po pomiarze), prompt
28 767 tokenów, PLE z NVMe: `hc read: down+silu` = 819 ms, z czego **kwantyzacja aktywacji 425 ms (52%)**, GEMM
(split-K) 319 ms, kwantyzacja wag 38 ms, SiLU 11 ms, reszta 26 ms. Argument „32 grupy na 60 CU” był już nieaktualny
(split-K z 2026-12-13).

**Przyczyna.** `quant_rows_v2` (jedna fala na wiersz 8192) czyta i obraca każdy blok Hadamarda dwa razy: raz dla
maksimum wiersza, raz do kwantyzacji; wymiany przez `__shfl_xor` (`ds_bpermute`).

**Zmiana** (`dense_i8.cu`, opt-in `STRATA_DENSE_I8_QV2=3`): `quant_rows_v3`. Do 8 fal na wiersz, każda obraca swoje
bloki raz i trzyma je w rejestrach. Maksimum: fala, potem fale wiersza przez LDS (`fmaxf` w dowolnej kolejności daje to
samo). Wymiany przez DPP `row_xmask` / `v_permlanex16` (te same wartości). Zapis po barierze, więc kwantyzacja wag w
miejscu też jest bezpieczna. Tylko blok 128 bez `CLIP`; inne przypadki zostają na v2. Działa we wszystkich
projekcjach int8 (HC, GDN, QSA).

Program `qv3_bench.hip` (K od 128 do 12 288, T 4096 / 1000 / 129, wiersze z odstępem jak `xn16`, wartości odstające,
wiersz zerowy, w miejscu): **30/30 identycznie co do bitu** (int8 i skale). Czas:

| K | T | v2 | v3 |
|---|---|---|---|
| 8192 | 4096 | 0,268 ms | **0,134 ms (2,0x)** |
| 4096 | 4096 | 0,146 ms | 0,080 ms (1,8x) |
| 2048 | 4096 | 0,083 ms | 0,052 ms (1,6x) |
| 256 | 4096 | 0,018 ms | 0,016 ms |

**Serwer** (`ab.sh`: ta sama binarka, `QV2=1` / `3` na przemian, dwa razy; profil `STRATA_PREFILL_TIMING=1`):

| Wariant | Kwant. aktywacji HC down (34K / 29K) | GPU przy 28 767 tok. | Prompt 28 772 tok. |
|---|---|---|---|
| `QV2=1` (1.) | 502 / 426 ms | 12 573 ms | 2241 tok/s |
| `QV2=3` (1.) | 262 / 224 ms | 12 302 ms | 2286 tok/s |
| `QV2=1` (2.) | 503 / 426 ms | 12 737 ms | 2224 tok/s |
| `QV2=3` (2.) | 261 / 224 ms | 12 239 ms | 2313 tok/s |

- Kwantyzacja w HC down: **-48%** (ok. -200 ms na 29K). Projekcje GDN i QSA też po ok. 30–50 ms mniej.
- GPU przy 29K: ok. **-3%**; prompt 29K: **+2,0% i +4,0%** (średnio ok. +3%). Prompt 34K: w szumie (pierwszy
  długi prompt po starcie skacze o ±4%).
- Logprob pierwszego tokenu (6 promptów, `lp.py`): `QV2=1` = `QV2=3` w obu parach i na końcowej binarce bez
  znaczników (`lp_final.json`). `native_i8_parity`: all ok (z `QV2=3` i bez).
- **Włączone:** `env` `STRATA_DENSE_I8_QV2=3`, binarka `build-q4lite-hc2/strata` przebudowana z tą zmianą (bez
  znaczników). Kopia konfiguracji sprzed: `swift-iq3_s-128k.json.before-qv3-on`; binarka sprzed: `strata.pre-hcprof`.
- Nie uruchomione: `python tools/check` (zmiana tylko w kodzie HIP, ścieżka domyślna bez zmian).
- Dalej w HC down: GEMM split-K 319 ms i kwantyzacja wag przy każdym wywołaniu (38 ms). Fuzja kwantyzacji z normą
  (`gr_norm_rs`) zaoszczędziłaby jeszcze jeden odczyt `xn16` (szacunek ok. 100–150 ms, niezmierzone).

## HC: fuzja kwantyzacji z normą (2026-12-14): te same bity, bez zysku, cofnięta

Pomysł: zapis HC (`gr_write_norm_rs`), który liczy normę dla następnej połówki, od razu zapisuje też wiersze int8 i
skale `xn16`, a HC down ich używa zamiast własnej kwantyzacji.

- Zapis normy działa wierszami strumieni (2048), a skala int8 jest jedna na token (4 x 2048 = 8192). Nowy kernel
  `gr_write_norm_rs_q8` ma więc jeden blok na token: 4 wiersze po kolei ścieżką wektorową starego kernela (to samo
  przypisanie wątków i `block_sum`), potem obrót H128 i kwantyzacja z LDS jak `quant_rows_v3`.
- Przełącznik `STRATA_HC_QFUSE=1`, kontrola `STRATA_HC_QFUSE_CHECK=N` (obie drogi, porównanie bajt po bajcie).
- Kontrola w serwerze (12 zapisów, T=3207): R, rs, `xn16`, wiersze int8 i skale **identyczne**. Gotowe wiersze były
  przyjmowane przez HC down (sprawdzone wydrukiem: ten sam wskaźnik, T i K).

A/B (`ab2.sh`, `ab2.out`; `QV2=3` w obu, na przemian, dwa razy):

| Wariant | `hc write` (34K / 29K) | `hc read: down+silu` | GPU przy 29K | Prompt 29K |
|---|---|---|---|---|
| bez fuzji (1.) | 467 / 382 ms | 690 / 591 ms | 12 263 ms | 2309 tok/s |
| fuzja (1.) | 588 / 487 ms | 708 / 582 ms | 12 409 ms | 2260 tok/s |
| bez fuzji (2.) | 467 / 382 ms | 691 / 593 ms | 12 336 ms | 2296 tok/s |
| fuzja (2.) | 588 / 486 ms | 702 / 585 ms | 12 389 ms | 2286 tok/s |

- Zapis z fuzją jest o ok. 105–120 ms wolniejszy: 4x mniej bloków i 24 KB LDS na blok.
- HC down zyskał tylko ok. 10 ms, choć znaczniki z poprzedniej sekcji pokazywały 224 ms kwantyzacji. Sam kernel v3
  w programie ma ok. 0,13 ms na 4096 tokenów, czyli ok. 100 ms na 29K. Reszta odcinka „x quant” to najpewniej
  oczekiwanie GPU, które po usunięciu kwantyzacji przechodzi na następny kernel (niesprawdzone).
- Logprob: identyczny (`f0` = `f1` = `QV2=3` z poprzedniej sekcji).
- **Wniosek:** netto ok. -100 ms (wolniej). Nawet idealna fuzja dałaby najwyżej ok. 100 ms (ok. 0,8%): **cofnięte**.
  Łatka: `~/strata-hcdown-2026-12-14/hc_qfuse.patch` (`git apply`). Binarka przebudowana z `HEAD` (`QV2=3` jak
  wcześniej), serwer na niej.
- Lekcja: odcinki `STRATA_PREFILL_TIMING` mierzą czas między zdarzeniami na strumieniu, nie czas kernela. Przed
  szacowaniem zysku z usunięcia kernela trzeba porównać odcinek z czasem tego kernela w programie pomiarowym.

## QSA select przy długim prompcie (2026-12-14): -40% fazy, prompt ok. +3–5%, włączone

Łatka z 2026-12-13 (`qsa_select_thread_gfx1030.patch`: `block_scores_thread_kernel` na gfx1030 na żądanie, 64 bloki
kluczy na CTA) była cofnięta, bo przy 16K dawała tylko ok. 100 ms. Faza rośnie jednak szybciej niż prompt: przy 34K
`qsa select` to ok. 955 ms (6,4% GPU). Pliki: `~/strata-sel-2026-12-14/` (`ab.sh`, `ab.out`, `ab_t.sh`, `ab_t.out`).

- Pierwsza próba (`ab.out`) z samym `STRATA_SCORES_THREAD=1` nic nie zmieniła (956 / 957 ms): domyślny próg
  `STRATA_SCORES_THREAD_MIN` (16 385 aktywnych bloków) wyłącza nową ścieżkę. 13.12 mierzone było z `MIN=1`.
- Druga próba (`ab_t.out`): ta sama binarka, `STRATA_SCORES_THREAD=1` + `STRATA_SCORES_THREAD_MIN=1` na przemian:

| Wariant | `qsa select` 34K / 29K | GPU 34K / 29K | Prompt 34K / 29K |
|---|---|---|---|
| bez (1.) | 953 / 875 ms | 15 004 / 12 505 ms | 2256 / 2264 tok/s |
| thread (1.) | 580 / 503 ms | 14 562 / 11 844 ms | 2324 / 2388 tok/s |
| bez (2.) | 957 / 874 ms | 14 143 / 12 216 ms | 2393 / 2317 tok/s |
| thread (2.) | 580 / 503 ms | 13 962 / 11 820 ms | 2424 / 2390 tok/s |

- Faza **-39% / -43%** (ok. -370 ms), stabilnie. GPU przy 29K -5,3% i -3,2%; prompt 29K **+5,5% i +3,2%**.
- Logprob pierwszego tokenu: identyczny w obu parach (to samo wyrażenie i drzewo sum, notatka z 13.12).
- **Włączone:** kod w `qsa_select.cu` (opt-in, domyślnie bez zmian), `env` `STRATA_SCORES_THREAD=1` i
  `STRATA_SCORES_THREAD_MIN=1`, binarka `build-q4lite-hc2/strata`. Kopia konfiguracji sprzed: `.before-sel-on`.

## Otwarte: wahania czasu PLE (2026-12-14, niezbadane)

Ten sam prompt 34K czyta PLE z NVMe raz krótko, raz długo (czas PLE w profilu GPU, wszystkie przebiegi dnia):
104 ms (pierwszy pomiar NVMe), ok. 340–360 ms (5 przebiegów), ok. 1170–1280 ms (10 przebiegów), raz 3014 ms. Po
stronie hosta: ok. 600 ms albo ok. 3500 ms. To ok. 0,8–2,9 s z ok. 14 s prompta.

- **Nie zależy od zapisu cache rozmów** (hipoteza odrzucona): przebieg z 3014 ms miał 0 zapisów, przebiegi z 4
  zapisami miały i 340, i 1200 ms; zapisy kończą się przed następnym promptem.
- Nie zależy od próby odczytu przy starcie (80–109 tys. wierszy/s w obu grupach).
- Silnik czyta przez `O_DIRECT` (`DirectFile`), więc page cache nie gra roli; ma własną pamięć wierszy
  (`--ple-row-cache`, domyślnie 1 048 576 wierszy) i podtrzymanie dysku (`STRATA_SSD_KEEPALIVE`, 100 ms).
- Dysk w spoczynku 44–56 °C, APST włączone (`default_ps_max_latency_us` 100 000).
- Gotowy test (nieuruchomiony): `~/strata-ple-2026-12-14/run.sh NAZWA [ENV=…]` + `ple2.py`: 5 różnych promptów 30K na
  jednym starcie, przy każdym odczyty NVMe z `/proc/diskstats` (liczba, MB, ms) i temperatura. Rozstrzyga, czy wolne
  przebiegi czytają więcej (pamięć wierszy) czy wolniej (dysk). Potem warianty: większe `--ple-row-cache`,
  `STRATA_SSD_KEEPALIVE`, `--ple-inflight`.

## Podsumowanie dnia (2026-12-14)

Włączone (wszystko w tych samych bitach wyniku albo bez wpływu na wynik):

| Zmiana | Zysk (zmierzony) |
|---|---|
| PLE z NVMe (`/mnt/nvme/gguf/`) | prompt +8–9% na różnorodnym tekście (przy tym samym dniu, USB vs NVMe) |
| Cache rozmów na NVMe (`--conversation-spill-dir`) | powrót do wypchniętej rozmowy 26–29K: 0,8 s zamiast 11–13 s; dekodowanie bez zmian |
| `quant_rows_v3` (`STRATA_DENSE_I8_QV2=3`) | kwantyzacja aktywacji 2x szybsza; prompt 29K ok. +3% |
| QSA select thread (`STRATA_SCORES_THREAD=1`, `_MIN=1`) | faza -40%; prompt 29K ok. +3–5% |

Sprawdzone i odrzucone: `--ple-io mmap` na NVMe (bez zysku), QSA attention (blisko sufitu: wydawanie instrukcji FP32
75–99%, kafelek nie pasuje do wyborów), fuzja kwantyzacji z normą HC (te same bity, ok. 100 ms wolniej).

Stan: prompt 29–34K różnorodnego tekstu ok. 2390–2420 tok/s (rano przy PLE z USB 2100–2140), dekodowanie 78–85 tok/s.
Profil 34K (GPU ok. 14 s): eksperci gate/up ok. 4,3 s, GDN ok. 3,1 s, QSA attn ok. 1,5 s, PLE 0,1–1,2 s (patrz wyżej),
QSA proj 0,8 s, HC ok. 1,9 s, QSA select 0,6 s.

Decyzja (użytkownik, 2026-12-14): kończymy pracę nad kernelami, gdy dalsze zyski są marginalne. Wracamy tylko przy
konkretnym problemie z codziennego użycia. Undervolting: ostateczność.

## Następne kroki

Stan (2026-12-14): na różnorodnym tekście 29–34K ok. 2400 tok/s (PLE na NVMe, `quant_rows_v3`, QSA select thread).
Cache rozmów na NVMe: powrót do wypchniętej rozmowy ok. 0,8 s. `RDNA23` odrzucone (-7%). Patrz „Podsumowanie dnia”.

Przy powrocie do pracy, w kolejności opłacalności:

- Wahania PLE (sekcja „Otwarte”): test gotowy, możliwe 0,8–2,9 s na długim prompcie.
- Eksperci: ręczny asembler pętli (ok. +3–6%, tygodnie). GDN: ok. +2–3%.
- Dekodowanie: megakernele / fuzje (sufit ok. 1,5–2x), największa praca.
- Undervolting tylko w ostateczności (decyzja użytkownika).

Stałe:

- NVMe: wpis do `/etc/fstab` (robi użytkownik, `sudo`); bez niego po restarcie serwer nie wstanie (brak pliku PLE).
  Wpis: `UUID=98881492-b123-4055-9e5f-45e29e70399b /mnt/nvme ext4 noatime,nofail 0 2`. Pozostałe partycje tego dysku
  (p1–p4) to Windows 10: nie ruszać.
- Używać i obserwować (log: błędy, `paused the GPU`, `Q4_OPT`, `spilled` w pracy z agentem).
- Binarka `build-q4lite-hc2/strata` jest zbudowana z `main` na commicie `b15faf9de` (dawna gałąź `q4-hc-kernels`,
  przeniesiona do `main` i usunięta 2026-12-14): nie usuwać katalogu, dopóki `exe` w profilu na niego wskazuje.

## Jak mierzyć

Skrypty i surowe wyniki porównań A/B z 2026-12-08: `~/strata-measurements-2026-12-08/` (`pf.py` prompt 4K/16K/32K,
`t.py` 6 prób kontrolnych, `ab*.sh` i `ab*.out` poszczególne łatki, `qd.*` test jakości #7519, wzorzec odpowiedzi
`pa-off.answers.txt`). Skrypty mają wpisane ścieżki katalogu tymczasowego (zmienna `S`) i starych buildów, więc przed
ponownym użyciem trzeba je poprawić; przy włączonym kluczu API trzeba też dodać nagłówek `Authorization`.

Wbudowany benchmark:

```sh
~/.local/share/strata/terminal/0.1.77/python/bin/python3.12 terminal/tools/strata_bench.py \
    --url http://127.0.0.1:8080 --long --out KATALOG_POZA_REPO
```

- Pierwsze zapytanie po starcie jest zawyżone przez pauzę GPU: najpierw rozgrzać serwer.
- Przy pomiarze sprawdzić w logu `paused the GPU` i `spilled`.
- Log silnika: `~/.local/state/strata/launch/gsq-rco-iq3_xxs-128k.engine.log`.
- Pierwszy benchmark (bez tabeli): `~/strata-bench-q4-0.1.77-fresh/`.
