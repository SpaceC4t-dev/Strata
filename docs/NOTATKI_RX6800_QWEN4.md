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

## Następne kroki

1. Używać i obserwować (log: błędy, `paused the GPU`).
2. Obserwować `Q4_OPT` w pracy z agentem.
3. ~~MTP~~ sprawdzone, ustawienie domyślne jest najlepsze z mierzonych.
4. Strojenie prompta uważać za w zasadzie skończone (patrz „Realny sufit”). Niezmierzone: `STRATA_HC_PERSIST=1`
   (tylko dekodowanie), overclocking (`sudo`).
5. Gdy będzie NVMe: cache i PLE tam, zmierzyć (patrz wyżej). Z niskim priorytetem: pauzy GPU.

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
