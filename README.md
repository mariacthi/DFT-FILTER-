# Filtrare DFT

## Overview

Program care implementeaza un filtru cu efect de blur asupra imaginilor folosind Transformata Discreta Fourier (DFT).

## Descriere

Cum functioneaza algoritmul?

1. **Incarcare imagine**: Citirea imaginii se face folosind biblioteca STB image, o biblioteca lightweight care foloseste doar doua fisiere header.
2. **Separarea canalelor de culoare**: Imaginea este separata in cele trei canale de culoare (Red, Green, Blue) pentru a putea aplica filtrul pe fiecare canal in parte.
3. **Transformata DFT 2D**: Aplica Transformata Fourier Discreta pe fiecare canal independent
   - Mai intai aplica DFT 1D pe toate randurile
   - Apoi aplica DFT 1D pe toate coloanele rezultatului
4. **Filtrarea frecventelor**: Pastreaza doar coeficientii de frecventa joasa bazat pe un procent specificat
   - Frecventele joase sunt localizate in colturile domeniului frecventelor
   - Frecventele inalte (informatii de detaliu) sunt eliminate (puse pe zero)
5. **Transformata inversa DFT 2D**: Reconstruieste imaginea in domeniul spatial din datele filtrate
6. **Reconstrucția imaginii**: Combina canalele procesate si salveaza imaginea de iesire

Aceasta implementare nu constituie un mod de a compresa imaginea, deoarece realizeaza filtrare in domneiul frecventelor, dimensiunea finala a fisierului fiind similara cu cea initiala sau chiar mai mare.

# Implementarea seriala

### Timp Plecare

![Timp Plecare](serial_images/timp_serial.png)

### Top Hotspots

![Top Hotspots](serial_images/top_hotspots.png)

Functia dominanta este `func@0x7e6b4` din `libm.so.6` care consuma 55.2% din timpul total de executie. Acesta biblioteca este utilizata pentru calcul trigonometric, deci probabil instructiunea care este cea mai costisitoare este operatia exponentiala folosita in cadrul DFT.

Celelalte functii cheie din cod care consuma timp semnificativ sunt:
1. `std::operator*<double>` - 13.1% - multiplicarea numerelor complexe
2. `idft_1d` - 9.6% - transformata Fourier inversa 1D
3. `dft_1d` - 9.4% - transformata Fourier directa 1D
4. `std::complex<double>::operator+=` - 6.7% - adunarea numerelor complexe

### Utilizarea CPU

![CPU Utilization Histogram](serial_images/effective_cpu.png)

Din moment ce implementarea este pur seriala, rezultatele sunt de asteptat: se foloseste un singur nucleu CPU, iar restul sunt inactivi pe toata durata executiei.

### Functii Apelante/Apelate
![Caller/Callee](serial_images/caller_callee.png)

**Ierarhia funcțiilor:**

1. **`main` → `compress_channel_fft` (99.9% total, 0s self)**
   - Functia principala care incepe intreaga filtrare
   - Tot timpul este delegat functiilor apelate

2. **`compress_channel_fft` apeleaza:**
   - `dft_2d` (50.1% total, 0s self) - transformata directa
   - `idft_2d` (49.8% total, 0s self) - transformata inversa

3. **`dft_2d` si `idft_2d` apeleaza respectiv:**
   - `dft_1d` (50.0%, 4.980s self time)
   - `idft_1d` (49.7%, 5.099s self time)

Observatii: Tot timpul efectiv este petrecut in functiile "frunza" , timpul fiind aproape egal impartit intre transformata directa si cea inversa.

### Concluzii Paralelizare

Din ceea ce am vazut in profiler, dar si din o simpla analiza a codului putem sa facem o premisa privind ceea ce trebuie paralelizat.
1. Canalele RGB independente
2. Randurile/coloanele independente in cadrul DFT 2D
3. Putem incerca paralelizarea DFT 1D pe fiecare rand/coloana, dar s-ar putea ca overheadul sa fie prea mare
4. Mai sunt lucruri care vizibil par paralelizabile, dar nu apar in profiling deci probabil nu merita, precum: filtrarea in domeniul frecventei, conversia in complex, extragerea partii reale etc.

# Jurnal

## Saptamana 1 -> 19.11.2025 - 25.11.2025

Am inceput prin a scrie o scurta [Descriere](#descriere) a programului si a problemei pe care dorim sa o rezolvam.
Am realizat [Implementarea seriala](#implementarea-seriala), identificand functiile costisitoare documentate în [Top Hotspots](#top-hotspots), precum ierarhia de [Functii Apelante/Apelate](#functii-apelanteapelate). Pe baza primelor rezultate am formulat o premisa de la care pornim cu paralelizarea [Concluzii](#concluzii-paralelizare).

## Saptamana 2 -> 26.11.2025 - 02.12.2025

Am facut o mica modificare in codul serial, care nu afecteaza practic deloc analiza facuta anterior, dar adauga un nivel de complexitate in plus pentru paralelizare. Acum pragul pentru filtrare nu mai este o valoare citita la input, ci este calculat un threshold bazat pe magnitudinea maxima a coeficientilor DFT. Astfel, pragul este egal cu `max_magnitude * THRESHOLD_FACTOR`, unde `THRESHOLD_FACTOR` este o constanta definita la inceputul codului. Aceasta modificare va impune la paralelizare o metoda de a face threadurile sa astepte pana cand valoarea este calculata.

**OpenMP:**
Am facut o prima implementare paralela cu OpenMP, o implementare "dummy" care paralelizeaza doar buclele exterioare ale DFT 2D si IDFT 2D, procesarea canalelor RGB, calculul magnitudinii maxime si aplicarea filtrului. Pe local aceasta implementare functioneaza corect si reduce timpul de executie de la 36s la oriunde intre 9.5-12s (pentru 12 threaduri pe masina locala). Pe cluster insa, nu pot sa investighez performanta deoarece vtune continua sa colecteze date la infinit, prin urmare nu pot copia folderul rezultat care are o marime prea mare si este terminat jobul pentru ca depaseste time limit-ul. In continuare vom incerca sa "copiem" abordarea de la OpenMP si in implementarile cu pthreads si MPI.

**Pthreads:**
Am realizat o prima implementare paralela pentru Ptreads, in care am paralelizat buclele exterioare ale DFT2D si IDFT2D, procesarea canalelor RGB, calculul magnitudinii maxime si aplicarea filtrului. Pentru functiile dft/idft1D am 12 threaduri care vor paraleliza bucla k, iar la dft/idft2d am paralelizat pe doua faze: 12 threaduri pe randuri si 12 pe coloana. Fiecare thread apeleaza functia dft_1d() care intern va crea alte 12 threaduri. In main exista cate un thread pentru fiecare canal adica 3 threaduri.Compress_channle_fft() va crea intern 12 threaduri(nested parallelism) de fiecare dara cand va fi apelata de unul din canalele RGB. Codul foloseste si bariere custom pentru sincronizare intre threaduri si mutex pentru protejarea outputului la consola. Pe masina locala va rula 9.7 secunde.

**MPI:**
Am realizat prima implementare si pentru MPI: functiile dft_1d si idft_1d raman complet secventiale, deoarece in MPI
nu are sens nested parallelism, iar procesele lucreaza pe date separate; paralelizarea am facut-o la nivelul DFT 2D. Pentru dft_2d/idft_2d am impartit matricea pe randuri si apoi pe coloane: fiecare proces primeste un chunk, aplica dft_1d secvential pe randurile/coloanele sale, iar rezultatele sunt sincronizate intre procese prin MPI_Bcast (fiecare proces trimite partea sa catre celelalte). In compress_channel_fft am paralelizat calculele locale de magnitudine maxima si numarul de coeficienti pastrati, folosind MPI_Allreduce pentru a obtine valoarea globala (echivalentul reduction din OpenMP). Procesarea canalelor RGB este paralelizata la nivel inalt: daca exista ≥3 procese, acestea sunt impartite in 3 grupuri cu MPI_Comm_split, fiecare grup procesand independent un canal (Red/Green/Blue), iar la final canalele sunt sincronizate intre grupuri prin broadcast-uri.

## Saptamana 3 -> 03.12.2025 - 09.12.2025

**OpenMP:**
Pentru partea de OpenMP am incercat sa optimizez algoritmul de paralelizare si am ajuns la concluzia ca nu avea sens sa paralelizez calcularea magnitudinii si aplicarea pragului. De asemenea, overhead-ul de a crea threaduri in interiorul functiilor dft_1d si idft_1d este prea mare, asa ca am eliminat acea paralelizare.

Pe cluster am inceput sa testez implementarea finala de OpenMP cu numar diferit de threaduri si diferite chunk sizes. In paralelizarea DFT nu are sens sa folosim scheduling dynamic pentru ca randurile si coloanele au timp aproximativ egal de executie. Rezultatele obtinute sunt urmatoarele:

| Threads | Default | Chunk 400 | Chunk 200 | Chunk 100 | Chunk 50 | Chunk 25 | Chunk 10 | Chunk 5 |
|--------:|--------:|----------:|----------:|----------:|---------:|---------:|---------:|--------:|
| 1       | 54.0    | –         | –         | –         | –        | –        | –        | –       |
| 2       | 40.0    | 40.0      | 40.0      | 40.0      | 40.0     | 40.0     | 40.0     | 40.0    |
| 4       | 20.9    | 25.0      | 21.0      | 21.3      | 21.2     | 20.9     | 23.4     | 21.4    |
| 8       | 12.0    | 21.2      | 16.0      | 12.1      | 12.5     | 14.5     | 11.5     | 11.6    |
| 12      | 8.2     | 8.3       | 10.5      | 10.6      | 8.3      | 9.1      | 8.4      | 8.6     |
| 16      | 6.35    | 19.4      | 16.1      | 15.3      | 15.2     | 11.3     | 11.1     | 6.4     |
| 32      | 3.55    | 18.5      | 9.8       | 5.5       | 4.1      | 5.5      | 3.3      | 3.3     |

Bazat pe rezultatele obtinute pot face graficele de speedup si eficienta pentru scheduling static cu chunk size default:
![Speedup OpenMP](openmp_images/speedup.png)
![Eficienta OpenMP](openmp_images/efficiency.png)

**Pthreads:**
Pentru partea de Pthreads am optimizat codul, optimizand procesarea imaginilor prin DFT2D.
In DFT2D am impartit in 2 faze: in faza 1 avem paralelizarea transformarii pe randuri si in faza 2 avem paralelizarea tranformarii pe coloane. Am folosit si bariere pentru sincronizare. In main, pentru cele 3 canale RGB, este folosit cate un thread. Am evitat paralelizarea in dft_1d si idft_1d, deoarece crea overhead si am eliminat paralelizarea inutila pentru operatii simple.

| Threads | Timpi   |
|--------:|--------:|
| 1       | 55.6    |
| 2       | 28.34   |
| 4       | 19.09   |
| 8       | 13.34   |
| 12      | 8.11    |
| 16      | 7.61    |
| 32      | 4.52    |

**MPI:**
La codul de MPI, am incercat sa optimizez codul, realizand o varianta care utilizeaza o abordare mai eficienta bazata pe **MPI_Scatterv** si **MPI_Gatherv** pentru distribuirea si colectarea datelor intre procese. In aceasta varianta, procesul root imparte matricea in chunk-uri de dimensiuni calculate dinamic (tinand cont de cazul cand numarul de randuri/coloane nu se imparte exact la numarul de procese) si trimite fiecarui proces doar portiunea sa de lucru prin `MPI_Scatterv`. Dupa procesare, datele sunt colectate inapoi cu `MPI_Gatherv`. Aceasta metoda minimizeaza volumul de date transmis initial, deoarece fiecare proces primeste doar datele necesare calculelor sale. Principala diferenta consta in faptul ca varianta cu Scatter/Gather transmite datele doar catre procesele care au nevoie de ele, in timp ce varianta cu Broadcast replica toate datele pe toate procesele (comunicatie colectiva redundanta).

| Procese | Timpi   |
|--------:|--------:|
| 1       | 1m20s   |
| 2       | 41.61   |
| 4       | 36.80   |
| 8       | 19.03   |
| 12      | 10.88   |
| 16      | 9.53    |
| 32      | 7.58    |

## Saptamana 4 -> 10.12.2025 - 16.12.2025

**OpenMP:**
Am luat una din primele implementari dummy pentru OpenMP pentru ca continea cele mai multe bucle paralelizate si am inceput sa elimin din aceste
paralelizari ca sa vad care din ele aduceau un beneficiu semnificativ. Am observat ca cele cateva teste facute de mine la inceput au dus la versiunea finala corecta dar dupa aceste teste sunt acum sigur de paralelizarea finala. Trec rezultatele mai jos pentru 8 threaduri si scheduling static.

| Bucla                                  | Timp    |
|---------------------------------------:|--------:|
| Toate buclele                          | 14.2s   |
| Fara reduction pentru max magnetitude  | 14.4s   |
| Fara reduction pentru coeficienti      | 14.2s   |
| Fara DFT1D                             | 14.3s   |
| Fara iDFT1D                            | 13.2s   |
| Fara DFT2D pe randuri                  | 16.3s   |
| Fara DFT2D pe coloane                  | 17.8s   |
| Fara iDFT2D pe randuri                 | 21s     |
| Fara iDFT2D pe coloane                 | 22.3s   |

**Pthreads:**
Bazat pe rezultatele obtinute saptamana trecuta pentru pthreads am facut graficele de speedup si eficienta:
![Speedup Pthreads](pthread_images/speedup_pthreads.png)
![Eficienta Pthreads](pthread_images/efficiency_pthreads.png)

**MPI:**
Bazat pe rezultatele obtinute saptamana trecuta pentru MPI am realizat graficele de speedup si eficienta:
![Speedup MPI](mpi_images/speedup.png)
![Eficienta MPI](mpi_images/efficiency.png)
Deoarece codul functioneaza prin a imparti thread-urile pe cele 3 canale RGB, se observa o eficienta crescuta pentru valoarea de 12 thread-uri, singurul multiplu de 3 din valorile folosite.


# Analiza comparativă a performanței


![Speedup comparativ](comp_images/speedup_comparativ.png)
![Eficienta comparativa](comp_images/eficienta_comparativa.png)


## Implementare hibrida

La implementarea hibrida am impartit procesele MPI in 3 grupuri, fiecare grup procesand un canal RGB. In interiorul fiecarui proces MPI am folosit MPI si am paralelizat mai multe bucle decat la implementarea OpenMP. Am testat pentru 3 procese MPI si 2/4/8 threaduri OpenMP in fiecare proces MPI.

| Threads | Timpi   |
|--------:|--------:|
| 2       | 15.3s   |
| 4       | 8.8s    |
| 8       | 5.3s    |

Pe aceeasi implementare hibrida am testat pentru 2 threaduri OpenMP si 2/4/8/12/16 procese MPI.

| Procese | Timpi   |
|--------:|--------:|
| 2       | 21.66s  |
| 4       | 15.09s  |
| 8       | 8.53s   |
| 12      | 4.88s   |
| 16      | 4.05s   |