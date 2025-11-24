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

## Hotspots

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
   - Funcția principală care orchestrează întreaga compresie
   - Tot timpul este delegat funcțiilor apelate

2. **`compress_channel_fft` apelează:**
   - `dft_2d` (50.1% total, 0s self) - transformata directă
   - `idft_2d` (49.8% total, 0s self) - transformata inversă

3. **`dft_2d` și `idft_2d` apelează respectiv:**
   - `dft_1d` (50.0%, 4.980s self time)
   - `idft_1d` (49.7%, 5.099s self time)

Observatii: Tot timpul efectiv este petrecut in functiile "frunza" , timpul fiind aproape egal impartit intre transformata directa si cea inversa.

### Concluzii Paralelizare

Din ceea ce am vazut in profiler, dar si din o simpla analiza a codului putem sa facem o premisa privind ceea ce trebuie paralelizat.
1. Canalele RGB independente
2. Randurile/coloanele independente in cadrul DFT 2D
3. Putem incerca paralelizarea DFT 1D pe fiecare rand/coloana, dar s-ar putea ca overheadul sa fie prea mare
4. Mai sunt lucruri care vizibil par paralelizabile, dar nu apar in profiling deci probabil nu merita, precum: filtrarea in domeniul frecventei, conversia in complex, extragerea partii reale etc.

### Performance Snapshot

[vtune: Collection started. To stop the collection, either press CTRL-C or enter from another console window: vtune -r /export/home/acs/stud/a/andrei.salomia/DCT_Image_Compression/r002ps -command stop.
Image successfully loaded 400x400, Nr channels: 3
Keeping 5% of frequency coefficients
Processing Red channel...
Processing Green channel...
Processing Blue channel...
Compressed image saved as: serial_compressed_dft.jpg
Original image saved as: serial_original_copy.jpg
vtune: Collection stopped.
vtune: Using result path `/export/home/acs/stud/a/andrei.salomia/DCT_Image_Compression/r002ps'
vtune: Executing actions 75 % Generating a report                              Elapsed Time: 53.651s
    IPC: 1.848
    Average CPU Frequency: 3.400 GHz
Logical Core Utilization: 3.1% (0.990 out of 32)
 | The metric value is low, which may signal a poor logical CPU cores
 | utilization. Consider improving physical core utilization as the first step
 | and then look at opportunities to utilize logical cores, which in some cases
 | can improve processor throughput and overall performance of multi-threaded
 | applications.
 |
    Physical Core Utilization: 6.2% (0.990 out of 16)
     | The metric value is low, which may signal a poor physical CPU cores
     | utilization caused by:
     |     - load imbalance
     |     - threading runtime overhead
     |     - contended synchronization
     |     - thread/process underutilization
     |     - incorrect affinity that utilizes logical cores instead of physical
     |       cores
     | Run the HPC Performance Characterization analysis to estimate the
     | efficiency of MPI and OpenMP parallelism or run the Locks and Waits
     | analysis to identify parallel bottlenecks for other parallel runtimes.
     |
Microarchitecture Usage: 49.5% of Pipeline Slots
 | You code efficiency on this platform is too low.
 | 
 | Possible cause: memory stalls, instruction starvation, branch misprediction
 | or long latency instructions.
 | 
 | Next steps: Run Microarchitecture Exploration analysis to identify the cause
 | of the low microarchitecture usage efficiency.
 |
    Retiring: 49.5% of Pipeline Slots
    Front-End Bound: 2.4% of Pipeline Slots
        Front-End Latency: 0.4% of Pipeline Slots
        Front-End Bandwidth: 2.0% of Pipeline Slots
    Bad Speculation: 3.1% of Pipeline Slots
    Back-End Bound: 44.9% of Pipeline Slots
     | A significant portion of pipeline slots are remaining empty. When
     | operations take too long in the back-end, they introduce bubbles in the
     | pipeline that ultimately cause fewer pipeline slots containing useful
     | work to be retired per cycle than the machine is capable to support. This
     | opportunity cost results in slower execution. Long-latency operations
     | like divides and memory operations can cause this, as can too many
     | operations being directed to a single execution port (for example, more
     | multiply operations arriving in the back-end per cycle than the execution
     | unit can support).
     |
        Memory Bound: 22.5% of Pipeline Slots
         | The metric value is high. This can indicate that the significant
         | fraction of execution pipeline slots could be stalled due to demand
         | memory load and stores. Use Memory Access analysis to have the metric
         | breakdown by memory hierarchy, memory bandwidth information,
         | correlation by memory objects.
         |
            L1 Bound: 17.5% of Clockticks
             | This metric shows how often machine was stalled without missing
             | the L1 data cache. The L1 cache typically has the shortest
             | latency. However, in certain cases like loads blocked on older
             | stores, a load might suffer a high latency even though it is
             | being satisfied by the L1. Note that this metric value may be
             | highlighted due to DTLB Overhead or Cycles of 1 Port Utilized
             | issues.
             |
                DTLB Overhead: 0.0% of Clockticks
                Loads Blocked by Store Forwarding: 0.0% of Clockticks
                Lock Latency: 0.0% of Clockticks
                 | A significant fraction of CPU cycles spent handling cache
                 | misses due to lock operations. Due to the microarchitecture
                 | handling of locks, they are classified as L1 Bound regardless
                 | of what memory source satisfied them. Note that this metric
                 | value may be highlighted due to Store Latency issue.
                 |
                Split Loads: 0.0% of Clockticks
                4K Aliasing: 0.1% of Clockticks
                FB Full: 0.0% of Clockticks
                 | This metric does a rough estimation of how often L1D Fill
                 | Buffer unavailability limited additional L1D miss memory
                 | access requests to proceed. The higher the metric value, the
                 | deeper the memory hierarchy level the misses are satisfied
                 | from. Often it hints on approaching bandwidth limits (to L2
                 | cache, L3 cache or external memory). Avoid adding software
                 | prefetches if indeed memory BW limited.
                 |
            L2 Bound: N/A with HT on
            L3 Bound: N/A with HT on
                Contested Accesses: 0.0% of Clockticks
                Data Sharing: 0.0% of Clockticks
                L3 Latency: 0.1% of Clockticks
                SQ Full: 0.0% of Clockticks
            DRAM Bound: N/A with HT on
                Memory Bandwidth: N/A with HT on
                Memory Latency: N/A with HT on
                    Local Memory: 0.0% of Clockticks
                    Remote Memory: 0.0% of Clockticks
                    Remote Cache: 0.0% of Clockticks
            Store Bound: 2.8% of Clockticks
                Store Latency: 96.1% of Clockticks
                Split Stores: 0.0%
                DTLB Store Overhead: 0.0% of Clockticks
        Core Bound: 22.4% of Pipeline Slots
         | This metric represents how much Core non-memory issues were of a
         | bottleneck. Shortage in hardware compute resources, or dependencies
         | software's instructions are both categorized under Core Bound. Hence
         | it may indicate the machine ran out of an OOO resources, certain
         | execution units are overloaded or dependencies in program's data- or
         | instruction- flow are limiting the performance (e.g. FP-chained long-
         | latency arithmetic operations).
         |
            Port Utilization: 20.1% of Clockticks
             | Issue: A significant fraction of cycles was stalled due to Core
             | non-divider-related issues.
             | 
             | Tips: Use vectorization to reduce pressure on the execution ports
             | as multiple elements are calculated with same uOp.
             |
                Cycles of 0 Ports Utilized: 40.8% of Clockticks
                 | CPU executed no uOps on any execution port during a
                 | significant fraction of cycles. Long-latency instructions
                 | like divides may contribute to this issue. Check the Assembly
                 | view and Appendix C in the Optimization Guide to identify
                 | instructions with 5 or more cycles latency.
                 |
                Cycles of 1 Port Utilized: 9.4% of Clockticks
                 | This metric represents cycles fraction where the CPU executed
                 | total of 1 uop per cycle on all execution ports (Logical
                 | Processor cycles since ICL, Physical Core cycles otherwise).
                 | This can be due to heavy data-dependency among software
                 | instructions, or oversubscribing a particular hardware
                 | resource. In some other cases with high 1_Port_Utilized and
                 | L1 Bound, this metric can point to L1 data-cache latency
                 | bottleneck that may not necessarily manifest with complete
                 | execution starvation (due to the short L1 latency e.g.
                 | walking a linked list) - looking at the assembly can be
                 | helpful. Note that this metric value may be highlighted due
                 | to L1 Bound issue.
                 |
                Cycles of 2 Ports Utilized: 9.8% of Clockticks
                Cycles of 3+ Ports Utilized: 21.6% of Clockticks
Memory Bound: 22.5% of Pipeline Slots
 | The metric value is high. This can indicate that the significant fraction of
 | execution pipeline slots could be stalled due to demand memory load and
 | stores. Use Memory Access analysis to have the metric breakdown by memory
 | hierarchy, memory bandwidth information, correlation by memory objects.
 |
    Cache Bound: 17.5% of Clockticks
    DRAM Bound: N/A with HT on
    NUMA: % of Remote Accesses: 0.8%
Collection and Platform Info
    Application Command Line: ./a.out "pisica400.jpg" 
    Operating System: 5.4.288-1.el8.elrepo.x86_64 \S Kernel \r on an \m 
    Computer Name: haswell-wn40.grid.pub.ro
    Result Size: 3.6 MB 
    Collection start time: 17:49:45 22/11/2025 UTC
    Collection stop time: 17:50:38 22/11/2025 UTC
    Collector Type: Driverless Perf per-process counting
    CPU
        Name: Intel(R) Xeon(R) E5/E7 v3 Processor code named Haswell
        Frequency: 2.600 GHz
        Logical CPU Count: 32
        LLC size: 21.0 MB 
        Cache Allocation Technology
            Level 2 capability: not detected
            Level 3 capability: not detected

Recommendations:
    Hotspots: Start with Hotspots analysis to understand the efficiency of your algorithm.
     | Use Hotspots analysis to identify the most time consuming functions.
     | Drill down to see the time spent on every line of code.
    Threading: There is poor utilization of logical CPU cores (3.1%) in your application.
     |  Use Threading to explore more opportunities to increase parallelism in
     | your application.
    Memory Access: The Memory Bound metric is high  (22.5%). A significant fraction of execution pipeline slots could be stalled due to demand memory load and stores.
     | Use Memory Access analysis to measure metrics that can identify memory
     | access issues.
    Microarchitecture Exploration: There is low microarchitecture usage (49.5%) of available hardware resources.
     | Run Microarchitecture Exploration analysis to analyze CPU
     | microarchitecture bottlenecks that can affect application performance.

If you want to skip descriptions of detected performance issues in the report,]