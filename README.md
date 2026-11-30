# Práctica 4 (OpenMP): guía paso a paso

> Guía para hacer la **Práctica 4 de Ingeniería de los Computadores (kNN con OpenMP)**, entenderla de
> verdad y no dejarse nada de lo que se evalúa.
> Entrega: **memoria única + código + Makefile**, por UACloud, **hasta el 27 de diciembre**. Hay **3 sesiones**.

## ⚡ El código ya está en este repo

| Carpeta / fichero | Qué es |
|---|---|
| [`prac3_knn/`](prac3_knn/) | Código kNN de la **Práctica 3, sin tocar**: el secuencial del profesorado (`main.cc`, `knn.cc`, `crossValidation.*`…), `main_seq.cc` (secuencial con la talla por parámetro) y `knn_mpi.cc` (la versión MPI) |
| [`omp/knn_omp.cc`](omp/knn_omp.cc) | **Versión 1 (bucles)**: `knn.cc` con `parallel for` + `reduction` en `classifyAndEvaluate`. **Compilado sin `-fopenmp` es la secuencial de referencia** |
| [`omp/main_bucles.cc`](omp/main_bucles.cc) | `main` de la secuencial y de la de bucles (el `main_seq.cc` de la P3 con reloj de pared y CSV) |
| [`omp/main_tareas.cc`](omp/main_tareas.cc) | **Versión 2 (tareas)**: 5 tareas *split* + 50 tareas (K, fold) con `depend`, `taskwait` y `taskloop` para el test |
| [`omp/comun.h`](omp/comun.h) | Argumentos, carga de MNIST, reloj (`omp_get_wtime`) y línea CSV comunes |
| [`Makefile`](Makefile) | `make` (las 3 versiones), `make variantes` (atomic, critical, distancias), `make mpi`, `make ref`, `make datos` |
| [`scripts/bench.sh`](scripts/bench.sh) | Todas las medidas → `resultados/omp.csv` (+ `mpi_local.csv` y `sistema.txt`) |

```bash
git clone https://github.com/jcpd4/flik4-lunes.git && cd flik4-lunes
make datos                    # descarga MNIST en build/ (solo la primera vez)
make                          # build/knn_seq, build/knn_omp_bucles, build/knn_omp_tareas
cd build
./knn_seq 4000 20000 1000 1 10 5
OMP_NUM_THREADS=8 OMP_SCHEDULE=static ./knn_omp_bucles 4000 20000 1000 1 10 5
OMP_NUM_THREADS=8 ./knn_omp_tareas 4000 20000 1000 1 10 5
cd .. && ./scripts/bench.sh   # todas las medidas (tarda; REPS=1 para una prueba rápida)
```

**Corrección comprobada:** con `2000 10000 500 1 10 5`, la secuencial, la de bucles (1, 4 y 8 hilos),
la de tareas (1, 4 y 8 hilos) y las variantes atomic, critical y distancias dan **exactamente** las mismas
accuracies por K, el mismo mejor K (4) y la misma accuracy de test (0,948). También son idénticas a las
del **secuencial original de la P3** (`make ref`).

> **En Mac** el Makefile usa solo `g++-16` (Homebrew), porque el g++ de Apple no trae OpenMP. En Linux usa `g++`.

## Índice

1. [La idea en 1 minuto](#1-la-idea-en-1-minuto)
2. [OpenMP para entenderlo (lo mínimo)](#2-openmp-para-entenderlo-lo-mínimo)
3. [Mapa del código kNN: dónde se va el tiempo](#3-mapa-del-código-knn-dónde-se-va-el-tiempo)
4. [Plan de trabajo en 3 sesiones](#4-plan-de-trabajo-en-3-sesiones)
5. [Paso 0: preparar el proyecto](#5-paso-0-preparar-el-proyecto)
6. [Tarea 0: regiones candidatas](#6-tarea-0-regiones-candidatas)
7. [Tarea 1: paralelismo de bucles](#7-tarea-1-paralelismo-de-bucles)
8. [Tarea 2: paralelismo de tareas](#8-tarea-2-paralelismo-de-tareas)
9. [Tarea 3: medir bien](#9-tarea-3-medir-bien)
10. [Tarea 4: comparar con MPI](#10-tarea-4-comparar-con-mpi)
11. [Cuestiones de la memoria: qué responder](#11-cuestiones-de-la-memoria-qué-responder)
12. [Checklist para el 10 y errores que bajan nota](#12-checklist-para-el-10-y-errores-que-bajan-nota)
13. [Chuleta para defenderlo ante el profesor](#13-chuleta-para-defenderlo-ante-el-profesor)

---

## 1. La idea en 1 minuto

Es **el mismo programa kNN de la Práctica 3** (reconocer dígitos MNIST, buscar el mejor K con
validación cruzada y evaluar el test). Antes lo repartimos entre **procesos** con **MPI**; ahora lo
repartimos entre **hilos** de un mismo programa con **OpenMP**.

Hay que hacer **dos versiones OpenMP**, y las dos parten del **código secuencial original**, no del de MPI:

| Versión | Qué se reparte | Directivas clave |
|---|---|---|
| **1. Bucles** | Las **muestras a clasificar** (bucle de `classifyAndEvaluate`) | `parallel for`, `reduction`, `schedule` |
| **2. Tareas** | Las **evaluaciones (K, fold)** de la validación cruzada | `task`/`taskloop`, `depend`, `taskwait` |

Después se **mide** (speed-up y eficiencia frente a nº de hilos) y se **compara con MPI**.

---

## 2. OpenMP para entenderlo (lo mínimo)

**MPI vs OpenMP, la diferencia que lo explica todo:**

| | MPI (Práctica 3) | OpenMP (Práctica 4) |
|---|---|---|
| Qué se lanza | Varios **procesos**, cada uno con su memoria | Un proceso con varios **hilos** que **comparten** la memoria |
| Cómo se comparten datos | **Mensajes** explícitos (`Bcast`, `Reduce`…) | Todos **ven las mismas variables** |
| Peligro principal | Coste de comunicación | **Condiciones de carrera**: dos hilos escriben la misma variable a la vez |
| Dónde funciona | Varios ordenadores | **Un solo ordenador** |
| Cómo se programa | Reescribiendo el programa | **Añadiendo `#pragma`** al código existente |

**Las piezas de OpenMP que vas a usar:**

```cpp
#include <omp.h>

#pragma omp parallel for                  // reparte las iteraciones del bucle entre los hilos
#pragma omp parallel for reduction(+:x)   // cada hilo suma en su copia de x y al final se juntan
#pragma omp parallel for schedule(dynamic, 4)  // cómo se reparten las iteraciones (ver 7.4)
#pragma omp atomic                        // una operación simple (x++) protegida, barata
#pragma omp critical                      // un bloque que solo ejecuta un hilo a la vez, caro
#pragma omp parallel                      // crea el equipo de hilos...
#pragma omp single                        // ...y solo uno de ellos crea las tareas
#pragma omp task                          // un trabajo que hará cualquier hilo libre
#pragma omp taskwait                      // espera a que acaben las tareas creadas
omp_get_wtime()                           // reloj de pared para medir tiempos
```

**Ámbito de las variables** (te lo van a preguntar seguro):
- **`shared`**: una sola copia para todos los hilos. Bien si solo se **lee** (los datos de entrenamiento).
- **`private`**: cada hilo tiene la suya, sin inicializar. Las variables **declaradas dentro** del bucle ya son privadas.
- **`firstprivate`**: privada, pero **inicializada** con el valor que tenía antes. Es lo normal en `task` (por ejemplo, `k` y `fold`).
- **`reduction`**: privada en cada hilo y combinada al final con una operación (`+`, `max`…).

**Compilar y ejecutar:**
```bash
g++ -O2 -fopenmp programa.cpp -o programa
OMP_NUM_THREADS=4 ./programa
```
> **En Mac**: el `g++` de Apple (clang) no trae OpenMP. Usa el GCC de Homebrew: `g++-16 -O2 -fopenmp ...`
> (con `CXX=g++-16 make`). En los PCs del aula (Linux) vale `g++` normal.

---

## 3. Mapa del código kNN: dónde se va el tiempo

El código está en el repo de la Práctica 3: `prac3_ic/tarea4/knn2/` (`main.cc`, `crossValidation.cc`,
`knn.cc`, `knn.h`). Su estructura es una **cadena de bucles anidados**:

```
main
├─ loadDataset                              (lee MNIST, ~0,2 s)
├─ fineTuning                               bucle K = 1..10
│   └─ CrossValidation::validate(k)          bucle fold = 0..4
│       ├─ splitDataset(train, val, fold)    (copia los datos; barato)
│       ├─ KNN knn(train, k)                 (copia el train; barato)
│       └─ knn.classifyAndEvaluate(val)      bucle i sobre las muestras de validación  ◀── NIVEL 1
│           └─ classify(val[i])              bucle j sobre TODO el train → euclidean   ◀── NIVEL 2
│               ├─ std::sort(results)        ordena todas las distancias
│               └─ histogram + maxVotesLabel  votación de los K primeros
└─ KNN(train, bestK).classifyAndEvaluate(test)   evaluación final (mismo NIVEL 1)
```

**Coste:** `euclidean` (196 restas y multiplicaciones por pareja) y `std::sort` se llevan casi todo el
tiempo. Esto ya lo dice el gprof de la Práctica 3, y el enunciado permite **citarlo en vez de repetirlo**.

Hay **4 niveles** donde se podría paralelizar, de grano grueso a fino:

| Nivel | Bucle | Nº de trabajos | Tamaño de cada trabajo | ¿Conviene? |
|---|---|---|---|---|
| A | K (en `fineTuning`) | 10 | enorme | Pocos trabajos para repartir |
| B | **(K, fold)** | **50** | grande | ✅ **Versión de tareas** |
| C | **muestra i** (`classifyAndEvaluate`) | 400–10 000 | mediano (~ms) | ✅ **Versión de bucles** |
| D | entrenamiento j (`classify`) | 16 000 por muestra | diminuto (196 flops) | ❌ Demasiado fino: el coste de repartir supera al trabajo |

---

## 4. Plan de trabajo en 3 sesiones

| Sesión | Objetivo | Al terminar debes tener… |
|---|---|---|
| **1** | Paso 0 + Tarea 0 + Tarea 1 | El proyecto compilando con `-fopenmp`, la versión de **bucles** funcionando y dando **el mismo K y la misma accuracy** que la secuencial |
| **2** | Tarea 2 + empezar Tarea 3 | La versión de **tareas** funcionando y el **script de medidas** ejecutándose |
| **3** | Tareas 3 y 4 | CSV con todas las medidas, gráficas, comparación con MPI y **esquemas** |
| Casa | Memoria | Redactar con los datos y responder las 7 cuestiones |

> Mide **en los PCs del aula** (Linux) o, si no, siempre en el mismo ordenador. Para la comparación
> con MPI, **ejecuta también `knn_mpi` en ese mismo ordenador** (ver Tarea 4).

---

## 5. Paso 0: preparar el proyecto

### 5.1 Estructura (la de este repo)

```
flik4-lunes/
├── Makefile
├── prac3_knn/          ← código de la Práctica 3 SIN TOCAR (secuencial original + knn_mpi.cc)
├── omp/
│   ├── knn_omp.cc      ← versión 1 (bucles); sin -fopenmp = secuencial de referencia
│   ├── main_bucles.cc  ← main de la secuencial y de la de bucles
│   ├── main_tareas.cc  ← versión 2 (tareas)
│   └── comun.h
├── scripts/bench.sh  scripts/get_dataset.sh
├── build/              ← ejecutables y MNIST (no se suben a git)
└── resultados/         ← lo que escribe bench.sh
```

Las dos versiones OpenMP salen del **secuencial original**, no del MPI, como pide el enunciado.
Todas reciben **los mismos argumentos** que `main_seq.cc` de la P3 (`nCV nTrain nTest minK maxK folds`),
así que se compara exactamente lo mismo que con MPI.

**Por qué la secuencial y la de bucles son el mismo fichero:** sin `-fopenmp`, el compilador ignora los
`#pragma omp` y el resultado es el programa secuencial. Así la secuencial tiene **exactamente** las mismas
mejoras que la paralela (sin el `cout` de progreso y con `reserve`), y el speed-up mide **solo** el
paralelismo. Si quitaras el `cout` solo en la paralela, la estarías favoreciendo. Explícalo en la memoria.

### 5.2 Makefile

Todas las versiones con **las mismas opciones** (`-O2`). La clave está en estas tres reglas:

```make
build/knn_seq:        ... $(CXX) $(OPT)          -DVERSION_NAME='"secuencial"' ... omp/main_bucles.cc omp/knn_omp.cc ...
build/knn_omp_bucles: ... $(CXX) $(OPT) -fopenmp -DVERSION_NAME='"bucles"'     ... omp/main_bucles.cc omp/knn_omp.cc ...
build/knn_omp_tareas: ... $(CXX) $(OPT) -fopenmp ... omp/main_tareas.cc build/obj/knn_seq.o ...
#                                                    ↑ knn_omp.cc compilado SIN -fopenmp → sin paralelismo anidado
```

### 5.3 Primero, un "hola mundo" de OpenMP

El enunciado pide comprobar que compila y que cambia el número de hilos:

```cpp
#include <omp.h>
#include <cstdio>
int main() {
    #pragma omp parallel
    printf("Hola desde el hilo %d de %d\n", omp_get_thread_num(), omp_get_num_threads());
}
```
```bash
g++ -fopenmp hola.cpp -o hola && OMP_NUM_THREADS=4 ./hola
```
Haz una captura para la memoria.

### 5.4 Una nota sobre OpenCV

El enunciado habla de OpenCV, pero **esta versión del código (`knn2`) no lo usa** (lo dice su README).
**Escríbelo en la memoria**: así contestas a *"comprobad si OpenCV u otras bibliotecas usan paralelismo
interno"*. Ninguna biblioteca del proyecto crea hilos propios, así que todo el paralelismo es el tuyo.

---

## 6. Tarea 0: regiones candidatas

**Qué entregar:** una tabla corta, citando el gprof de la Práctica 3 sin repetirlo. Por ejemplo:

| Región | Tipo de paralelismo | Dependencias | ¿Se paraleliza? Por qué |
|---|---|---|---|
| Bucle de muestras en `classifyAndEvaluate` | **Datos** | Ninguna entre muestras; solo `matches` (suma) y `labels` (escritura) | ✅ Versión 1. Muchas iteraciones de coste parecido |
| Evaluaciones (K, fold) en `fineTuning`/`validate` | **Tareas** | La media por K necesita sus 5 folds; el mejor K necesita todos los K | ✅ Versión 2. Trabajos grandes e independientes |
| Bucle de distancias en `classify` | Datos (grano fino) | `results` se rellena y después se ordena | ❌ Cada iteración es diminuta; demasiado coste de sincronización |
| `std::sort` de cada clasificación | (Tiene versiones paralelas) | — | ❌ Ya va dentro de un trabajo paralelo |
| Evaluación final del test | Datos | **Necesita el mejor K** (dependencia con el ajuste) | ✅ Mismo bucle que la versión 1 |
| Carga de MNIST | — | E/S de disco | ❌ Poco tiempo y limitada por el disco |

**Parámetros del tamaño del problema** (pon los valores que uses):
- `nCV`: muestras para la validación cruzada (20 000 en el original).
- `nTrain` y `nTest`: entrenamiento y test de la evaluación final (60 000 y 10 000 en el original).
- `folds` = 5 y K de 1 a 10, es decir, **50 evaluaciones**.
- Cada imagen: 14×14 = 196 valores.

---

## 7. Tarea 1: paralelismo de bucles

### 7.1 Dónde: el bucle de muestras de `classifyAndEvaluate` (nivel C)

**Por qué este nivel**, que es lo que tienes que justificar:
- Cada muestra se clasifica **sin depender de las demás**: solo **lee** el train y escribe *su* resultado.
- Hay **cientos o miles de iteraciones** de **coste parecido** (todas recorren el train entero): buen equilibrio de carga.
- Cada iteración dura milisegundos, así que el coste de repartir es despreciable. El nivel D (distancias) sería demasiado fino.
- Este bucle se usa **en las dos fases** (validación cruzada y test final), así que un solo cambio acelera todo el programa.

### 7.2 Los 3 problemas del código original que hay que arreglar

Mira el bucle original de `knn.cc`:

```cpp
for(int i=0;i<test.size();i++)
{
    std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush;   // ❶
    int label = this->classify(test[i]);
    labels.push_back(label);                              // ❷
    if(label == test[i].label) matches++;                 // ❸
}
```

| | Problema en paralelo | Solución |
|---|---|---|
| ❶ | Todos los hilos escriben en `cout` a la vez: salida mezclada y una **sección serializada** que frena | Quitarlo (o que solo lo haga el hilo 0). Quítalo **también en la secuencial** para comparar lo mismo, y explícalo |
| ❷ | `push_back` en un vector **compartido**: **condición de carrera** (puede corromper la memoria o desordenar las etiquetas) | Reservar el tamaño antes (`labels.assign(n, -1)`) y que cada hilo escriba **su posición** `labels[i]` |
| ❸ | `matches++` desde varios hilos: **condición de carrera** (se pierden sumas) | `reduction(+:matches)` |

### 7.3 Cómo queda (idea)

```cpp
double KNN::classifyAndEvaluate(const std::vector<TSample>& test, std::vector<int>& labels) const {
    const int n = test.size();
    labels.assign(n, -1);                         // tamaño fijo: no hay push_back concurrente
    int matches = 0;
    #pragma omp parallel for schedule(runtime) reduction(+:matches)
    for (int i = 0; i < n; i++) {
        int label = classify(test[i]);            // label: privada (declarada dentro)
        labels[i] = label;                        // cada hilo escribe SU posición: sin carrera
        if (label == test[i].label) matches++;    // copia privada, se suma al final
    }
    return matches / (double)n;
}
```

`schedule(runtime)` es un **truco para la Tarea 3**: la política se elige con una variable de entorno
**sin recompilar**:
```bash
OMP_SCHEDULE="static"     OMP_NUM_THREADS=8 ./knn_omp_bucles ...
OMP_SCHEDULE="dynamic,1"  OMP_NUM_THREADS=8 ./knn_omp_bucles ...
OMP_SCHEDULE="guided,4"   OMP_NUM_THREADS=8 ./knn_omp_bucles ...
```

Dentro de `classify` también hay algo que mejorar: haz `results.reserve(train.size())` antes del bucle
(lo de la Tarea 0 de la Práctica 3). Como `results` se declara **dentro** de `classify`, cada hilo
tiene **el suyo**: no hay carrera.

### 7.4 Tabla de ámbito de variables (pónla en la memoria)

| Variable | Ámbito | Por qué |
|---|---|---|
| `this->train` (datos de entrenamiento) | **shared**, solo lectura | Todos la leen y nadie la modifica: no hay carrera y no se duplica memoria |
| `test` | **shared**, solo lectura | Igual |
| `this->k` | **shared**, solo lectura | Igual |
| `labels` | **shared**, pero cada `i` escribe una posición distinta | Escrituras a posiciones **disjuntas**: sin carrera |
| `matches` | **reduction(+)** | Acumulador: cada hilo tiene su copia y se suman al final |
| `i` | **private** (automático) | Variable del bucle `for` paralelo |
| `label` | **private** | Declarada dentro del bucle |
| `results` (dentro de `classify`) | **private** | Variable local de la función, en la pila de cada hilo |

### 7.5 `reduction` vs `atomic` vs `critical` (pregunta de la memoria)

| | Cuándo usarlo | Coste |
|---|---|---|
| `reduction` | Acumuladores (sumas, máximos) | **El más barato**: cada hilo usa su copia y solo se combina **una vez** al final |
| `atomic` | Una operación simple sobre memoria compartida (`x++`, `x += y`) | Una instrucción atómica **por iteración**, con contención si muchos hilos lo hacen a la vez |
| `critical` | Un bloque de código complejo que no puede ejecutarse a la vez (insertar en un `map`, escribir en un fichero) | **El más caro**: un candado; los hilos **esperan en cola** |

**Experimento que suma nota:** sustituye `reduction` por `atomic` y luego por `critical`, mide los tres
y explica la diferencia. Aquí será pequeña, porque solo hay una suma por clasificación (~ms), y eso
también es una conclusión válida.

### 7.6 Planificación (`schedule`) y tamaño de bloque

| Política | Qué hace | Cuándo es buena |
|---|---|---|
| `static` | Divide las iteraciones en trozos iguales **antes** de empezar | Iteraciones de **coste igual**. Coste de gestión cero |
| `static,c` | Trozos de `c` iteraciones repartidos en rueda | Lo anterior, intercalando |
| `dynamic,c` | Cada hilo **pide** `c` iteraciones cuando acaba las suyas | Coste **variable** o núcleos de **velocidad distinta** |
| `guided,c` | Como `dynamic`, pero con trozos que **empiezan grandes y se van achicando** (mínimo `c`) | Un término medio: menos peticiones que `dynamic` y buen final |

**Qué medir:** `static`, `dynamic,1`, `dynamic,16`, `guided,1` y `guided,16`, con un tamaño y un número
de hilos fijos (por ejemplo, el máximo de núcleos físicos).

**Qué esperar** (para que sepas explicarlo):
- Todas las muestras cuestan casi lo mismo (siempre recorren el train entero), así que **`static` irá muy
  bien**, y `dynamic` y `guided` darán resultados muy parecidos.
- `dynamic,1` tiene más coste de gestión, pero cada iteración dura ~ms y casi no se nota.
- Si el PC tiene **núcleos de distinta velocidad** (los Intel recientes tienen P-cores y E-cores) o
  **hyperthreading**, `dynamic` y `guided` **ganan**, porque los hilos rápidos cogen más trabajo.
  Compruébalo con `lscpu` y coméntalo.

### 7.7 ¿Bucle exterior o anidado? ¿`collapse`? (lo pide el enunciado)

- **Exterior (muestras), sí. Anidado (distancias), no:** el interior tiene 16 000 iteraciones de 196
  operaciones. Paralelizarlo significa abrir y cerrar una región paralela **por cada muestra** (miles de
  veces), y el coste de sincronizar supera la ganancia. Si quieres, **mídelo** para demostrarlo: es un
  punto extra.
- **`collapse` no es aplicable aquí:** exige bucles **perfectamente anidados**, y entre el bucle de
  muestras y el de distancias hay código (`std::sort`, `histogram`, la votación). Además, el bucle
  interior rellena un vector que luego se **ordena entero**, así que hay dependencia.
- **Donde `collapse(2)` sí tendría sentido** es en el par (K, fold), porque sus dos bucles se pueden
  reescribir perfectamente anidados. Menciónalo como alternativa a la versión de tareas.

### 7.8 Comprobar la corrección

Ejecuta la secuencial y la de bucles con los mismos argumentos: **el mismo `Best k`, la misma accuracy
por K y la misma accuracy de test**. Aquí debe salir **idéntico**, porque cada muestra se calcula igual y
la suma es de enteros. Pon la comparación en una tabla en la memoria.

---

## 8. Tarea 2: paralelismo de tareas

### 8.1 Dónde: las 50 evaluaciones (K, fold) (nivel B)

En vez de repartir las muestras, cada **tarea** hace **una validación completa**: entrena con 4 folds,
clasifica el quinto y da una accuracy. Son 10 K × 5 folds = **50 tareas** independientes.

**Dependencias reales:**
1. La tarea (K, f) necesita los datos **divididos** del fold f (`splitDataset`).
2. La accuracy de K es la **media** de sus 5 folds.
3. El mejor K necesita **todas** las K.
4. La evaluación final necesita **el mejor K**.

### 8.2 Diseño (con `depend` real, que suma nota)

1. **Divide cada fold una sola vez** (5 tareas `split`), en vez de las 50 veces del original. Las
   tareas (K, f) **dependen** de su split: `depend(out: …)` en el split y `depend(in: …)` en las
   evaluaciones. Así las evaluaciones del fold 0 pueden empezar aunque el fold 4 aún se esté dividiendo.
2. **Cada tarea escribe su resultado en su casilla** de un array `acc[K][fold]`, así que no hay carrera
   ni hace falta `critical`.
3. Con `taskwait` se espera a todas. Después, **en secuencial**, se hace la media por K **en el mismo orden
   de folds** que el original y se elige el mejor K con `>` estricto (en un empate gana el K menor, igual
   que el original). Así el resultado es **idéntico**.
4. **Evaluación final:** `taskloop` sobre las muestras del test con un `grainsize` (por ejemplo 16), escribiendo
   `labels[i]`; los aciertos se cuentan al final.

```cpp
const int nK = maxK - minK + 1;
std::vector<std::vector<TSample>> tr(folds), va(folds);
std::vector<double> acc(nK * folds);
char dep[64];                                 // "testigos" para depend: UN ARRAY NORMAL (con std::vector GCC da error)

#pragma omp parallel
#pragma omp single                            // un hilo crea las tareas; todos las ejecutan
{
    for (int f = 0; f < folds; f++) {
        #pragma omp task depend(out: dep[f]) firstprivate(f) shared(tr, va)
        dividir(dataset, folds, f, tr[f], va[f]);           // misma lógica que splitDataset

        for (int k = minK; k <= maxK; k++) {
            #pragma omp task depend(in: dep[f]) firstprivate(f, k) shared(tr, va, acc)
            {
                KNN knn(tr[f], k);
                std::vector<int> lab;
                acc[(k - minK) * folds + f] = knn.classifyAndEvaluate(va[f], lab);  // ¡versión SECUENCIAL!
            }
        }
    }
    #pragma omp taskwait                        // esperar a las 55 tareas
}
// Secuencial: media por K (folds en orden 0..4) y mejor K con '>' estricto
```

> `depend` necesita un **array normal o un puntero**: con `std::vector` GCC da el error
> *"does not have pointer or array type"*. Por eso se usa `char dep[64]` como "testigo" de cada fold
> (probado con GCC 16: compila y da el resultado correcto).

### 8.3 ¡Cuidado con el paralelismo anidado!

Si la tarea llama al `classifyAndEvaluate` **con `parallel for`** de la versión 1, cada tarea intentaría
abrir **otro equipo de hilos** dentro de otro: **sobresuscripción** (más hilos que núcleos), justo lo que el
enunciado dice que evites. Soluciones (elige una y **explícala**):
- Las tareas llaman a una **versión secuencial** de `classifyAndEvaluate` (la más clara), o
- `omp_set_max_active_levels(1)` al inicio, para que una región paralela anidada use 1 hilo.

### 8.4 Granularidad y equilibrio de carga

- **Granularidad:** cada tarea es **muy grande** (clasificar `nCV/5` muestras contra `4·nCV/5`), así que el
  coste de crear 55 tareas es despreciable.
- **Problema:** solo hay **50 tareas**. Con `p` hilos, el que más hace tiene ⌈50/p⌉, y el speed-up máximo
  del ajuste es **50 / ⌈50/p⌉**:

  | p | 2 | 4 | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|
  | ⌈50/p⌉ | 25 | 13 | 9 | 7 | 5 | 4 |
  | Speed-up máx. | 2,0 | 3,85 | 5,56 | 7,14 | 10,0 | 12,5 |

  Ojo con los números "malos" como `p = 12`, donde algunos hilos acaban mucho antes. Explica esa tabla
  y compárala con lo medido.
- El coste de cada tarea **casi no depende de K** (lo caro es calcular las distancias y ordenar, y eso es
  igual para todo K), así que las tareas cuestan parecido entre sí.

### 8.5 Bucles vs tareas: lo que tienes que saber decir

| | Bucles (v1) | Tareas (v2) |
|---|---|---|
| Grano | Fino: una muestra | Grueso: una validación completa |
| Nº de trabajos | Miles | 50 (+ 5 splits) |
| Equilibrio | Muy bueno | Limitado por ⌈50/p⌉ |
| Sincronización | Barrera al final de **cada** bucle: 50 + 1 veces | **Una** `taskwait` en todo el ajuste |
| Memoria | Una copia del train por evaluación | **Hasta `p` copias a la vez** (cada tarea crea su `KNN`): más uso de memoria y caché |
| Expresa dependencias | No hace falta | `depend` entre split y evaluación |
| Previsión | Escala mejor con muchos hilos | Va bien con pocos hilos; con muchos, sufre por ⌈50/p⌉ y por la memoria |

---

## 9. Tarea 3: medir bien

### 9.1 Reglas que pide el enunciado (y que se corrigen)

- **Reloj:** `omp_get_wtime()` (o el `elapsedTime()` de `timer.h`, que usa `steady_clock` y también es
  tiempo de pared). **Nunca `clock()`**: suma el tiempo de CPU de todos los hilos.
- **Di claramente qué intervalo mides.** Recomendado: **igual que en la Práctica 3**, desde después de
  cargar MNIST hasta el final (ajuste + test). Así la comparación con MPI es justa. Aparte, da el tiempo
  de carga.
- **La referencia secuencial** es `knn_seq` compilado con **las mismas opciones** (`-O2`) y **sin**
  `-fopenmp`. Mide también las versiones OpenMP con **1 hilo**: la diferencia con `knn_seq` es el
  **sobrecoste de OpenMP**, un dato muy bueno para la memoria.
- **Varias repeticiones** (5) por configuración. Presenta la **mediana** e indica la **variabilidad**
  (mín. y máx., o desviación típica).
- **Hilos:** 1, 2, 4… hasta el **nº de núcleos físicos** y, si hay hyperthreading, hasta los **lógicos**.
  Averígualo con `lscpu` (`Core(s) per socket`, `Thread(s) per core`).
- **Afinidad constante:** `export OMP_PROC_BIND=close OMP_PLACES=cores` (y `OMP_DISPLAY_ENV=true`
  una vez, para guardar la configuración en el log).
- **Nada más ejecutándose a la vez** (cierra el navegador).
- **Tamaños:** usa **los mismos que en la Práctica 3** para poder comparar, por ejemplo
  `nCV ∈ {2000, 4000, 8000}`, `nTrain = 20000`, `nTest = 1000`, K de 1 a 10, 5 folds.

### 9.2 Script de medidas (esqueleto)

```bash
#!/usr/bin/env bash
# scripts/bench.sh -> resultados/omp.csv
export OMP_PROC_BIND=close OMP_PLACES=cores
HILOS="1 2 4 6 8"; NCVS="2000 4000 8000"; REPS=5
cd build
for ncv in $NCVS; do for r in $(seq $REPS); do
  ./knn_seq $ncv 20000 1000 1 10 5 | grep '^CSV'
  for t in $HILOS; do
    OMP_NUM_THREADS=$t OMP_SCHEDULE=static ./knn_omp_bucles $ncv 20000 1000 1 10 5 | grep '^CSV'
    OMP_NUM_THREADS=$t                     ./knn_omp_tareas $ncv 20000 1000 1 10 5 | grep '^CSV'
  done
done; done > ../resultados/omp.csv
# + otro bucle con un tamaño y nº de hilos fijos, variando OMP_SCHEDULE (static, dynamic,1/16, guided,1/16)
```

Que cada programa imprima **una línea CSV** con: versión, hilos, schedule, nCV, nTrain, nTest, bestK,
accuracy de test, t_ajuste, t_test y t_total. (`main_seq.cc` ya lo hace en la Práctica 3: cópialo.)

### 9.3 Gráficas que tienes que tener

1. **Tiempo frente a nº de hilos**: secuencial, bucles y tareas, una línea por tamaño.
2. **Speed-up S(p) = T_seq / T_p**, con la línea **ideal S = p** y, para tareas, la cota **50/⌈50/p⌉**.
3. **Eficiencia E(p) = S(p) / p.**
4. **Barras de `schedule`**: static, dynamic,1, dynamic,16, guided,1 y guided,16.
5. **(Extra) Barras de error** con la variabilidad de las repeticiones.
6. **Comparación MPI vs OpenMP** (Tarea 4).

### 9.4 Qué explicar de las tendencias

- **Reparto de trabajo:** el de bucles casi ideal; el de tareas, a escalones por ⌈50/p⌉.
- **Acceso a memoria:** cada clasificación **recorre todo el train** (16 000 × 196 floats ≈ 12,5 MB para
  nCV = 20 000), que no cabe en la caché L2, así que cada hilo lee de RAM. Con muchos hilos se puede
  **saturar el ancho de banda de memoria** y el speed-up se aplana. Esto es **muy típico de la memoria compartida**.
- **Sincronización:** la barrera implícita al final de cada `parallel for` (51 en la versión de bucles)
  frente a una sola `taskwait`.
- **Creación de tareas:** 55 tareas, coste despreciable. Explica que **más tareas no siempre es mejor**
  (lo dice el enunciado).
- **Hyperthreading:** pasar de núcleos físicos a lógicos suele mejorar poco o nada, porque dos hilos
  comparten las mismas unidades de cálculo.
- **Tamaño del problema:** a más `nCV`, más trabajo por cada coste fijo, y la eficiencia sube.

---

## 10. Tarea 4: comparar con MPI

### 10.1 Que sea una comparación justa

El enunciado insiste: **mismo ordenador, mismas muestras y particiones, mismas K, mismas opciones de
compilación y recursos comparables**. Por tanto:
- Ejecuta `knn_mpi` (de `prac3_ic/tarea4/knn2`) **en el mismo PC** con `mpirun -np p` y **los mismos
  argumentos**, para `p` = 1, 2, 4… igual que los hilos.
- Compara **p procesos MPI frente a p hilos OpenMP**.
- Si los datos de MPI que tienes son del **clúster de varios PCs**, preséntalos **aparte** e indica que esa
  diferencia de entorno limita la comparación (red frente a memoria compartida).
- Compara estrategias **equivalentes**: `datos` (MPI) con `bucles` (OpenMP) y `tareas` (MPI) con `tareas` (OpenMP).
- ⚠️ **Cuidado:** `knn_mpi` de la P3 lleva **optimizaciones propias** (divide cada fold una sola vez y no copia
  el train en cada `KNN`). Por eso, **con 1 proceso ya es ~1,7× más rápido** que `knn_seq` (medido:
  0,19 s frente a 0,33 s con `500 3000 200`). Así que:
  - compara los **tiempos absolutos** de MPI y OpenMP indicando esta diferencia, y
  - compara la **escalabilidad** con el speed-up de **cada uno respecto a su propia versión de 1 proceso o 1 hilo**.

  Decirlo explícitamente es justo lo que pide el enunciado ("indicad cualquier diferencia que limite la comparación").
- `./scripts/bench.sh` ya ejecuta `knn_mpi` en el mismo PC con los mismos argumentos → `resultados/mpi_local.csv`.

### 10.2 Diferencias que tienes que discutir

| Aspecto | MPI | OpenMP |
|---|---|---|
| Comunicación | Mensajes explícitos (`Allreduce`, `Bcast`…) | Variables compartidas; solo hay que sincronizar |
| Memoria | **Cada proceso carga su copia** de MNIST (~55 MB × p) | **Una sola copia** compartida |
| Sobrecoste | Arrancar procesos + mensajes | Crear hilos + barreras + **contención** por la memoria |
| Equilibrio | Reparto manual (bloques, cíclico) | `schedule` lo hace por ti (`dynamic`, `guided`) |
| Complejidad | Reescribir el programa (ranks, reparto, mensajes) | Unas pocas líneas de `#pragma` **+ vigilar las carreras** |
| Escalabilidad | **Varios ordenadores**: más núcleos y más memoria total | **Un ordenador**: limitado a sus núcleos y su ancho de banda |

**Conclusión típica, que tienes que comprobar con tus datos:** en **un solo ordenador**, OpenMP rinde
igual o algo mejor (no hay mensajes ni copias de datos, y es más fácil de programar). **MPI es la única
opción para pasar de un ordenador**. Lo ideal en un clúster real es un **híbrido**: MPI entre nodos y
OpenMP dentro de cada nodo.

### 10.3 Esquemas de ejecución (obligatorios)

Uno por cada versión OpenMP, con **hilos, regiones paralelas, reparto y sincronizaciones**:

```mermaid
flowchart TD
    subgraph V1["Versión 1: bucles (por cada K y fold, y en el test)"]
        M1["Hilo maestro: split + KNN(train, k)"] --> F1(("fork<br/>parallel for"))
        F1 --> H0["Hilo 0: muestras de su trozo"]
        F1 --> H1["Hilo 1: ..."]
        F1 --> Hp["Hilo p-1: ..."]
        H0 --> B1(("barrera implícita<br/>+ reduction(+:matches)"))
        H1 --> B1
        Hp --> B1
        B1 --> M2["Hilo maestro: accuracy del fold<br/>(se repite 50 + 1 veces)"]
    end
```

```mermaid
flowchart TD
    subgraph V2["Versión 2: tareas"]
        S["parallel + single: un hilo crea las tareas"] --> SP0["task split f=0<br/>depend(out)"] & SP4["task split f=4<br/>depend(out)"]
        SP0 --> T00["task (K=1,f=0)<br/>depend(in)"] & T10["task (K=10,f=0)"]
        SP4 --> T04["task (K=1,f=4)"] & T14["task (K=10,f=4)"]
        T00 & T10 & T04 & T14 --> W(("taskwait"))
        W --> BK["secuencial: media por K y mejor K"]
        BK --> TL["taskloop sobre el test con bestK"]
    end
```

---

## 11. Cuestiones de la memoria: qué responder

Responde **siempre con un fragmento de código o un dato medido**: es lo que pide el enunciado.

1. **¿Qué regiones tienen paralelismo de datos y cuáles de tareas? ¿Por qué esas?**
   De datos: las muestras (y las distancias, demasiado finas). De tareas: (K, fold) y la evaluación
   final frente al ajuste (esta última, solo especulativamente, como en MPI). Elegidas por **grano** y
   **número de trabajos** (tabla del apartado 3).
2. **¿`shared`, `private` y `firstprivate`? ¿Condiciones de carrera?**
   Tabla 7.4, más `firstprivate(f, k)` en las tareas. Las carreras del original eran `push_back` en
   `labels`, `matches++` y `cout`, y en tareas escribir la accuracy en una variable común. Cómo se evitan:
   apartados 7.2 y 8.2.
3. **¿`reduction`, `atomic` o `critical`? ¿Coste?** Tabla 7.5 y, si lo hiciste, tu experimento.
4. **¿`static`, `dynamic`, `guided` y chunk?** Tu gráfica de barras y su relación con el **equilibrio de
   carga** (iteraciones de coste uniforme, núcleos heterogéneos y hyperthreading).
5. **¿Qué estrategia da más speed-up y eficiencia? ¿Cómo cambia con el tamaño y los hilos?**
   Probablemente bucles con muchos hilos y tareas competitiva con pocos. Usa la tabla 50/⌈50/p⌉.
6. **¿Límites: fracción secuencial, ancho de banda, localidad, sincronización?**
   Amdahl con la fracción medida (carga + splits + selección de K). El **ancho de banda**, porque todos los
   hilos leen el train a la vez. La **localidad**: el train se recorre en orden (bien) y en tareas hay
   varias copias de train compitiendo por la caché. La **sincronización**: 51 barreras frente a 1 taskwait.
7. **¿MPI vs OpenMP? ¿Qué se debe al entorno?** Tabla 10.2. Lo atribuible al entorno: ordenadores
   distintos, la red en MPI con varios PCs y un número distinto de núcleos.

---

## 12. Checklist para el 10 y errores que bajan nota

**Imprescindible:**
- [ ] Dos versiones OpenMP **derivadas del secuencial** (no del MPI), en ficheros separados.
- [ ] **Makefile** que compile todo en Linux + **README** con dependencias, parámetros, `OMP_NUM_THREADS` y cómo **reproducir** las medidas.
- [ ] **Mismo K y misma accuracy** que la secuencial, en una tabla.
- [ ] Tabla de **ámbito de variables** y explicación de **cada carrera** evitada.
- [ ] Comparación de **`static`/`dynamic`/`guided`** con **al menos 2 chunks**.
- [ ] Gráficas de **tiempo, speed-up y eficiencia** para **ambas** estrategias y **varios tamaños**, desde 1 hilo hasta los núcleos físicos (y lógicos).
- [ ] **Varias repeticiones**, con la variabilidad indicada.
- [ ] **Intervalo medido** dicho explícitamente; `omp_get_wtime`, nunca `clock()`.
- [ ] **Características del PC** (`lscpu`: modelo, núcleos, hilos y cachés).
- [ ] **Comparación con MPI** en condiciones equivalentes y las diferencias de entorno dichas.
- [ ] **Esquemas de ejecución** de las dos versiones.
- [ ] Las **7 cuestiones** respondidas con código o datos.
- [ ] Sección de **fuentes**: qué es del profesorado, qué habéis hecho vosotros y qué herramientas habéis usado.

**Lo que marca la diferencia:**
- [ ] Explicar **por qué no** se paraleliza el bucle de distancias y **por qué no** sirve `collapse` (y, mejor aún, medirlo).
- [ ] Experimento **`reduction` vs `atomic` vs `critical`** con tiempos.
- [ ] Dibujar la cota teórica **50/⌈50/p⌉** sobre la gráfica de tareas.
- [ ] Medir el **sobrecoste con 1 hilo** (OpenMP con 1 hilo frente a la secuencial).
- [ ] Usar **`depend`** de verdad (split → evaluaciones), no solo `task` + `taskwait`.
- [ ] Hablar del **ancho de banda de memoria** con números (MB del train frente al tamaño de la caché).
- [ ] Proponer el **híbrido MPI + OpenMP** como conclusión.

**Errores típicos:**
- ❌ Dejar el `push_back` de `labels` dentro del `parallel for`: a veces funciona y otras falla, y es una carrera.
- ❌ Usar `critical` alrededor de `matches++` "por si acaso": funciona, pero es lento y no está justificado.
- ❌ Paralelismo anidado sin querer (tareas que abren un `parallel for`): sobresuscripción.
- ❌ Medir con `clock()`, o con una sola ejecución.
- ❌ Comparar OpenMP en el Mac con MPI en el aula sin decirlo.
- ❌ Partir del código MPI (lo prohíbe el enunciado).
- ❌ Quitar el `cout` del bucle solo en la versión paralela: la comparación deja de ser justa.

---

## 13. Chuleta para defenderlo ante el profesor

**"¿Qué habéis hecho?"**
> "Dos versiones OpenMP del kNN partiendo del secuencial. La primera reparte entre hilos el bucle de
> muestras de `classifyAndEvaluate` con `parallel for` y `reduction(+:matches)`. La segunda reparte con
> `task` las 50 evaluaciones (K, fold) de la validación cruzada, con `depend` entre la división de cada fold
> y sus evaluaciones, y un `taskwait` antes de elegir el mejor K. Las dos dan el mismo K y la misma
> accuracy que la secuencial."

**"¿Qué carreras había?"**
> "El `push_back` en `labels` y el `matches++`, que son variables compartidas. Las evitamos reservando el
> vector y escribiendo cada hilo su posición, y con una `reduction`. También quitamos el `cout` de progreso
> del bucle. El train es compartido, pero solo se lee, así que no hay carrera."

**"¿Por qué no paralelizáis el bucle de distancias?"**
> "Porque cada iteración son 196 operaciones: el coste de repartir y sincronizar en cada muestra sería
> mayor que el trabajo. Y `collapse` no sirve porque los bucles no están perfectamente anidados: entre ellos
> está el `sort` y la votación."

**"¿Qué `schedule` es mejor?"**
> "Como todas las muestras cuestan lo mismo, `static` va bien y es el que menos gestión tiene. `dynamic` y
> `guided` solo ganan si los núcleos son de velocidad distinta o hay hyperthreading. En nuestras medidas…
> *(tu dato)*."

**"¿Cuál escala mejor?"**
> "La de bucles, porque tiene miles de iteraciones y la carga queda equilibrada. La de tareas solo tiene 50
> trabajos, así que con p hilos el speed-up máximo es 50/⌈50/p⌉. Las dos acaban limitadas por el ancho de
> banda de memoria, porque todos los hilos recorren el conjunto de entrenamiento."

**"¿MPI u OpenMP?"**
> "En un solo ordenador, OpenMP: comparte los datos en vez de copiarlos, no hay mensajes y se programa con
> unas pocas directivas, aunque hay que vigilar las carreras. MPI es necesario para usar varios ordenadores.
> En un clúster real lo mejor sería combinarlos: MPI entre nodos y OpenMP dentro de cada uno."

**"¿Cómo se ejecuta?"**
```bash
make                                    # compila secuencial y las 2 versiones OpenMP
cd build && ./get_dataset.sh            # datos MNIST (solo la primera vez)
./knn_seq 4000 20000 1000 1 10 5        # secuencial
OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic,16 ./knn_omp_bucles 4000 20000 1000 1 10 5
OMP_NUM_THREADS=8 ./knn_omp_tareas 4000 20000 1000 1 10 5
../scripts/bench.sh                     # todas las medidas → resultados/omp.csv
```
