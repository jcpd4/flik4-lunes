# 8. Tarea 2: paralelismo de tareas (solución paso a paso con el código)

Igual que en la [Tarea 1](07_tarea1_bucles.md): cada cambio tiene **el código**, **por qué** se hace,
los comandos para **🍎 Mac** y **🐧 Linux**, y un **✅ Comprobación**. Después de cada cambio, el resultado
tiene que seguir siendo `Best k: 4` y `Test accuracy: 0.948`.

> Las salidas son **reales** (MacBook Air M4, 10 núcleos). Los fallos de *"Provoca tú los errores"* también.

## Partimos de

- La Tarea 1 terminada: `omp/knn_omp.cc` (con `parallel for`), `omp/main_bucles.cc` y su Makefile ([07](07_tarea1_bucles.md)).
- La región **R2** de la [Tarea 0](06_tarea0.md): los bucles de K y de folds, repartidos entre
  [`main.cc:40-53`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/main.cc#L40-L53) y
  [`crossValidation.cc:24-43`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/crossValidation.cc#L24-L43).
  Juntos, son esto:
  ```cpp
  for (k = minK; k <= maxK; k++) {                  // main.cc: fineTuning
      double accuracy = 0.0;
      for (fold = 0; fold < folds; fold++) {        // crossValidation.cc: validate(k)
          splitDataset(train, test, fold);          //   ← se repite para CADA k (50 veces en total)
          KNN knn(train, k);
          accuracy += knn.classifyAndEvaluate(test, labels);
      }
      accuracy /= folds;
      if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = k; }
  }
  ```

**Objetivo:** un nivel **distinto** al de la Tarea 1. Allí se repartían las **muestras**; aquí cada **tarea**
es una evaluación **(K, fold)** completa: 10 × 5 = **50 tareas**.

**Resultado final de este apartado:**
[`omp/main_tareas.cc`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc) y sus reglas del
[`Makefile`](https://github.com/jcpd4/flik4-lunes/blob/main/Makefile).

---

## Cambio 1: un `main` nuevo

| 🍎 Mac | 🐧 Linux |
|---|---|
| `cp omp/main_bucles.cc omp/main_tareas.cc` | igual |

En este fichero vas a sustituir `fineTuning` (que usa la clase `CrossValidation`) por una versión propia con
tareas (cambios 2 a 6), y la evaluación final por un `taskloop` (cambio 7). Quita el
`#include "crossValidation.h"`: ya no lo vas a usar.

## Cambio 2: tu propia función de división

`CrossValidation::splitDataset` es un método **privado**, así que no se puede llamar desde fuera. Se
reescribe con **la misma lógica** (mismas particiones, como exige el enunciado).

Original, [`crossValidation.cc:51-66`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/crossValidation.cc#L51-L66):
```cpp
int start = this->dataset.size() * fold / this->folds;
int end = this->dataset.size() * (fold + 1) / this->folds;
for(int i=0;i<this->dataset.size();i++)
{
    if(i<start || i>=end) train.push_back(this->dataset[i]);
    else                  validation.push_back(this->dataset[i]);
}
```
Nuevo, [`omp/main_tareas.cc:49-59`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L49-L59):
```cpp
static void dividir(const std::vector<TSample>& dataset, unsigned folds, unsigned fold,
                    std::vector<TSample>& train, std::vector<TSample>& val) {
    const size_t n = dataset.size();
    const size_t start = n * fold / folds, end = n * (fold + 1) / folds;   // ← la MISMA fórmula
    train.clear(); val.clear();
    train.reserve(n - (end - start)); val.reserve(end - start);          // ← lección de la Tarea 0 (P3)
    for (size_t i = 0; i < n; i++) {
        if (i < start || i >= end) train.push_back(dataset[i]);
        else val.push_back(dataset[i]);
    }
}
```
**Mejora:** el original divide **50 veces** (una por cada K y fold); aquí se divide **5 veces**, una por
fold, y los 10 K de ese fold reutilizan el resultado.

## Cambio 3: los datos compartidos

[`omp/main_tareas.cc:62-66`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L62-L66):
```cpp
const int nK = maxK - minK + 1;
std::vector<std::vector<TSample>> tr(folds), va(folds);   // un train y una validación por fold
std::vector<double> acc(nK * folds, 0.0);                 // UNA CASILLA POR TAREA (K, fold)
char dep[MAX_FOLDS];                                       // "testigos" para depend (cambio 5)
(void)dep;                                                 // evita el aviso "unused variable"
```
**Por qué una casilla por tarea:** en el original, `accuracy += acc` acumulaba en **una** variable. Si 50
tareas sumaran ahí a la vez sería una **carrera** (como el `matches++` de la Tarea 1). Con una casilla por
tarea, cada una escribe **solo la suya**: no hace falta `critical`, `atomic` ni `reduction`.

La casilla de la tarea (K, f) es `acc[(K - minK) * folds + f]`. Por ejemplo, con 5 folds:
```
acc[ 0] acc[ 1] acc[ 2] acc[ 3] acc[ 4]   ← K=1, folds 0..4
acc[ 5] acc[ 6] acc[ 7] acc[ 8] acc[ 9]   ← K=2
...
acc[45] acc[46] acc[47] acc[48] acc[49]   ← K=10
```

## Cambio 4: crear las tareas (primero sin `depend`, para entender la estructura)

```cpp
#pragma omp parallel shared(tr, va, acc, dep, dataset)   // crea el equipo de hilos
#pragma omp single                                        // UN hilo crea las tareas…
{                                                         // …y TODOS las ejecutan
    for (unsigned f = 0; f < folds; f++) {
        #pragma omp task firstprivate(f)                  // tarea "split" del fold f
        dividir(dataset, folds, f, tr[f], va[f]);

        for (unsigned k = minK; k <= maxK; k++) {
            #pragma omp task firstprivate(f, k)           // tarea "eval" (k, f)
            {
                KNN knn(tr[f], k);                        // privado de la tarea
                std::vector<int> labels;                  // privado de la tarea
                acc[(k - minK) * folds + f] = knn.classifyAndEvaluate(va[f], labels);
            }
        }
    }
    #pragma omp taskwait                                  // esperar a todas
}
```
| Pieza | Qué hace |
|---|---|
| `parallel` | Crea el equipo de `OMP_NUM_THREADS` hilos |
| `single` | **Solo un** hilo ejecuta los bucles y **crea** las 55 tareas. Los demás llegan a la barrera del final de `single` y, mientras esperan, **ejecutan tareas** |
| `task` | Empaqueta el bloque como un trabajo que hará **cualquier hilo libre, cuando pueda** (no necesariamente ya) |
| `firstprivate(f, k)` | La tarea **se guarda una copia** de `f` y `k` con el valor **del momento en que se crea** |
| `taskwait` | El hilo que creó las tareas espera a que **terminen todas** |

⚠️ **Esta versión aún está mal**: falta el `depend` (cambio 5). Si la ejecutas, **aborta**; lo verás en
*"Provoca tú los errores"*.

**Sobre `firstprivate` (pregunta típica):** aquí `f` y `k` se declaran **dentro** del bloque `single`, así que
son privadas del hilo que crea las tareas, y OpenMP ya las haría `firstprivate` **por defecto** en cada
`task`. Escribirlo explícitamente no cambia nada, pero **documenta la intención**. **Sería imprescindible** si
`f` o `k` fueran **compartidas** (por ejemplo, declaradas antes del `parallel`): entonces la tarea leería `f`
**cuando se ejecutara**, y para entonces el bucle ya podría haberla cambiado.

## Cambio 5: las dependencias con `depend`

[`omp/main_tareas.cc:75`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L75) y
[`:83`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L83):
```diff
-        #pragma omp task firstprivate(f)
+        #pragma omp task depend(out: dep[f]) firstprivate(f)        // "yo PRODUZCO el fold f"
         dividir(dataset, folds, f, tr[f], va[f]);
         for (unsigned k = minK; k <= maxK; k++) {
-            #pragma omp task firstprivate(f, k)
+            #pragma omp task depend(in: dep[f]) firstprivate(f, k)  // "yo NECESITO el fold f"
```
**Qué hace:** `dep[f]` no guarda nada; es una **etiqueta** que relaciona tareas. Una tarea con
`depend(in: dep[f])` **no empieza** hasta que termine la tarea anterior con `depend(out: dep[f])`. Y como
todas las *eval* de un fold son `in`, **pueden ir a la vez entre ellas**.

El grafo de dependencias que queda:
```
split f=0 ──┬── eval(K=1,f=0)          split f=1 ──┬── eval(K=1,f=1)       …   split f=4 ── …
            ├── eval(K=2,f=0)                      ├── eval(K=2,f=1)
            ├── …                                  ├── …
            └── eval(K=10,f=0)                     └── eval(K=10,f=1)
```
**Ventaja frente a un `taskwait` tras los 5 splits:** las evaluaciones del fold 0 empiezan en cuanto
termina **su** split, sin esperar a los otros 4.

⚠️ **Error que te vas a encontrar** (comprobado con GCC 16) si declaras `dep` como `std::vector<char>`:
```
error: 'dep' does not have pointer or array type
```
`depend` necesita un **array normal** (`char dep[64];`) o un puntero.

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make build/knn_omp_tareas && cd build` | igual |
| `for t in 1 4 10; do OMP_NUM_THREADS=$t ./knn_omp_tareas 2000 10000 500 1 10 5 \| grep -E "^K: 4\|^Best\|^Test acc"; done` | igual (con los hilos de tu PC) |

✅ **Comprobación**, para cada número de hilos:
```
K: 4 Accuracy: 91.6%
Best k: 4 found in ... seconds
Test accuracy: 0.948 completed in ... seconds
```

## Cambio 6: la reducción, en secuencial y en el mismo orden

[`omp/main_tareas.cc:95-105`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L95-L105):
```cpp
unsigned bestK = minK;
double bestAccuracy = 0.0;
for (int ki = 0; ki < nK; ki++) {
    double accuracy = 0.0;
    for (unsigned f = 0; f < folds; f++) accuracy += acc[ki * folds + f];   // folds en orden 0,1,2,3,4
    accuracy /= folds;                                                      // igual que validate()
    if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = minK + ki; }  // '>' estricto
}
```
**Por qué en secuencial y en este orden:**
- Son 50 sumas y 10 comparaciones: paralelizarlo costaría más de lo que ahorra.
- La suma de `double` **no es asociativa** (`(a+b)+c` puede diferir de `a+(b+c)` en el último decimal).
  Sumando los folds **en el mismo orden** que `validate` (0, 1, 2, 3, 4), el resultado es **idéntico bit a bit**.
- Con `>` estricto, en un empate gana el **K menor**, igual que en el original. Si sumaras en otro orden, un
  empate podría romperse distinto y elegir **otro K**.

## Cambio 7: la evaluación final con `taskloop`

[`omp/main_tareas.cc:108-124`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L108-L124):
```cpp
static double evaluarTestTareas(const KNN& knn, const std::vector<TSample>& test,
                                std::vector<int>& labels, int grain) {
    const int n = static_cast<int>(test.size());
    labels.assign(n, -1);                                  // tamaño fijo (lección de la Tarea 1)
    #pragma omp parallel shared(knn, test, labels)
    #pragma omp single
    {
        #pragma omp taskloop grainsize(grain)              // trocea el bucle en tareas de ~grain muestras
        for (int i = 0; i < n; i++)
            labels[i] = knn.classify(test[i]);             // posiciones disjuntas: sin carrera
    }                                                      // taskloop lleva un taskgroup implícito
    int matches = 0;                                       // conteo DESPUÉS, en secuencial
    for (int i = 0; i < n; i++)
        if (labels[i] == test[i].label) matches++;
    return matches / (double)n;
}
```
- `taskloop grainsize(G)`: convierte el bucle en tareas de unas **G iteraciones** cada una. Se elige con la
  variable de entorno `GRAIN` (por defecto 16).
- Los aciertos se cuentan **al final**, recorriendo `labels`: así no hay ninguna variable compartida que
  sumar dentro de las tareas.
- Depende del mejor K: por eso va **después** de `fineTuningTareas` (la dependencia entre fases de la Tarea 0).

✅ **Comprobación:** `Test accuracy: 0.948` con cualquier `GRAIN`:
`for g in 1 16 256; do GRAIN=$g OMP_NUM_THREADS=10 ./knn_omp_tareas 2000 10000 500 1 10 5 | grep "^Test acc"; done`

## Cambio 8: evitar el paralelismo anidado

**El problema:** cada tarea *eval* llama a `classifyAndEvaluate`. Si enlazas la versión de la **Tarea 1**
(con `parallel for`), cada una de las 10 tareas que corren a la vez **intentaría abrir otro equipo de 10
hilos**: 100 hilos para 10 núcleos (**sobresuscripción**, justo lo que el enunciado pide evitar).

**Solución en dos capas:**

**a) Makefile:** la versión de tareas se enlaza con `knn_omp.cc` compilado **sin** `-fopenmp` (un `.o`
aparte), así que dentro de cada tarea `classifyAndEvaluate` es **secuencial**:
```make
build/obj/knn_seq.o: omp/knn_omp.cc
	@mkdir -p build/obj
	$(CXX) $(OPT) $(INC) -c -o $@ omp/knn_omp.cc                 # ← SIN -fopenmp

build/knn_omp_tareas: omp/main_tareas.cc build/obj/knn_seq.o
	$(CXX) $(OPT) $(OMP) $(INC) -o $@ omp/main_tareas.cc build/obj/knn_seq.o $(COMUN)
```
**b) Por seguridad**, [`omp/main_tareas.cc:134`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_tareas.cc#L134):
```cpp
omp_set_max_active_levels(1);   // como mucho 1 nivel de regiones paralelas activas
```
> Comprobado: GCC 16 ya usa `OMP_MAX_ACTIVE_LEVELS = 1` **por defecto** (se ve con `OMP_DISPLAY_ENV=true`).
> Pero eso depende del compilador y de la versión; si alguien ejecuta con `OMP_MAX_ACTIVE_LEVELS=2`, se
> anidaría. Por eso se fija en el código. **Dilo en la memoria.**

✅ **Comprobación:** `OMP_NUM_THREADS=10 OMP_DISPLAY_ENV=true ./knn_omp_tareas 2000 10000 500 1 10 5 2>&1 | grep -E "MAX_ACTIVE|^Best"`
→ `OMP_MAX_ACTIVE_LEVELS = '1'` y `Best k: 4`.

## Sobre el `taskwait` (pregunta trampa)

**¿Es imprescindible el `taskwait` de la línea 92?** Aquí **no**: al final de `single` (y de `parallel`) hay
una **barrera implícita**, y OpenMP garantiza que en una barrera **terminan todas las tareas** del equipo.
Así que, al salir del `parallel`, las 55 tareas ya han acabado. Se pone porque **hace explícita la
dependencia** ("no sigo hasta tener todas las accuracies") y porque sería **necesario** si después del
bucle, dentro del `single`, hubiera código que usara `acc`. Saber explicarlo demuestra que entiendes cómo
funcionan las tareas.

---

## 🔬 Provoca tú los errores

Las versiones incorrectas se compilan con:

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make carreras && cd build` | igual |

(Son `build/knn_tareas_sin_depend` y `build/knn_tareas_anidado`, que salen de `omp/main_tareas.cc` con las
macros `-DDEMO_SIN_DEPEND` y `-DDEMO_ANIDADO`.)

### A) Sin `depend`

```bash
for i in 1 2 3; do OMP_NUM_THREADS=10 ./knn_tareas_sin_depend 2000 10000 500 1 10 5; echo "exit=$?"; done
```
Resultado real, las **5 de 5** veces que se ejecutó:
```
terminate called after throwing an instance of 'std::invalid_argument'
  what():  Test set is empty
Abort trap: 6          exit=134
```
**Por qué:** una tarea *eval* empezó **antes** que el *split* de su fold, encontró `va[f]` **vacío** y
`classifyAndEvaluate` lanzó la excepción "Test set is empty". Una excepción que sale de una tarea **aborta
el programa**.

**Falla incluso con 1 hilo** (`OMP_NUM_THREADS=1`), comprobado: con un solo hilo, OpenMP no tiene por qué
ejecutar las tareas en el orden en que se crearon. **El orden de creación no es el orden de ejecución**, y
por eso hacen falta `depend` (o `taskwait`) para expresar las dependencias.

### B) Paralelismo anidado

`knn_tareas_anidado` se enlaza con el `classifyAndEvaluate` **paralelo** de la Tarea 1 y **no** llama a
`omp_set_max_active_levels(1)`:
```bash
OMP_NUM_THREADS=10                         ./knn_tareas_anidado 2000 10000 500 1 10 5 | grep TOTAL   # GCC lo limita a 1 nivel
OMP_NUM_THREADS=10 OMP_MAX_ACTIVE_LEVELS=2 ./knn_tareas_anidado 2000 10000 500 1 10 5 | grep TOTAL   # anida de verdad
OMP_NUM_THREADS=10                         ./knn_omp_tareas     2000 10000 500 1 10 5 | grep TOTAL   # la correcta
```
**Resultado real** (`TOTAL (sin carga)` en segundos, 3 ejecuciones; las tres versiones dan `0.948`):

| `OMP_NUM_THREADS` | Correcta (`knn_omp_tareas`) | Anidada, por defecto | Anidada con `OMP_MAX_ACTIVE_LEVELS=2` |
|---|---|---|---|
| 10 | 0,73 – 0,82 | 0,74 – 0,84 | 0,71 – 0,82 |
| **4** | **1,43 – 1,47** | — | **0,81 – 0,84** ← ¿"más rápida"? |

**Cómo se interpreta (esto es lo importante):**
- **Por defecto no anida** (GCC limita a 1 nivel), así que sale igual que la correcta.
- Con 2 niveles **no es más lenta**. Al contrario: con "4 hilos" va **mucho más rápida**. **¡Pero es
  trampa!** Cada una de las 4 tareas que corren a la vez abre **otro equipo de 4 hilos**: hasta **16 hilos**,
  que en el M4 ocupan los **10 núcleos**. Estás midiendo "4 hilos" pero usas 10 núcleos: **el speed-up con
  p = 4 sería falso**.
- Con 10 hilos se crean hasta **100 hilos para 10 núcleos** (sobresuscripción). Aquí no se nota en el tiempo
  porque cada trabajo es grande (milisegundos), pero gasta más memoria (una pila por hilo) y más cambios de
  contexto, y con un grano más fino o el equipo cargado sí empeoraría.

**Conclusión para la memoria:**
> "El paralelismo anidado inadvertido no cambia el resultado, pero hace que el número de hilos real deje de
> ser el que fijamos con `OMP_NUM_THREADS`: con 4 hilos se llegaban a crear 16 (4 equipos de 4) y la
> ejecución usaba los 10 núcleos del equipo, por lo que el speed-up medido para p = 4 sería falso. Para que
> las medidas sean válidas, enlazamos la versión secuencial de `classifyAndEvaluate` y fijamos
> `omp_set_max_active_levels(1)`."

> ℹ️ En macOS sale `libgomp: Affinity not supported on this configuration` si pones
> `OMP_PROC_BIND`/`OMP_PLACES`: en Mac se **ignoran**. En Linux (PCs del aula) sí funcionan.

---

## La tabla de granularidad (va a la memoria)

| Tarea | Nº | Trabajo de cada una | Lee | Escribe |
|---|---|---|---|---|
| *split* | 5 | Copiar nCV muestras | `dataset` | `tr[f]`, `va[f]` |
| *eval* | 50 | Clasificar nCV/5 muestras contra 4·nCV/5 | `tr[f]`, `va[f]` | `acc[k][f]` |
| *taskloop* | ⌈nTest/G⌉ | Clasificar G muestras contra nTrain | `train`, `test` | `labels[i..i+G)` |

**Cota del equilibrio en el ajuste:** el hilo más cargado hace ⌈50/p⌉ evaluaciones, así que
**S_max = 50/⌈50/p⌉**:

| p | 1 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| ⌈50/p⌉ | 50 | 25 | 13 | 9 | 7 | **5** | **5** |
| S_max del ajuste | 1 | 2,0 | 3,85 | 5,56 | 7,14 | **10** | **10** (¡igual que con 10!) |

Con 12 hilos, 10 hacen 4 evaluaciones y 2 hacen 5: todos esperan a esos 2, y los 2 hilos extra **no sirven
de nada** en el ajuste.

## Bucles vs tareas: la conclusión que debes poder escribir

| | Bucles (Tarea 1) | Tareas (Tarea 2) |
|---|---|---|
| Nivel | Muestra | (K, fold) |
| Nº de trabajos | 400–1 600 por llamada | 50 (+ 5 splits) |
| Sincronización | Una barrera implícita por llamada: **51** | **Una** `taskwait` (+ un `taskgroup` en el test) |
| Equilibrio | Muy fino | A escalones (⌈50/p⌉) |
| Memoria | Un `KNN` (copia del train) cada vez | Hasta **p `KNN` a la vez** → más memoria y más presión sobre la caché |
| Dependencias | Implícitas en el orden del código | Explícitas con `depend` |
| Splits | 50 (como el original) | 5 (reutilizados) |

**Siguiente:** [9. Tarea 3](09_tarea3_medir.md) (las medidas).
