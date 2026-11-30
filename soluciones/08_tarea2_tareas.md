# 8. Tarea 2: paralelismo de tareas (solución paso a paso)

## Partimos de

- `omp/main_bucles.cc` (el main secuencial con reloj y CSV) y la estructura original:
  ```cpp
  // main.cc: fineTuning
  for (k = minK; k <= maxK; k++) {
      double accuracy = crossValidation.validate(k);   // dentro: for fold → split + KNN + classifyAndEvaluate
      if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = k; }
  }
  ```
- `omp/knn_omp.cc` de la Tarea 1.

**Objetivo:** un nivel **distinto** al de la Tarea 1: cada **tarea** hace una evaluación **(K, fold)**
completa.

---

## Cambio 1: un `main` nuevo, `omp/main_tareas.cc`

Cópialo de `main_bucles.cc`. Vamos a sustituir `fineTuning` (que usa `CrossValidation`) por una versión
propia con tareas, y la evaluación final por un `taskloop`.

## Cambio 2: tu propia función de división

`CrossValidation::splitDataset` es **privada**, así que no se puede llamar desde fuera. Se reescribe con
**la misma lógica** (mismas particiones, como exige el enunciado):
```cpp
static void dividir(const std::vector<TSample>& dataset, unsigned folds, unsigned fold,
                    std::vector<TSample>& train, std::vector<TSample>& val) {
    const size_t n = dataset.size();
    const size_t start = n * fold / folds, end = n * (fold + 1) / folds;   // igual que el original
    for (size_t i = 0; i < n; i++)
        (i < start || i >= end ? train : val).push_back(dataset[i]);
}
```
**Mejora:** el original divide **50 veces** (una por K y fold). Aquí se divide **5 veces**, una por fold,
y los 10 K reutilizan el resultado.

## Cambio 3: estructura de datos compartida

```cpp
const int nK = maxK - minK + 1;
std::vector<std::vector<TSample>> tr(folds), va(folds);   // un train y una validación por fold
std::vector<double> acc(nK * folds, 0.0);                 // UNA CASILLA POR TAREA
char dep[MAX_FOLDS];                                       // testigos para depend
```
**Por qué una casilla por tarea:** cada tarea escribe **solo la suya**, así que no hay carrera y no hace
falta `critical`, `atomic` ni `reduction`.

## Cambio 4: crear las tareas (`parallel` + `single`)

```cpp
#pragma omp parallel shared(tr, va, acc, dep, dataset)
#pragma omp single
{
    for (unsigned f = 0; f < folds; f++) {
        #pragma omp task depend(out: dep[f]) firstprivate(f)
        dividir(dataset, folds, f, tr[f], va[f]);

        for (unsigned k = minK; k <= maxK; k++) {
            #pragma omp task depend(in: dep[f]) firstprivate(f, k)
            {
                KNN knn(tr[f], k);
                std::vector<int> labels;
                acc[(k - minK) * folds + f] = knn.classifyAndEvaluate(va[f], labels);
            }
        }
    }
    #pragma omp taskwait
}
```
Qué hace cada pieza:
- `parallel` + `single`: **un** hilo recorre los bucles **creando** tareas, y **todos** (también ese) las ejecutan.
- `depend(out: dep[f])` en el split y `depend(in: dep[f])` en las evaluaciones: la evaluación (K, f)
  **espera solo a su split**, no a todos. Las 10 evaluaciones de un fold (`in`, `in`, …) pueden ir **a la vez**.
- `firstprivate(f, k)`: la tarea guarda **el valor de `f` y `k` del momento en que se crea**. Sin esto,
  leería `f` y `k` cuando se ejecutara, quizá ya cambiados por el bucle.
- `taskwait`: espera a **todas** antes de elegir el mejor K (dependencia real).

⚠️ **Error que te vas a encontrar:**
```
error: 'dep' does not have pointer or array type
```
si declaras `std::vector<char> dep(folds)`. `depend` necesita un **array normal**: `char dep[64];`.

## Cambio 5: reducción secuencial, en el mismo orden que el original

```cpp
unsigned bestK = minK; double bestAccuracy = 0.0;
for (int ki = 0; ki < nK; ki++) {
    double accuracy = 0.0;
    for (unsigned f = 0; f < folds; f++) accuracy += acc[ki * folds + f];   // folds en orden 0..4
    accuracy /= folds;
    if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = minK + ki; }   // '>' estricto
}
```
**Por qué en secuencial y en este orden:** la suma de `double` **no es asociativa**: sumar los folds en otro
orden podría cambiar el último decimal y, en un empate, el mejor K. Sumando en el mismo orden que
`validate` y con `>` estricto (en un empate gana el K menor), el resultado es **idéntico bit a bit**. Son
50 sumas, así que no merece la pena paralelizarlo.

## Cambio 6: evitar el paralelismo anidado

Si las tareas llaman al `classifyAndEvaluate` **con `parallel for`** de la Tarea 1, cada tarea intentaría
abrir **otro equipo de hilos**. Solución en dos capas:
1. **Makefile:** la versión de tareas se enlaza con `knn_omp.cc` compilado **sin** `-fopenmp` (un `.o`
   aparte). Así `classifyAndEvaluate` es secuencial dentro de cada tarea.
   ```make
   build/obj/knn_seq.o: omp/knn_omp.cc
   	$(CXX) $(OPT) $(INC) -c -o $@ omp/knn_omp.cc               # SIN -fopenmp
   build/knn_omp_tareas: omp/main_tareas.cc build/obj/knn_seq.o ...
   	$(CXX) $(OPT) -fopenmp $(INC) -o $@ omp/main_tareas.cc build/obj/knn_seq.o ...
   ```
2. **Por seguridad:** `omp_set_max_active_levels(1);` al inicio del `main`.

## Cambio 7: la evaluación final con `taskloop`

```cpp
labels.assign(n, -1);
#pragma omp parallel shared(knn, test, labels)
#pragma omp single
{
    #pragma omp taskloop grainsize(grain)
    for (int i = 0; i < n; i++)
        labels[i] = knn.classify(test[i]);     // posiciones disjuntas
}                                               // taskloop lleva un taskgroup implícito
int matches = 0;
for (int i = 0; i < n; i++) if (labels[i] == test[i].label) matches++;   // conteo secuencial
```
- `grainsize(G)`: cada tarea clasifica unas `G` muestras. Se elige con la variable `GRAIN` (por defecto 16).
- Los aciertos se cuentan **después**, en secuencial: no hace falta ninguna reducción.

## ✅ Comprobaciones

```bash
for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./knn_omp_tareas 2000 10000 500 1 10 5 | grep -E "^K: 4|^Best|^Test"; done
```
Siempre `K: 4 Accuracy: 91.6%`, `Best k: 4` y `Test accuracy: 0.948`.

## Granularidad y equilibrio: la tabla de la memoria

| | Nº | Trabajo de cada una | Datos que lee | Datos que escribe |
|---|---|---|---|---|
| Tarea *split* | 5 | Copiar nCV muestras | `dataset` | `tr[f]`, `va[f]` |
| Tarea *eval* | 50 | Clasificar nCV/5 contra 4·nCV/5 | `tr[f]`, `va[f]` | `acc[k][f]` |
| Tareas *taskloop* | ⌈nTest/G⌉ | Clasificar G muestras contra nTrain | `train`, `test` | `labels[i..i+G)` |

**Cota del equilibrio en el ajuste:** el hilo más cargado hace ⌈50/p⌉ evaluaciones, así que
**S_max = 50/⌈50/p⌉** (p = 8 → 7,14; p = 10 → 10; p = 12 → 10, ¡igual que con 10!).

## Bucles vs tareas: conclusión que debes poder escribir

| | Bucles | Tareas |
|---|---|---|
| Nivel | Muestra | (K, fold) |
| Nº de trabajos | 400–1 600 por llamada | 50 (+5) |
| Sincronización | Una barrera por llamada: 51 | Una `taskwait` (+ un `taskgroup` en el test) |
| Equilibrio | Muy fino | A escalones (⌈50/p⌉) |
| Memoria | Un `KNN` (copia del train) cada vez | Hasta **p `KNN` a la vez** → más memoria y más presión sobre la caché |
| Dependencias | Implícitas en el orden | Explícitas con `depend` |
