# 7. Tarea 1: paralelismo de bucles (solución paso a paso)

## Partimos de

`prac3_knn/knn.cc`, el original del profesorado. Este es el bucle que vamos a paralelizar:

```cpp
double KNN::classifyAndEvaluate(const std::vector<TSample> &test, std::vector<int> &labels) const
{
    if (test.empty()) throw std::invalid_argument("Test set is empty");
    int matches = 0;
    for(int i=0;i<test.size();i++)
    {
        std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush;
        int label = this->classify(test[i]);
        labels.push_back(label);
        if(label == test[i].label) matches++;
    }
    return matches / (double)test.size();
}
```

**Regla de oro durante toda la tarea:** después de **cada** cambio, compila y comprueba que sale la
[referencia](README.md) (`Best k: 4`, `Test accuracy: 0.948`). Si un cambio la rompe, sabes exactamente cuál ha sido.

---

## Cambio 1: copiar `knn.cc` a `omp/knn_omp.cc`

```bash
cp prac3_knn/knn.cc omp/knn_omp.cc
```
Este fichero será **a la vez** la versión secuencial (compilado sin `-fopenmp`) y la paralela (con
`-fopenmp`). Así las dos tienen exactamente el mismo código y el speed-up mide **solo** el paralelismo.

## Cambio 2: un `main` con reloj de pared y CSV

`omp/main_bucles.cc` = `prac3_knn/main_seq.cc` con:
- `reloj()`: `omp_get_wtime()` si hay OpenMP (`#ifdef _OPENMP`), si no `steady_clock`. **Nunca `clock()`.**
- Una línea `CSV,version,hilos,schedule,...` para el script de medidas.
- El nombre de la versión entra por macro: `-DVERSION_NAME='"bucles"'`.

(Yo saqué lo común a `omp/comun.h` para reutilizarlo en la versión de tareas.)

Reglas del Makefile, con **el mismo fichero** y solo `-fopenmp` de diferencia:
```make
build/knn_seq:        ... $(CXX) $(OPT)          -DVERSION_NAME='"secuencial"' ... omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
build/knn_omp_bucles: ... $(CXX) $(OPT) -fopenmp -DVERSION_NAME='"bucles"'     ... omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
```
✅ `./knn_seq 2000 10000 500 1 10 5` da la referencia (todavía no hay nada paralelo).

## Cambio 3: quitar el `cout` de progreso

```diff
     for(int i=0;i<test.size();i++)
     {
-        std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush;
         int label = this->classify(test[i]);
```
**Por qué:** con varios hilos, la salida sale mezclada y, peor, `cout` se convierte en un punto de
**serialización** dentro del bucle (los hilos se esperan para escribir). Como está en el mismo fichero, **se
quita también en la secuencial**: la comparación sigue siendo justa. **Explícalo en la memoria.**

## Cambio 4: `reserve` en `classify`

```diff
     std::vector<KNNResult> results;
+    results.reserve(n);
     for(int i=0;i<n;i++)
         results.push_back(KNNResult(test, this->train[i]));
```
**Por qué:** es la lección de la Tarea 0 de la P3 (vectores dinámicos). Sin `reserve`, el vector se
realoja ~15 veces por clasificación, y con varios hilos todos piden memoria a la vez (el `malloc` tiene
**contención**). `results` es **local**, así que cada hilo tiene el suyo y **no hay carrera**.

## Cambio 5: `labels` con tamaño fijo

```diff
-    int matches = 0;
-    for(int i=0;i<test.size();i++)
+    const int n = static_cast<int>(test.size());
+    labels.assign(n, -1);          // tamaño fijo ANTES del bucle
+    int matches = 0;
+    for (int i = 0; i < n; i++)
     {
         int label = this->classify(test[i]);
-        labels.push_back(label);
+        labels[i] = label;         // cada iteración escribe SU posición
```
**Por qué:** `push_back` concurrente es una **carrera grave**: dos hilos pueden realojar el vector a la vez
(se corrompe la memoria) y, aunque no fallara, las etiquetas quedarían **desordenadas**. Con el tamaño
fijo, cada iteración escribe en una **posición distinta**: sin carrera y sin sincronizar.

## Cambio 6: comprobar `k` fuera del bucle

```diff
     if (test.empty()) throw std::invalid_argument("Test set is empty");
+    if (k < 1 || static_cast<std::size_t>(k) > train.size())
+        throw std::invalid_argument("k must be between 1 and the training size");
```
**Por qué:** `classify` lanza una excepción si `k` no es válido, y **una excepción no puede salir de una
región paralela** de OpenMP (el programa abortaría). Así se lanza **antes** de entrar.

## Cambio 7: la directiva

```diff
+    #pragma omp parallel for schedule(runtime) reduction(+:matches)
     for (int i = 0; i < n; i++)
```
- `parallel for`: reparte las `n` iteraciones entre los hilos.
- `reduction(+:matches)`: cada hilo suma en **su copia** (que empieza en 0) y al final se suman todas.
- `schedule(runtime)`: la política se lee de `OMP_SCHEDULE`, así que se puede **experimentar sin recompilar**.

✅ **Comprobación de corrección** (la más importante de la práctica):
```bash
for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./knn_omp_bucles 2000 10000 500 1 10 5 | grep -E "^Best|^Test"; done
```
Tiene que salir **siempre** `Best k: 4` y `Test accuracy: 0.948`. **Tiene que ser idéntico, no "casi"**,
porque cada muestra se calcula igual que en la secuencial y la suma es de enteros (el orden no importa).

✅ **Comprobación de rendimiento:** con 4 hilos, el `TOTAL (sin carga)` debe ser ~3–3,5× menor que el de
`./knn_seq`. Si sale **igual**, no has compilado con `-fopenmp`. Si sale **más lento**, mira si tienes otra
región paralela anidada.

## Cambio 8: la tabla de variables (va a la memoria)

| Variable | Ámbito | Justificación |
|---|---|---|
| `this->train`, `this->k`, `test` | shared, solo lectura | Nadie escribe → sin carrera; una sola copia en memoria |
| `labels` | shared, escritura en posiciones disjuntas | `labels[i]` solo lo escribe la iteración `i` |
| `matches` | reduction(+) | Acumulador |
| `n` | shared, solo lectura | Constante |
| `i` | private | Variable del `for` paralelo |
| `label` | private | Declarada dentro del bucle |
| `results` (en `classify`) | private | Local de la función → en la pila de cada hilo |

## Cambio 9: variantes para los experimentos (extra)

En el mismo fichero, con macros, sin duplicar código:
```cpp
#if defined(PAR_DISTANCIAS)
    /* sin pragma aquí: el paralelismo está en el bucle interior de classify */
#elif SYNC == 0
    #pragma omp parallel for schedule(runtime) reduction(+:matches)
#else
    #pragma omp parallel for schedule(runtime)
#endif
    for (...) {
        ...
        if (label == test[i].label) {
#if SYNC == 1
            #pragma omp atomic
            matches++;
#elif SYNC == 2
            #pragma omp critical
            matches++;
#else
            matches++;
#endif
        }
```
Y en `classify`, con `PAR_DISTANCIAS`, un `parallel for` sobre el bucle de distancias, escribiendo
`results[i]` en un vector de tamaño fijo. Makefile: `-DSYNC=1`, `-DSYNC=2` y `-DPAR_DISTANCIAS`
(`make variantes`).
✅ Las tres variantes deben dar **también** la referencia. **Las tres son correctas**: lo que cambia es el **coste**.

## Cambio 10: experimentos de `schedule`

```bash
for s in static static,1 static,16 dynamic,1 dynamic,16 guided,1 guided,16; do
  OMP_NUM_THREADS=10 OMP_SCHEDULE=$s ./knn_omp_bucles 4000 20000 1000 1 10 5 | grep '^CSV'
done
```
(`bench.sh` lo hace con repeticiones: parte `schedule`.) Resultados y explicación en [09](09_tarea3_medir.md).

## `collapse` y bucle anidado: la respuesta

- **`collapse` no es aplicable** al par muestras/distancias: no están **perfectamente anidados** (entre
  ellos están `std::sort`, `histogram` y `maxVotesLabel`), y además el bucle interior rellena un vector que
  después se ordena entero.
- **Anidado (distancias):** correcto, pero lento. Se abre y cierra una región paralela **por cada muestra**
  para repartir trabajos de 196 operaciones. Se mide con la variante `distancias` (ver
  [09](09_tarea3_medir.md)).
- `collapse(2)` **sí** encajaría en (K, fold) si se reescribe `fineTuning`, pero ese nivel lo usamos en la
  versión de tareas.

## ❌ Errores típicos (y cómo los notas)

| Error | Síntoma |
|---|---|
| Olvidar `reduction` | `Test accuracy` **a veces** algo menor que 0.948 (se pierden incrementos). Puede salir bien por casualidad, porque `matches++` es raro frente al coste de `classify`: **que salga bien una vez no demuestra nada** |
| Dejar `push_back` | Cuelgues, `double free or corruption` o accuracies distintas en cada ejecución |
| `critical` alrededor de todo el cuerpo | Correcto pero **sin speed-up** (serializas todo) |
| Compilar sin `-fopenmp` | Correcto, pero el mismo tiempo con 1 o con 8 hilos |
| `clock()` para medir | El tiempo "sube" al añadir hilos |
