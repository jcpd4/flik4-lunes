# 3. Mapa del código kNN: compruébalo

Hazlo tú primero: abre `prac3_knn/main.cc`, `crossValidation.cc` y `knn.cc` y dibuja el árbol de llamadas
con los bucles. Luego compara.

**1. Árbol de llamadas con los bucles.**
<details><summary>Ver solución</summary>

```
main
├─ loadDataset                                 (lee MNIST)
├─ fineTuning(1, 10, primeras 20000, 5)        for k = 1..10                  [10 iteraciones]
│   └─ CrossValidation::validate(k)            for fold = 0..4                [5 iteraciones]
│       ├─ splitDataset(train, val, fold)      for i en dataset (copia)
│       ├─ KNN knn(train, k)                   copia el train (push_back)
│       └─ classifyAndEvaluate(val)            for i en val                   [nCV/5 iteraciones]
│           └─ classify(val[i])                for j en train → euclidean     [4·nCV/5 iteraciones]
│               ├─ euclidean                   for 196 píxeles
│               ├─ std::sort(results)          O(n log n)
│               └─ histogram + maxVotesLabel   votación de los K primeros
└─ KNN(train completo, bestK).classifyAndEvaluate(test)
```
</details>

**2. ¿Cuántas veces se llama a `euclidean` en el ajuste? (con nCV y 5 folds)**
<details><summary>Ver solución</summary>

Por cada (K, fold): `(nCV/5)` muestras de validación × `(4·nCV/5)` de train = `0,16·nCV²`.
Por 50 (K, fold): `50 × 0,16·nCV² = 8·nCV²`. Con nCV = 20 000 son **3,2·10⁹ distancias**.
El test añade `nTest × nTrain` = 10 000 × 60 000 = 6·10⁸. **El coste es cuadrático en nCV.**

Detalle para lucirse: el **K no cambia el coste**. Para cualquier K se calculan todas las distancias y se
ordenan; el K solo decide cuántos vecinos votan.
</details>

**3. ¿Qué funciones salen arriba en gprof y por qué?**
<details><summary>Ver solución</summary>

Lo esperable (compruébalo con **tu** informe de gprof de la P3, hecho en Linux): `euclidean` (la más
llamada y la que más tiempo propio tiene), luego la ordenación (`std::sort`, que aparece como
`__introsort_loop` o similar, y las comparaciones `KNNResult::operator<`) y el `push_back` de `results`.
Todas cuelgan de `classify`, que cuelga de `classifyAndEvaluate`. **Casi todo el tiempo queda por debajo de
`classifyAndEvaluate`.** Con `-O2`, parte de esas funciones se integran (*inlining*) y su tiempo se suma
al de `classify`: por eso el enunciado pide comparar `-O0` y `-O2`.
</details>

**4. Rellena la tabla de niveles: nº de trabajos y si conviene.**
<details><summary>Ver solución</summary>

| Nivel | Nº de trabajos | Tamaño | ¿Conviene? |
|---|---|---|---|
| K | 10 | enorme | Pocos: con más de 10 hilos sobran hilos, y se desequilibra |
| (K, fold) | **50** | grande | ✅ Tareas |
| muestra | **400 – 10 000** | ~ms | ✅ Bucles |
| distancia | 16 000 por muestra | 196 flops | ❌ Demasiado fino |
| píxel (dentro de `euclidean`) | 196 | 1 flop | ❌❌ Absurdo (si acaso, vectorización SIMD) |
</details>

**5. ¿Qué depende de qué? (para el grafo)**
<details><summary>Ver solución</summary>

- `classify` de muestras distintas: **independientes** (solo leen el train).
- (K, fold) distintos: **independientes** entre sí, salvo que todos necesitan el split de su fold.
- Media de K: necesita **sus 5 folds**. Mejor K: necesita **todos los K**.
- Evaluación final: necesita **el mejor K** (dependencia entre las fases de ajuste y test).
</details>
