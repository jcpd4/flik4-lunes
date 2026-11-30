# 6. Tarea 0: regiones candidatas (solución)

## Partimos de

El código de `prac3_knn/`, el gprof de la P3 y el mapa del [apartado 3](03_mapa.md).

## Paso 1: anotar los parámetros del tamaño del problema

| Parámetro | Original (`main.cc`) | Medidas de la P3 y P4 | Efecto en el coste |
|---|---|---|---|
| `nCV` (muestras de validación cruzada) | 20 000 | 2 000 / 4 000 / 8 000 | **Cuadrático**: 8·nCV² distancias |
| `nTrain` (train de la evaluación final) | 60 000 | 20 000 | Lineal (× nTest) |
| `nTest` | 10 000 | 1 000 | Lineal (× nTrain) |
| `folds` | 5 | 5 | Número de evaluaciones por K |
| K | 1..10 | 1..10 | 10 valores; **no** cambia el coste por evaluación |
| Dimensión | 14×14 = 196 | 196 | Coste de cada distancia |

## Paso 2: la tabla de regiones (el entregable)

| # | Región (fichero) | Tipo | Dependencias | Decisión |
|---|---|---|---|---|
| R1 | Bucle de muestras en `KNN::classifyAndEvaluate` (`knn.cc`) | Datos | Entre iteraciones, ninguna. Comparten `matches` (acumulador) y `labels` (`push_back`) → hay que cambiarlos | ✅ **Versión 1** |
| R2 | Bucles `k` y `fold` (`main.cc` `fineTuning` + `crossValidation.cc` `validate`) | Tareas | (K, f) independientes; cada una necesita el split de su fold; la media por K y el mejor K son reducciones | ✅ **Versión 2** |
| R3 | Bucle de distancias en `KNN::classify` | Datos (fino) | `results` se rellena y luego se ordena completo | ❌ Grano demasiado fino (se mide como variante) |
| R4 | `std::sort` en `classify` | — | Necesita todas las distancias | ❌ Ya va dentro de R1/R2 |
| R5 | Evaluación final del test (`main.cc`) | Datos | **Necesita el mejor K** de R2 | ✅ Se acelera con R1 (bucles) o con un `taskloop` (tareas) |
| R6 | `loadDataset` | E/S | Disco | ❌ Poco tiempo, limitada por el disco |

## Paso 3: justificar la elección en 3 frases

> "Según el perfil de gprof de la Práctica 3 (§3 de esa memoria), casi todo el tiempo está en
> `euclidean` y la ordenación, llamadas desde `KNN::classify`, que a su vez cuelga de
> `classifyAndEvaluate`. Por eso paralelizamos **por encima de `classify`**: R1, porque hay cientos o miles
> de clasificaciones independientes de coste parecido, y R2, porque las 50 evaluaciones (K, fold) son
> trabajos grandes e independientes. Descartamos R3, porque cada iteración son 196 operaciones y el coste
> de sincronización superaría la ganancia (lo comprobamos experimentalmente en la Tarea 1)."

## ✅ Cómo saber si lo tienes bien

- [ ] Nombras **funciones y ficheros concretos**, no "el bucle principal".
- [ ] Cada región tiene su **tipo** (datos o tareas) y sus **dependencias**.
- [ ] Has visto que `labels.push_back` y `matches++` **impiden** paralelizar R1 tal cual.
- [ ] **No copias** el gprof entero: lo **citas** (lo permite el enunciado).
