# 7. Tarea 1: paralelismo de bucles (solución paso a paso con el código)

Cada cambio tiene: **el código antes y después**, **por qué** se hace, el comando para **🍎 Mac** y
**🐧 Linux**, y un **✅ Comprobación** con lo que tiene que salir. **No pases al siguiente cambio hasta que
la comprobación salga bien:** si algo se rompe, sabrás exactamente qué cambio ha sido.

> Las salidas que aparecen aquí son **reales**, ejecutadas en un MacBook Air M4 (10 núcleos).
> Hasta los errores de la sección *"Provoca tú las carreras"* se han provocado de verdad.

## Partimos de

- El paso 0 terminado: `prac3_knn/` sin tocar, MNIST en `build/` y el Makefile con `make ref`
  ([05](05_paso0.md)).
- La **referencia**, que deben dar **todas** tus versiones: `Best k: 4` y `Test accuracy: 0.948` con
  `2000 10000 500 1 10 5`.
- El bucle que vamos a paralelizar, la región **R1** de la [Tarea 0](06_tarea0.md),
  [`prac3_knn/knn.cc:167-181`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/knn.cc#L167-L181):
  ```cpp
  double KNN::classifyAndEvaluate(const std::vector<TSample> &test, std::vector<int> &labels) const
  {
      if (test.empty()) throw std::invalid_argument("Test set is empty");
      int matches = 0;
      for(int i=0;i<test.size();i++)
      {
          std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush;   // 🔴 1
          int label = this->classify(test[i]);
          labels.push_back(label);                             // 🔴 2
          if(label == test[i].label) matches++;                // 🔴 3
      }
      return matches / (double)test.size();
  }
  ```

**Resultado final de este apartado:**
[`omp/knn_omp.cc`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc) y
[`omp/main_bucles.cc`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_bucles.cc).

---

## Cambio 1: copiar `knn.cc` a `omp/knn_omp.cc`

| 🍎 Mac | 🐧 Linux |
|---|---|
| `cp prac3_knn/knn.cc omp/knn_omp.cc` | igual |

**Por qué un solo fichero para la secuencial y la paralela:** compilado **sin** `-fopenmp`, el compilador
**ignora** los `#pragma omp` y sale el programa secuencial; **con** `-fopenmp`, el paralelo. Así los dos
tienen **exactamente el mismo código** y el speed-up mide **solo** el paralelismo. Dilo en la memoria.

## Cambio 2: el `main` con reloj de pared y línea CSV

Copia el main secuencial de la P3:

| 🍎 Mac | 🐧 Linux |
|---|---|
| `cp prac3_knn/main_seq.cc omp/main_bucles.cc` | igual |

Y cambia tres cosas:

**a) Reloj de pared** (nunca `clock()`). Final en
[`omp/comun.h:21-27`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/comun.h#L21-L27):
```cpp
#ifdef _OPENMP                 // lo define el compilador solo cuando usas -fopenmp
#include <omp.h>
#endif

inline double reloj() {
#ifdef _OPENMP
    return omp_get_wtime();    // versión OpenMP
#else
    return elapsedTime();      // versión secuencial: steady_clock, también tiempo de pared
#endif
}
```
**Por qué el `#ifdef`:** en la secuencial no hay `omp.h` ni `libgomp`, así que `omp_get_wtime()` no
compilaría (fallaría el enlazado).

**b) Medir el mismo intervalo que en la P3** (después de cargar MNIST y hasta el final del test),
[`omp/main_bucles.cc:52-60`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/main_bucles.cc#L52-L60):
```cpp
double t0 = reloj();
int k = fineTuning(...);                     // ajuste
double t1 = reloj();
... knnFinal.classifyAndEvaluate(...);       // test
double t2 = reloj();
```

**c) Una línea CSV** al final, para el script de medidas: `CSV,version,hilos,schedule,nCV,...,t_total`.
El nombre de la versión entra por una macro (`-DVERSION_NAME='"bucles"'`).

**Makefile:** dos reglas con **el mismo código fuente**; solo cambia `-fopenmp`:
```make
OMP = -fopenmp
INC = -Iomp -I$(P3)
CV  = $(P3)/crossValidation.cc
COMUN = $(P3)/mnist.cc $(P3)/sample.cc

build/knn_seq: omp/main_bucles.cc omp/knn_omp.cc
	$(CXX) $(OPT)        $(INC) -DVERSION_NAME='"secuencial"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
build/knn_omp_bucles: omp/main_bucles.cc omp/knn_omp.cc
	$(CXX) $(OPT) $(OMP) $(INC) -DVERSION_NAME='"bucles"'     -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
```

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make build/knn_seq build/knn_omp_bucles` (usa `g++-16` solo) | igual (usa `g++`) |
| `cd build && ./knn_seq 2000 10000 500 1 10 5 \| tr '\r' '\n' \| grep -E "^Best\|^Test acc"` | igual |

✅ **Comprobación:** `Best k: 4` y `Test accuracy: 0.948` (todavía no hay nada paralelo; solo has
reorganizado el código).

## Cambio 3: quitar el `cout` de progreso

```diff
     for(int i=0;i<test.size();i++)
     {
-        std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush;
         int label = this->classify(test[i]);
```
**Por qué:**
- Con varios hilos, la salida sale **mezclada**.
- `cout` es un recurso compartido: los hilos **se esperan** unos a otros para escribir (**serialización**
  dentro del bucle paralelo).
- Como el fichero es el mismo, **se quita también en la secuencial**: la comparación sigue siendo justa.

✅ **Comprobación:** ya no necesitas el `tr '\r' '\n'`; `./knn_seq 2000 10000 500 1 10 5 | grep -E "^Best|^Test acc"`
sigue dando `4` y `0.948`.

## Cambio 4: `reserve` en `classify`

Final en [`omp/knn_omp.cc:119-122`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L119-L122):
```diff
 int KNN::classify(const TSample &test) const
 {
+    const int n = static_cast<int>(this->train.size());
     std::vector<KNNResult> results;
+    results.reserve(n);                       // reserva la memoria UNA vez
-    for(int i=0;i<this->train.size();i++)
+    for (int i = 0; i < n; i++)
         results.push_back(KNNResult(test, this->train[i]));
```
**Por qué:** es la lección de la Tarea 0 de la P3 (`vector` sin inicializar y `push_back`). Sin `reserve`,
`results` crece duplicándose ~15 veces por clasificación (pide memoria nueva y copia). Con muchos hilos,
todos piden memoria a la vez y el gestor de memoria tiene **contención**.

**¿No es este `push_back` también una carrera?** **No**, y es clave saber explicarlo: `results` es una
**variable local** de `classify`. Cada hilo que llama a `classify` tiene **su propia** `results` en su pila.
La carrera de verdad es la de `labels`, que es **una sola** para todos los hilos (cambio 5).

✅ **Comprobación:** sigue dando `4` y `0.948`.

## Cambio 5: `labels` con tamaño fijo

Final en [`omp/knn_omp.cc:138-139`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L138-L139)
y [`:159`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L159):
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
**Por qué:** `push_back` en un vector **compartido** hace dos cosas no atómicas: escribir en la posición
`size()` y aumentar `size()`. Si el vector está lleno, además **pide memoria nueva, copia y libera la
vieja**. Dos hilos haciendo eso a la vez corrompen la memoria. Con el tamaño fijo, la iteración `i` solo
toca `labels[i]`: **posiciones distintas, sin carrera y sin sincronizar**. Además, las etiquetas quedan **en
orden** (con `push_back` en paralelo quedarían desordenadas).

✅ **Comprobación:** sigue dando `4` y `0.948`.

## Cambio 6: comprobar `k` fuera del bucle

Final en [`omp/knn_omp.cc:135-136`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L135-L136):
```diff
     if (test.empty()) throw std::invalid_argument("Test set is empty");
+    if (k < 1 || static_cast<std::size_t>(k) > train.size())
+        throw std::invalid_argument("k must be between 1 and the training size");
```
**Por qué:** `classify` lanza una excepción si `k` no es válido. Una excepción **no puede salir de una
región paralela** de OpenMP: el programa abortaría sin mensaje claro. Comprobándolo antes, se lanza
**fuera** de la región.

## Cambio 7: la directiva

Final en [`omp/knn_omp.cc:151-152`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L151-L152):
```diff
+    #pragma omp parallel for schedule(runtime) reduction(+:matches)
     for (int i = 0; i < n; i++)
     {
         int label = this->classify(test[i]);
         labels[i] = label;
         if (label == test[i].label) matches++;
     }
```
| Cláusula | Qué hace |
|---|---|
| `parallel for` | Crea el equipo de hilos y les reparte las `n` iteraciones. Al final hay una **barrera implícita** (todos se esperan) |
| `reduction(+:matches)` | Cada hilo tiene **su copia** de `matches` (empieza en 0) y, al final, se suman todas a la original |
| `schedule(runtime)` | La política de reparto se lee de la variable `OMP_SCHEDULE`: **se experimenta sin recompilar** |

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make build/knn_seq build/knn_omp_bucles` | igual |
| `cd build` | igual |
| `for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./knn_omp_bucles 2000 10000 500 1 10 5 \| grep -E "^Best\|^Test acc\|^Hilos"; done` | igual |

✅ **Comprobación de corrección** (la más importante de la práctica). Para **cada** número de hilos:
```
Best k: 4 found in ... seconds
Test accuracy: 0.948 completed in ... seconds
Hilos: 4 | schedule: dynamic:1 | carga: ... s | TOTAL (sin carga): ... s
```
**Tiene que ser idéntico, no "casi"**: cada muestra se clasifica exactamente igual que en la secuencial y
`matches` es un entero, así que da igual el orden en que se sumen.

> 💡 Fíjate en `schedule: dynamic:1`: si **no** pones `OMP_SCHEDULE`, GCC usa `dynamic,1` para
> `schedule(runtime)`. Por eso en las medidas **siempre** se fija explícitamente (`OMP_SCHEDULE=static`).

✅ **Comprobación de rendimiento:**
```bash
./knn_seq 2000 10000 500 1 10 5 | grep TOTAL
OMP_NUM_THREADS=4 OMP_SCHEDULE=static ./knn_omp_bucles 2000 10000 500 1 10 5 | grep TOTAL
```
Con 4 hilos, el `TOTAL (sin carga)` debe ser **~3–3,5 veces menor** que el de `knn_seq`.

| Si sale… | Causa |
|---|---|
| El mismo tiempo con 1 y con 8 hilos, y `Hilos: 1` | Has compilado **sin** `-fopenmp` |
| Más lento con hilos que sin ellos | Paralelismo anidado (otra región paralela dentro), o un `critical` alrededor de todo el cuerpo |

---

## 🔬 Provoca tú las carreras (para entenderlas y para la memoria)

Esto es lo que pasa si te saltas los cambios 5 o 7. Está **ejecutado de verdad** en el M4 con 10 hilos.
Las dos versiones incorrectas se compilan con:

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make carreras && cd build` | igual |

(`build/knn_sin_reduction` y `build/knn_pushback`; el código de la segunda está en
[`omp/demo_pushback.cc`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/demo_pushback.cc).)

### A) Sin `reduction` (`matches++` desprotegido)

Quita `reduction(+:matches)` del pragma (en el repo, `-DSYNC=3` → `knn_sin_reduction`) y ejecuta varias veces con un `nTrain`
pequeño, para que cada clasificación sea rápida y los hilos choquen más a menudo al sumar:
```bash
for i in 1 2 3 4 5; do OMP_NUM_THREADS=10 ./knn_sin_reduction 500 50 10000 1 3 5 | grep "^Test acc"; done
```
Resultado real:
```
Test accuracy: 0.6389        ← distinto en cada ejecución…
Test accuracy: 0.6459
Test accuracy: 0.6435
Test accuracy: 0.6455
Test accuracy: 0.6396
(versión correcta, siempre: Test accuracy: 0.6558)   ← …y siempre MENOR que el correcto
```
**Por qué siempre menor:** cuando dos hilos leen el mismo valor de `matches` a la vez, los dos escriben
`valor+1` y **se pierde un acierto**. Nunca se ganan aciertos de más.

⚠️ Con los parámetros normales (`2000 10000 500`) **puede salir bien por casualidad**: cada clasificación
tarda milisegundos y los choques son rarísimos. **Que salga bien una vez no demuestra que no haya carrera.**

### B) Dejando el `push_back`

Añade solo el pragma al bucle **original**, sin el cambio 5 (`knn_pushback`):
```bash
for i in 1 2 3 4; do OMP_NUM_THREADS=10 ./knn_pushback 2000 10000 500 1 10 5; echo "exit=$?"; done
```
Resultado real en el Mac: **el programa se rompe las 4 veces**:
```
Trace/BPT trap: 5      exit=133
Trace/BPT trap: 5      exit=133
Abort trap: 6          exit=134
Abort trap: 6          exit=134
```
🐧 En Linux, el mismo fallo suele aparecer como `Segmentation fault (core dumped)`,
`double free or corruption` o `free(): invalid pointer`. Si alguna vez no se rompe, las etiquetas quedan
desordenadas igualmente.

**Frase para la memoria:**
> "Comprobamos experimentalmente las dos carreras. Sin `reduction`, la accuracy de test variaba en cada
> ejecución y siempre por debajo del valor correcto (0,6389–0,6459 frente a 0,6558, con 10 hilos), porque
> se perdían incrementos concurrentes de `matches`. Manteniendo el `push_back` sobre `labels`, el programa
> abortaba (`Abort trap`), porque varios hilos realojaban el vector a la vez."

---

## Cambio 8: la tabla de variables (va a la memoria)

Señaladas sobre el código final,
[`omp/knn_omp.cc:132-174`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L132-L174):
```cpp
double KNN::classifyAndEvaluate(const std::vector<TSample> &test,   // test      → SHARED, solo lectura
                                std::vector<int> &labels) const     // labels    → SHARED, posiciones disjuntas
{                                                                   // this->train, this->k → SHARED, solo lectura
    const int n = static_cast<int>(test.size());                    // n         → SHARED, solo lectura
    labels.assign(n, -1);
    int matches = 0;                                                // matches   → REDUCTION(+)
    #pragma omp parallel for schedule(runtime) reduction(+:matches)
    for (int i = 0; i < n; i++)                                     // i         → PRIVATE (variable del for)
    {
        int label = this->classify(test[i]);                        // label     → PRIVATE (declarada dentro)
        labels[i] = label;                                          //   (results, dentro de classify → PRIVATE: local)
        if (label == test[i].label) matches++;
    }
    return matches / (double)n;
}
```

| Variable | Ámbito | Justificación |
|---|---|---|
| `this->train`, `this->k`, `test` | shared, solo lectura | Nadie escribe → sin carrera, y **una sola copia** en memoria |
| `labels` | shared, escritura en posiciones disjuntas | `labels[i]` solo lo escribe la iteración `i` |
| `matches` | reduction(+) | Acumulador |
| `n` | shared, solo lectura | Constante |
| `i` | private | Variable del `for` paralelo (OpenMP la hace privada siempre) |
| `label` | private | Declarada dentro del bucle |
| `results` (en `classify`) | private | Local de la función → en la pila de cada hilo |

**No hace falta escribir `shared(...)` ni `private(...)`** porque los valores por defecto ya son los
correctos. Si quieres dejarlo explícito (queda muy bien en la memoria), usa `default(none)`: obliga a
declarar **todas** las variables y el compilador te avisa si te olvidas de alguna.

---

## Cambio 9: variantes para los experimentos (extra)

En el mismo fichero, con macros, para no duplicar código.
[`omp/knn_omp.cc:148-172`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L148-L172):
```cpp
#if defined(PAR_DISTANCIAS)
    /* sin pragma aquí: el paralelismo está en el bucle interior de classify */
#elif SYNC == 0
    #pragma omp parallel for schedule(runtime) reduction(+:matches)
#else
    #pragma omp parallel for schedule(runtime)
#endif
    for (int i = 0; i < n; i++) {
        int label = this->classify(test[i]);
        labels[i] = label;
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
    }
```
Y en `classify`, con `PAR_DISTANCIAS`, un `parallel for` sobre el bucle de distancias
([`omp/knn_omp.cc:110-118`](https://github.com/jcpd4/flik4-lunes/blob/main/omp/knn_omp.cc#L110-L118)):
```cpp
#ifdef PAR_DISTANCIAS
    std::vector<KNNResult> results(n);           // tamaño fijo (no push_back concurrente)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        results[i] = KNNResult(test, this->train[i]);
#else
    ...
```

| 🍎 Mac | 🐧 Linux |
|---|---|
| `make variantes` | igual |
| `cd build && for v in knn_omp_bucles_atomic knn_omp_bucles_critical knn_omp_distancias; do OMP_NUM_THREADS=8 ./$v 2000 10000 500 1 10 5 \| grep -E "^Best\|^Test acc"; done` | igual |

✅ **Comprobación:** **las tres** dan `Best k: 4` y `Test accuracy: 0.948`. **Las tres son correctas**; lo
que cambia es el **coste** (se mide en [09](09_tarea3_medir.md)).

## Cambio 10: experimentos de `schedule`

| 🍎 Mac | 🐧 Linux |
|---|---|
| `for s in static static,1 static,16 dynamic,1 dynamic,16 guided,1 guided,16; do echo -n "$s: "; OMP_NUM_THREADS=10 OMP_SCHEDULE=$s ./knn_omp_bucles 4000 20000 1000 1 10 5 \| grep -o "TOTAL.*"; done` | igual, con `OMP_NUM_THREADS=` el nº de núcleos del PC |

✅ **Comprobación:** cada línea muestra el schedule que has pedido (lo confirma la línea `Hilos: … |
schedule: …` del programa). Las medidas con repeticiones las hace `bench.sh` (parte `schedule`), y los
resultados y su explicación están en [09](09_tarea3_medir.md).

---

## `collapse` y bucle anidado: la respuesta

- **`collapse` no es aplicable** al par muestras/distancias: exige bucles **perfectamente anidados** (nada
  entre un `for` y el siguiente). Aquí hay mucho en medio: `classify` hace el bucle de distancias, luego
  `std::sort`, `histogram` y `maxVotesLabel`. Además, el bucle interior rellena un vector que después **se
  ordena entero** (dependencia).
- **Anidado (distancias):** es correcto (la variante `distancias` da `0.948`), pero se abre y cierra una
  región paralela **por cada muestra**, para repartir trabajos de ~200 operaciones. Se mide en
  [09](09_tarea3_medir.md).
- `collapse(2)` **sí** encajaría en (K, fold), si se reescribe `fineTuning` con los dos bucles seguidos;
  ese nivel lo usamos en la versión de tareas.

## ❌ Resumen de errores típicos

| Error | Síntoma (comprobado) |
|---|---|
| Olvidar `reduction` | Accuracy de test **distinta en cada ejecución** y **menor** que la correcta (0,64 frente a 0,6558) |
| Dejar `push_back` | `Abort trap: 6` / `Trace/BPT trap: 5` (Mac), `Segmentation fault` o `double free` (Linux) |
| `critical` alrededor de todo el cuerpo | Correcto pero **sin speed-up** (serializas todo el trabajo) |
| Compilar sin `-fopenmp` | Correcto, pero `Hilos: 1` y el mismo tiempo con cualquier `OMP_NUM_THREADS` |
| No fijar `OMP_SCHEDULE` | Usa `dynamic,1` (en GCC) sin que lo sepas |
| `clock()` para medir | El tiempo "sube" al añadir hilos |

**Siguiente:** [8. Tarea 2](08_tarea2_tareas.md).
