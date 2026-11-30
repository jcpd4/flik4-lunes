# 6. Tarea 0: regiones candidatas (solución con el código)

## Partimos de

El código **sin tocar** de [`prac3_knn/`](https://github.com/jcpd4/flik4-lunes/tree/main/prac3_knn), el gprof
de la P3 y el mapa del [apartado 3](03_mapa.md).

**Qué hay que entregar:** una tabla breve con las regiones candidatas, sus dependencias y por qué las elegís,
**citando** el gprof de la P3 (sin copiarlo). Abajo, primero el **código** de cada región (para entenderlo) y
al final la **tabla** (lo que va a la memoria).

**Cómo leer los comentarios del código:**
- 🟢 se puede hacer en paralelo sin problema
- 🔴 **condición de carrera** si se paraleliza tal cual (hay que cambiarlo)
- 🟡 dependencia: tiene que esperar a algo
- 📖 compartido, pero **solo se lee** (no hay problema)

---

## Paso 1: anotar los parámetros del tamaño del problema

Están en una sola línea de [`main.cc:109`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/main.cc#L109):

```cpp
int k = fineTuning(1, 10,                                   // ← K de 1 a 10
                   std::vector<TSample>(train.begin(),
                       train.begin() + std::min<std::size_t>(train.size(), 20000)),   // ← nCV = 20 000
                   5);                                      // ← folds = 5
...
KNN knn(train, k);                                          // ← nTrain = 60 000 (todo el train)
double accuracy = knn.classifyAndEvaluate(test, labels);    // ← nTest = 10 000 (todo el test)
```

| Parámetro | Original (`main.cc`) | Medidas de la P3 y P4 | Efecto en el coste |
|---|---|---|---|
| `nCV` (muestras de validación cruzada) | 20 000 | 2 000 / 4 000 / 8 000 | **Cuadrático**: 8·nCV² distancias |
| `nTrain` (train de la evaluación final) | 60 000 | 20 000 | Lineal (× nTest) |
| `nTest` | 10 000 | 1 000 | Lineal (× nTrain) |
| `folds` | 5 | 5 | Número de evaluaciones por K |
| K | 1..10 | 1..10 | 10 valores; **no** cambia el coste por evaluación |
| Dimensión | 14×14 = 196 | 196 | Coste de cada distancia |

---

## Paso 2: las regiones, una a una, con su código

### R1. Bucle de muestras en `classifyAndEvaluate` ✅ (versión 1: bucles)

[`knn.cc:167-181`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/knn.cc#L167-L181):
```cpp
double KNN::classifyAndEvaluate(const std::vector<TSample> &test, std::vector<int> &labels) const
{
    int matches = 0;                                       // compartida si se paraleliza
    for(int i=0;i<test.size();i++)                         // 🟢 cada i es una muestra distinta
    {
        std::cout<<i<<"/"<<test.size()<<"\r"<<std::flush; // 🔴 todos escriben en la consola a la vez
        int label = this->classify(test[i]);               // 🟢 solo LEE test[i] y el train 📖
        labels.push_back(label);                           // 🔴 push_back concurrente: corrompe el vector
        if(label == test[i].label) matches++;              // 🔴 leer-sumar-escribir: se pierden sumas
    }
    return matches / (double)test.size();
}
```
**Lo que hay que ver aquí:**
- El trabajo de verdad (`classify`) es **independiente** para cada `i`: lee la muestra `i` y el train, y no
  toca nada de las otras muestras.
- Lo que **impide** paralelizarlo tal cual son las **3 líneas 🔴**, que son *accesorias* al cálculo. Se
  arreglan sin cambiar el algoritmo (Tarea 1).

**Por qué `matches++` es una carrera**, a cámara lenta, con 2 hilos y `matches = 5`:
```
Hilo A: lee matches  → 5
Hilo B: lee matches  → 5        (A todavía no ha escrito)
Hilo A: escribe 5+1  → 6
Hilo B: escribe 5+1  → 6        ← ¡debería ser 7! Se ha perdido un acierto
```

### R2. Bucles de K y de folds ✅ (versión 2: tareas)

Están repartidos en dos ficheros. El bucle de K está en
[`main.cc:40-53`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/main.cc#L40-L53):
```cpp
for(int k = minK; k <= maxK; k++)                          // 🟢 cada K es independiente…
{
    double accuracy = crossValidation.validate(k);         // …(llama al bucle de folds)
    if(accuracy > bestAccuracy)                            // 🟡 elegir el mejor necesita TODOS los K
    {                                                      //    (y '>' estricto: en un empate gana el K menor)
        bestAccuracy = accuracy;
        bestK = k;
    }
}
```
Y el bucle de folds, en
[`crossValidation.cc:24-43`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/crossValidation.cc#L24-L43):
```cpp
double CrossValidation::validate(unsigned int k) const
{
    double accuracy = 0.0;
    for(int fold=0;fold<this->folds;fold++)                // 🟢 cada fold es independiente
    {
        std::vector<TSample> train, test;                  // locales: privadas de cada (K, fold)
        this->splitDataset(train, test, fold);             // 🟡 la evaluación necesita su split
        KNN knn(train, k);                                 // copia el train (memoria)
        std::vector<int> labels;
        double acc = knn.classifyAndEvaluate(test, labels);// ← R1 está aquí dentro
        accuracy += acc;                                   // 🔴 si se paraleliza: acumulador compartido
    }
    return accuracy /= this->folds;                        // 🟡 la media necesita los 5 folds
}
```
**Lo que hay que ver aquí:**
- Son **dos bucles anidados** (10 × 5) cuyas 50 iteraciones (K, fold) **no dependen entre sí**: son tareas.
- Las 🟡 son las **dependencias reales**: la media por K y el mejor K. Se resuelven **esperando**
  (`taskwait`) y haciendo esas cuentas después.
- 🔴 `accuracy += acc` es un `double`: si lo sumaras desde varios hilos en distinto orden, además de la
  carrera, **el resultado podría cambiar en el último decimal** (la suma en coma flotante no es asociativa).
  Por eso en la Tarea 2 se guarda cada resultado en su casilla y se suma **en orden**.
- `splitDataset` se ejecuta **50 veces**, aunque solo hay **5 particiones distintas**: una mejora que se
  puede aprovechar.

### R3. Bucle de distancias en `classify` ❌ (demasiado fino)

[`knn.cc:144-157`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/knn.cc#L144-L157):
```cpp
int KNN::classify(const TSample &test) const
{
    std::vector<KNNResult> results;                        // local → privada si R1 es paralelo
    for(int i=0;i<this->train.size();i++)                  // 🟢 independiente…
    {
        results.push_back(KNNResult(test, this->train[i]));// …pero cada iteración es 1 distancia
    }                                                      //    = 196 restas + 196 multiplicaciones
    std::sort(results.begin(), results.end());             // 🟡 necesita TODAS las distancias
    return maxVotesLabel(histogram(results, this->k));     // 🟡 necesita el sort
}
```
**Por qué no:** es correcto paralelizarlo, pero cada iteración es **diminuta** (~200 operaciones). Para
repartirlo habría que crear y sincronizar el equipo de hilos **en cada clasificación** (miles de veces), y
eso cuesta más que el trabajo. Además, el `sort` y la votación quedarían secuenciales en cada llamada.
**Compara** con R1: allí cada iteración es una clasificación **entera** (~16 000 distancias + un sort).

### R4. `std::sort` dentro de `classify` ❌

Es la línea `std::sort(results.begin(), results.end());` de arriba. Hay versiones paralelas de `sort`, pero
**ya está dentro** de un trabajo que se ejecuta en paralelo (R1 o R2). Paralelizarlo otra vez sería
**paralelismo anidado** (más hilos que núcleos).

### R5. Evaluación final del test ✅ (se acelera con R1)

[`main.cc:113-116`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/main.cc#L113-L116):
```cpp
int k = fineTuning(...);                                   // ← termina el ajuste
...
KNN knn(train, k);                                         // 🟡 necesita el MEJOR K
double accuracy = knn.classifyAndEvaluate(test, labels);   // 🟢 dentro, el mismo bucle de R1
```
**Lo que hay que ver aquí:** depende del resultado de R2 (el mejor K), así que va **después**. Pero por
dentro es otra llamada a `classifyAndEvaluate`, de modo que **la versión de bucles la acelera gratis**. En
la versión de tareas se reparte con un `taskloop`.

### R6. Carga de MNIST ❌

[`main.cc:66`](https://github.com/jcpd4/flik4-lunes/blob/main/prac3_knn/main.cc#L66) → `loadMnist`:
lee ficheros del disco. Tarda ~0,1 s (frente a segundos o minutos del resto) y está limitada por el disco,
no por la CPU. **No compensa.**

---

## Paso 3: la tabla (esto es lo que va a la memoria)

| # | Región (fichero:línea) | Tipo | Dependencias | Decisión |
|---|---|---|---|---|
| R1 | Bucle de muestras en `KNN::classifyAndEvaluate` (`knn.cc:167`) | Datos | Entre iteraciones, ninguna. Comparten `matches` (acumulador) y `labels` (`push_back`), que hay que cambiar | ✅ **Versión 1** |
| R2 | Bucles `k` (`main.cc:40`) y `fold` (`crossValidation.cc:28`) | Tareas | (K, f) independientes; cada una necesita el split de su fold; la media por K y el mejor K son reducciones | ✅ **Versión 2** |
| R3 | Bucle de distancias en `KNN::classify` (`knn.cc:144`) | Datos (fino) | `results` se rellena y luego se ordena completo | ❌ Grano demasiado fino (se mide como variante) |
| R4 | `std::sort` en `classify` (`knn.cc:154`) | — | Necesita todas las distancias | ❌ Ya va dentro de R1/R2 |
| R5 | Evaluación final del test (`main.cc:115`) | Datos | **Necesita el mejor K** de R2 | ✅ Se acelera con R1 (bucles) o con un `taskloop` (tareas) |
| R6 | `loadDataset` (`main.cc:66`) | E/S | Disco | ❌ Poco tiempo, limitada por el disco |

## Paso 4: justificar la elección en 3 frases

> "Según el perfil de gprof de la Práctica 3 (§3 de esa memoria), casi todo el tiempo está en
> `euclidean` y la ordenación, llamadas desde `KNN::classify`, que a su vez cuelga de
> `classifyAndEvaluate`. Por eso paralelizamos **por encima de `classify`**: R1, porque hay cientos o miles
> de clasificaciones independientes de coste parecido, y R2, porque las 50 evaluaciones (K, fold) son
> trabajos grandes e independientes. Descartamos R3, porque cada iteración son 196 operaciones y el coste
> de sincronización superaría la ganancia (lo comprobamos experimentalmente en la Tarea 1)."

## ✅ Cómo saber si lo tienes bien

- [ ] Nombras **funciones y ficheros concretos** (mejor con la línea), no "el bucle principal".
- [ ] Cada región tiene su **tipo** (datos o tareas) y sus **dependencias**.
- [ ] Has encontrado las **3 líneas 🔴 de R1** (`cout`, `push_back` y `matches++`) y sabes explicar por qué cada una es un problema.
- [ ] Has visto que en R2 la media y el mejor K son **dependencias**, no algo paralelizable.
- [ ] **No copias** el gprof entero: lo **citas** (lo permite el enunciado).

**Siguiente:** [7. Tarea 1](07_tarea1_bucles.md), donde se arreglan las 3 líneas 🔴 de R1.
