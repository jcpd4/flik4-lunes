# 2. OpenMP para entenderlo: compruébalo

**1. Diferencia fundamental entre MPI y OpenMP.**
<details><summary>Ver solución</summary>

MPI: **procesos** con memoria **separada** que se comunican con **mensajes**. Sirve para varios ordenadores.
OpenMP: **hilos** de un mismo proceso que **comparten memoria**; no hay mensajes, pero hay que evitar
**condiciones de carrera**. Sirve para un solo ordenador.
</details>

**2. ¿Qué es una condición de carrera? Pon un ejemplo de este código.**
<details><summary>Ver solución</summary>

Dos hilos acceden a la **misma variable** a la vez y al menos uno **escribe**, así que el resultado
depende del orden. Ejemplo: `matches++` en `classifyAndEvaluate`. Es *leer–sumar–escribir*: si dos hilos
leen el mismo valor, uno de los incrementos se pierde. Otro ejemplo: `labels.push_back(label)`, porque dos
`push_back` simultáneos pueden realojar el vector a la vez y corromper la memoria.
</details>

**3. ¿Qué ámbito tiene, por defecto, una variable declarada *dentro* de un `parallel for`? ¿Y una declarada antes?**
<details><summary>Ver solución</summary>

Dentro: **privada** (cada hilo tiene la suya). Antes de la región: **compartida** (`shared`), salvo la
variable del bucle `for` paralelo, que siempre es privada. En una `task`, las variables locales que no
son compartidas en la región que la rodea son **`firstprivate`** por defecto.
</details>

**4. `private` vs `firstprivate`.**
<details><summary>Ver solución</summary>

Las dos dan una copia por hilo/tarea. `private` la deja **sin inicializar**; `firstprivate` la
**inicializa con el valor que tenía antes**. En las tareas `firstprivate(f, k)` es imprescindible: la
tarea se puede ejecutar **más tarde**, cuando el bucle que la creó ya ha cambiado `f` y `k`.
</details>

**5. Ordena de más barato a más caro: `critical`, `reduction`, `atomic`. ¿Por qué?**
<details><summary>Ver solución</summary>

`reduction` < `atomic` < `critical`.
- `reduction`: cada hilo acumula en su copia privada y se combina **una vez** al final.
- `atomic`: una instrucción atómica del procesador **en cada** actualización.
- `critical`: un **candado**; los hilos esperan en cola para entrar.
</details>

**6. ¿Por qué no se puede medir el tiempo paralelo con `clock()`?**
<details><summary>Ver solución</summary>

`clock()` mide **tiempo de CPU del proceso**, que es la **suma de todos los hilos**: con 8 hilos
trabajando 1 s marcaría ~8 s. Hace falta **tiempo de pared** (`omp_get_wtime()` o `steady_clock`).
</details>

**7. ¿Qué hace `#pragma omp parallel` + `#pragma omp single`?**
<details><summary>Ver solución</summary>

`parallel` crea el equipo de hilos. `single` hace que **solo uno** ejecute el bloque, por ejemplo para
**crear las tareas**, mientras los demás esperan en la barrera final de `single` **ejecutando las tareas**
que se van creando. Es el patrón estándar para usar `task`.
</details>

**8. En macOS, `g++ -fopenmp` da error. ¿Por qué y qué haces?**
<details><summary>Ver solución</summary>

En Mac, `g++` es en realidad **clang de Apple**, que no trae OpenMP. Se usa el GCC de Homebrew:
`g++-16` (el Makefile del repo lo elige solo en Mac). En Linux, `g++` normal.
</details>
