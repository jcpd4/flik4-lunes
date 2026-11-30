# 1. La idea en 1 minuto: compruébalo

Intenta responder cada pregunta antes de abrir la solución.

**1. ¿Qué programa se paraleliza y de dónde sale?**
<details><summary>Ver solución</summary>

El **clasificador kNN** de la Práctica 3 (dígitos MNIST): busca el mejor K con validación cruzada
(10 valores de K × 5 folds) y luego evalúa el test. Se parte del **código secuencial del profesorado**,
**no** de la versión MPI (lo prohíbe el enunciado: *"No partáis del código MPI"*), para que MPI y OpenMP
salgan de la misma referencia y la comparación sea rigurosa.
</details>

**2. ¿Cuántas versiones OpenMP hay que entregar y en qué se diferencian?**
<details><summary>Ver solución</summary>

**Dos**, que explotan **niveles distintos** de paralelismo:
1. **Bucles** (Tarea 1): reparte las **muestras a clasificar** (`parallel for`). Grano fino-medio, miles de iteraciones.
2. **Tareas** (Tarea 2): reparte las **evaluaciones (K, fold)** (`task`/`taskloop`). Grano grueso, 50 trabajos.
</details>

**3. ¿Qué se entrega?**
<details><summary>Ver solución</summary>

Una **memoria única** estructurada por tareas (diseño, fragmentos de código, justificaciones, medidas,
gráficas y comparación con MPI), el **código de las dos versiones** y un **Makefile con instrucciones**
(dependencias, parámetros, nº de hilos y cómo reproducir los experimentos) que funcione en **Linux**.
Por UACloud, hasta el **27 de diciembre**.
</details>

**4. ¿Qué es lo que más se valora, según el enunciado?**
<details><summary>Ver solución</summary>

Que **cada decisión esté justificada**: por qué ese nivel de paralelismo, por qué cada variable es
`shared`/`private`, qué carreras había y cómo se evitan, por qué esa sincronización y no otra, y que las
conclusiones salgan de **medidas** (no de suposiciones), con la **corrección comprobada** (mismo K y
misma accuracy).
</details>
