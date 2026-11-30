# Soluciones paso a paso

Un fichero por apartado del índice de la [guía](../README.md). La idea es que **lo hagas tú primero** y
luego compares:

- Los apartados **1–4** son de comprensión: preguntas con la respuesta escondida (pulsa *"Ver solución"*).
- Los apartados **5–10** son prácticos: **"partimos de esto → cambio 1 → cambio 2 → …"**, con el código de
  cada cambio y **cómo comprobar** que lo llevas bien (comando + salida que te tiene que salir).
- El **11** son las respuestas modelo de las cuestiones de la memoria, con números medidos.
- El **12** es la lista de comprobación final y el **13**, un autoexamen para la defensa.

| # | Apartado | Solución |
|---|---|---|
| 1 | La idea en 1 minuto | [01_idea.md](01_idea.md) |
| 2 | OpenMP para entenderlo | [02_openmp.md](02_openmp.md) |
| 3 | Mapa del código kNN | [03_mapa.md](03_mapa.md) |
| 4 | Plan de trabajo | [04_plan.md](04_plan.md) |
| 5 | Paso 0: preparar el proyecto | [05_paso0.md](05_paso0.md) |
| 6 | Tarea 0: regiones candidatas | [06_tarea0.md](06_tarea0.md) |
| 7 | Tarea 1: bucles | [07_tarea1_bucles.md](07_tarea1_bucles.md) |
| 8 | Tarea 2: tareas | [08_tarea2_tareas.md](08_tarea2_tareas.md) |
| 9 | Tarea 3: medir | [09_tarea3_medir.md](09_tarea3_medir.md) |
| 10 | Tarea 4: MPI vs OpenMP | [10_tarea4_mpi.md](10_tarea4_mpi.md) |
| 11 | Cuestiones de la memoria | [11_cuestiones.md](11_cuestiones.md) |
| 12 | Checklist | [12_checklist.md](12_checklist.md) |
| 13 | Defensa | [13_defensa.md](13_defensa.md) |

**Valor de referencia para comprobar la corrección** (lo usan varios apartados):

```bash
cd build && ./knn_seq 2000 10000 500 1 10 5
```
```
K: 1 Accuracy: 91.15%
K: 2 Accuracy: 90.25%
K: 3 Accuracy: 90.9%
K: 4 Accuracy: 91.6%      ← el mejor
K: 5 Accuracy: 90.8%
K: 6 Accuracy: 90.55%
K: 7 Accuracy: 89.75%
K: 8 Accuracy: 89.55%
K: 9 Accuracy: 89.35%
K: 10 Accuracy: 88.9%
Best k: 4 ...
Test accuracy: 0.948 ...
```
**Todas** tus versiones, con cualquier número de hilos, tienen que dar exactamente esto.
