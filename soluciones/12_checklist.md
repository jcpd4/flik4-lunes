# 12. Checklist: dónde está resuelto cada punto

Marca cada punto **en tu entrega** y compara con dónde lo resuelve este repo.

| ✔ | Requisito del enunciado | Dónde está en este repo |
|---|---|---|
| ☐ | Dos versiones OpenMP **derivadas del secuencial** | `omp/knn_omp.cc` (bucles) y `omp/main_tareas.cc` (tareas), los dos a partir de `prac3_knn/knn.cc` y `main_seq.cc` |
| ☐ | Compilación con `-fopenmp` en el sistema de construcción | `Makefile` |
| ☐ | **Hola mundo** OpenMP y cambiar el nº de hilos | [05](05_paso0.md), paso 4 |
| ☐ | Tabla de **regiones candidatas** citando gprof | [06](06_tarea0.md) |
| ☐ | Justificar el **nivel** paralelizado | [06](06_tarea0.md) y [07](07_tarea1_bucles.md) |
| ☐ | Variables **shared/private/firstprivate** | [07](07_tarea1_bucles.md), cambio 8; [08](08_tarea2_tareas.md), cambio 4 |
| ☐ | **Carreras** identificadas y evitadas | [07](07_tarea1_bucles.md), cambios 3, 5 y 7 |
| ☐ | `reduction`/`atomic`/`critical` justificados | [07](07_tarea1_bucles.md), cambio 9 + medidas en [09](09_tarea3_medir.md) |
| ☐ | `static`/`dynamic`/`guided` con **más de un chunk** | `bench.sh` (parte `schedule`) + [09](09_tarea3_medir.md) |
| ☐ | Bucle exterior vs anidado y **`collapse`** | [07](07_tarea1_bucles.md), último apartado + variante `distancias` |
| ☐ | Segunda estrategia con **`task`/`taskloop`** | `omp/main_tareas.cc` |
| ☐ | **`depend`** y **`taskwait`/`taskgroup`** | [08](08_tarea2_tareas.md), cambios 4 y 7 |
| ☐ | Evitar el **paralelismo anidado** inadvertido | [08](08_tarea2_tareas.md), cambio 6 |
| ☐ | **Granularidad** y equilibrio de las tareas | [08](08_tarea2_tareas.md), tabla final + `grain` en [09](09_tarea3_medir.md) |
| ☐ | `omp_get_wtime()` e **intervalo medido** explicado | `omp/comun.h` y [09](09_tarea3_medir.md) |
| ☐ | Secuencial **con las mismas optimizaciones** | `knn_seq` = el mismo fichero sin `-fopenmp` |
| ☐ | **Varias repeticiones** y la **variabilidad** | `REPS` en `bench.sh`; mediana y *var* en `tablas.md` |
| ☐ | De **1 hilo** a los **núcleos físicos** (y lógicos) | `bench.sh` los detecta solo |
| ☐ | OpenCV / **paralelismo interno** de las bibliotecas | [05](05_paso0.md), paso 6 |
| ☐ | **Afinidad** constante | `OMP_PROC_BIND=close OMP_PLACES=cores` en `bench.sh` |
| ☐ | Tablas y gráficas de **tiempo, speed-up y eficiencia** (ambas, varias tallas) | `scripts/graficas.py` → `graficas/t3_*.png` |
| ☐ | **Corrección** comprobada (mismo K y métricas) | [README de soluciones](README.md) + [07](07_tarea1_bucles.md)/[08](08_tarea2_tareas.md) |
| ☐ | Comparación con **MPI** en condiciones equivalentes | `bench.sh` (parte `mpi`) + [10](10_tarea4_mpi.md) |
| ☐ | Diferencias de **entorno** dichas | [10](10_tarea4_mpi.md) |
| ☐ | **Esquemas** de ejecución de las dos versiones | [10](10_tarea4_mpi.md) |
| ☐ | Las **7 cuestiones** con código o datos | [11](11_cuestiones.md) |
| ☐ | **Características del equipo** | `resultados/sistema.txt` |
| ☐ | Makefile + **instrucciones de reproducción** en Linux | `Makefile` + README principal |
| ☐ | **Fuentes y originalidad** (qué es del profesorado y qué es vuestro) | En la memoria: `prac3_knn/` es del profesorado (+ `main_seq.cc` y `knn_mpi.cc` vuestros de la P3); `omp/`, `scripts/` y el Makefile son vuestros. Si habéis usado herramientas de IA, decidlo |

**Prueba final antes de entregar** (en un PC del aula, desde cero):
```bash
git clone <vuestro repo> p4 && cd p4
make datos && make && make variantes
cd build && ./knn_seq 2000 10000 500 1 10 5 && OMP_NUM_THREADS=4 ./knn_omp_bucles 2000 10000 500 1 10 5 && OMP_NUM_THREADS=4 ./knn_omp_tareas 2000 10000 500 1 10 5
```
Si las tres dan `Best k: 4` y `Test accuracy: 0.948`, **el código está listo para entregar**.
