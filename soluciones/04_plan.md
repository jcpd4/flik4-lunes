# 4. Plan de trabajo: cómo saber si vas a tiempo

Al terminar cada sesión, **tienes que poder ejecutar** esto y ver lo indicado:

| Al final de… | Comando | Lo que debe salir |
|---|---|---|
| **Sesión 1** | `make && cd build && OMP_NUM_THREADS=4 ./knn_omp_bucles 2000 10000 500 1 10 5` | Las mismas accuracies que la [referencia](README.md) y un tiempo de ajuste ~3–4× menor que `./knn_seq` |
| **Sesión 2** | `OMP_NUM_THREADS=4 ./knn_omp_tareas 2000 10000 500 1 10 5` | Lo mismo, y `scripts/bench.sh` arrancado |
| **Sesión 3** | `ls resultados/ graficas/` | `omp.csv`, `mpi_local.csv`, `sistema.txt`, `tablas.md` y los `.png` |
| **Casa** | Memoria | Las 7 cuestiones con datos, los esquemas y la comparación con MPI |

**Si vas con retraso**, este es el orden de prioridad (lo primero es lo que más puntúa):
1. Versión de bucles **correcta** + tabla de ámbitos de variables + carreras explicadas.
2. Medidas de escalado (tiempo, speed-up y eficiencia) de bucles.
3. Versión de tareas correcta.
4. `schedule` con 2 chunks.
5. Comparación con MPI.
6. Extras: `atomic`/`critical`, distancias y `grainsize`.

**Truco de tiempo:** la batería completa tarda. Para comprobar que todo funciona antes de lanzarla:
```bash
REPS=1 NCVS=500 NCV_FIJO=500 NTRAIN=3000 NTEST=200 ./scripts/bench.sh   # ~1 min
rm -rf resultados                                                       # y luego la de verdad
```
