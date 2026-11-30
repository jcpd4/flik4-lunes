#!/usr/bin/env bash
# Practica 4 - Bateria de medidas (Tareas 1, 3 y 4).
#
#   ./scripts/bench.sh                 todo con los valores por defecto
#   REPS=3 NCVS="2000 4000" ./scripts/bench.sh
#   PARTES="escalado schedule" ./scripts/bench.sh     (solo algunas partes)
#
# Partes:
#   escalado  secuencial + bucles + tareas, para cada talla y nº de hilos  (Tarea 3)
#   schedule  bucles con static/dynamic/guided y varios chunks               (Tarea 1)
#   sync      reduction vs atomic vs critical, y bucle de distancias         (Tarea 1, extra)
#   grain     grainsize del taskloop final de la version de tareas           (Tarea 2, extra)
#   mpi       knn_mpi (Practica 3) en ESTE ordenador con los mismos datos    (Tarea 4)
#
# Salida: resultados/omp.csv (una fila por ejecucion), resultados/bench.log y
#         resultados/sistema.txt (caracteristicas del equipo).
set -uo pipefail
RAIZ="$(cd -- "$(dirname -- "$0")/.." && pwd)"
RES="$RAIZ/resultados"; mkdir -p "$RES"
CSV="$RES/omp.csv"; LOG="$RES/bench.log"

# ---- Nucleos fisicos y logicos ----
if [ "$(uname)" = Darwin ]; then
    FIS=$(sysctl -n hw.physicalcpu); LOG_CPUS=$(sysctl -n hw.logicalcpu)
else
    FIS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l); LOG_CPUS=$(nproc)
fi
[ "${FIS:-0}" -gt 0 ] || FIS=$LOG_CPUS
if [ -z "${HILOS:-}" ]; then
    HILOS="1"; for t in 2 4 6 8 12 16 24 32 48 64; do [ "$t" -le "$FIS" ] && HILOS="$HILOS $t"; done
    case " $HILOS " in *" $FIS "*) ;; *) HILOS="$HILOS $FIS";; esac
    [ "$LOG_CPUS" -gt "$FIS" ] && HILOS="$HILOS $LOG_CPUS"      # hyperthreading
fi

# ---- Parametros (los mismos que en la Practica 3) ----
NCVS=${NCVS:-"2000 4000 8000"}; NTRAIN=${NTRAIN:-20000}; NTEST=${NTEST:-1000}
MINK=${MINK:-1}; MAXK=${MAXK:-10}; FOLDS=${FOLDS:-5}
REPS=${REPS:-5}
PARTES=${PARTES:-"escalado schedule sync grain mpi"}
NCV_FIJO=${NCV_FIJO:-4000}                                     # talla para schedule/sync/grain
SCHEDS=${SCHEDS:-"static static,1 static,16 dynamic,1 dynamic,16 guided,1 guided,16"}

# Afinidad constante entre experimentos
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

cd "$RAIZ" && make -s all variantes >/dev/null || { echo "Fallo al compilar"; exit 1; }
[ -s build/train/train-images-idx3-ubyte ] || ./scripts/get_dataset.sh

# ---- Informacion del sistema (para la memoria) ----
{
    echo "Fecha: $(date)"; echo "Host: $(hostname)"; uname -a
    echo "Nucleos fisicos: $FIS | logicos: $LOG_CPUS | hilos a probar: $HILOS"
    echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    if [ "$(uname)" = Darwin ]; then
        sysctl -n machdep.cpu.brand_string; sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null
        sysctl hw.l1dcachesize hw.l2cachesize hw.memsize 2>/dev/null
    else
        lscpu; free -h
    fi
    ${CXX:-g++} --version 2>/dev/null | head -1
} > "$RES/sistema.txt" 2>&1

[ -f "$CSV" ] || echo "version,hilos,schedule,nCV,nTrain,nTest,folds,minK,maxK,bestK,testAcc,t_ajuste,t_test,t_total,t_carga,parte,rep" > "$CSV"

# Ejecuta un binario y guarda su linea CSV (+ columnas parte y rep)
medir() {   # medir <parte> <rep> <ncv> <env...> -- <binario>
    local parte=$1 rep=$2 ncv=$3; shift 3
    local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    echo ">>> [$parte rep $rep] ${envs[*]} $* $ncv" >> "$LOG"
    (cd build && env "${envs[@]}" "$@" "$ncv" "$NTRAIN" "$NTEST" "$MINK" "$MAXK" "$FOLDS") 2>>"$LOG" \
        | tee -a "$LOG" | grep '^CSV' | cut -d, -f2- | sed "s/\$/,$parte,$rep/" >> "$CSV"
}

for parte in $PARTES; do
  echo "=== $parte ==="
  case $parte in
    escalado)
      for ncv in $NCVS; do for r in $(seq "$REPS"); do
        medir escalado "$r" "$ncv" X=1 -- ./knn_seq
        for t in $HILOS; do
          medir escalado "$r" "$ncv" OMP_NUM_THREADS="$t" OMP_SCHEDULE=static -- ./knn_omp_bucles
          medir escalado "$r" "$ncv" OMP_NUM_THREADS="$t" -- ./knn_omp_tareas
        done
        echo "  nCV=$ncv rep $r ok"
      done; done ;;
    schedule)
      for r in $(seq "$REPS"); do for s in $SCHEDS; do
        medir schedule "$r" "$NCV_FIJO" OMP_NUM_THREADS="$LOG_CPUS" OMP_SCHEDULE="$s" -- ./knn_omp_bucles
      done; echo "  rep $r ok"; done ;;
    sync)
      for r in $(seq "$REPS"); do for b in knn_omp_bucles knn_omp_bucles_atomic knn_omp_bucles_critical knn_omp_distancias; do
        medir sync "$r" "$NCV_FIJO" OMP_NUM_THREADS="$FIS" OMP_SCHEDULE=static -- ./$b
      done; echo "  rep $r ok"; done ;;
    grain)
      for r in $(seq "$REPS"); do for g in 1 4 16 64 256; do
        medir grain "$r" "$NCV_FIJO" OMP_NUM_THREADS="$FIS" GRAIN="$g" -- ./knn_omp_tareas
      done; echo "  rep $r ok"; done ;;
    mpi)
      if ! command -v mpirun >/dev/null || ! make -s mpi >/dev/null 2>&1; then echo "  (sin MPI, se omite)"; continue; fi
      MCSV="$RES/mpi_local.csv"
      [ -f "$MCSV" ] || echo "modo,P,nCV,nTrainFinal,nTest,folds,minK,maxK,bestK,testAcc,t_tuning,t_test,t_total,t_comm,reinicios,rep" > "$MCSV"
      for ncv in $NCVS; do for r in $(seq "$REPS"); do for p in $HILOS; do for m in datos tareas; do
        [ "$p" -lt 2 ] && [ "$m" = tareas ] && continue
        (cd build && mpirun --oversubscribe -np "$p" ./knn_mpi "$m" "$ncv" "$NTRAIN" "$NTEST" "$MINK" "$MAXK" "$FOLDS") 2>>"$LOG" \
            | tee -a "$LOG" | grep '^CSV' | cut -d, -f2- | sed "s/\$/,$r/" >> "$MCSV"
      done; done; done; echo "  MPI nCV=$ncv ok"; done ;;
  esac
done
echo "Hecho -> $CSV"
