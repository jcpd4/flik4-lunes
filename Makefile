# Practica 4 - kNN con OpenMP
#
#   make            -> build/knn_seq, build/knn_omp_bucles, build/knn_omp_tareas
#   make variantes  -> experimentos de la Tarea 1: atomic, critical y bucle de distancias
#   make mpi        -> build/knn_mpi (version MPI de la Practica 3, para la Tarea 4)
#   make ref        -> build/knn_p3_seq (secuencial ORIGINAL de la P3, para comprobar resultados)
#   make datos      -> descarga MNIST en build/train y build/test
#   make carreras   -> build/knn_sin_reduction y build/knn_pushback (demos INCORRECTAS a proposito)
#
# Todas las versiones usan las MISMAS opciones de optimizacion (-O2).
# En Linux vale g++; en macOS hace falta el GCC de Homebrew (el g++ de Apple no trae OpenMP).
ifeq ($(origin CXX),default)
  ifeq ($(shell uname),Darwin)
    CXX = g++-16
  else
    CXX = g++
  endif
endif
MPICXX ?= mpic++

P3  = prac3_knn
OPT = -O2 -std=c++17 -Wall -Wno-sign-compare -Wno-unknown-pragmas
INC = -Iomp -I$(P3)
OMP = -fopenmp

COMUN = $(P3)/mnist.cc $(P3)/sample.cc
CV    = $(P3)/crossValidation.cc

PRINCIPALES = build/knn_seq build/knn_omp_bucles build/knn_omp_tareas
VARIANTES   = build/knn_omp_bucles_atomic build/knn_omp_bucles_critical build/knn_omp_distancias

all: $(PRINCIPALES)
variantes: $(VARIANTES)

build:
	mkdir -p build/train build/test build/obj

# --- Secuencial de referencia: mismo codigo que la de bucles, SIN -fopenmp ---
build/knn_seq: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h $(CV) $(COMUN) | build
	$(CXX) $(OPT) $(INC) -DVERSION_NAME='"secuencial"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)

# --- Version 1: bucles ---
build/knn_omp_bucles: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h $(CV) $(COMUN) | build
	$(CXX) $(OPT) $(OMP) $(INC) -DVERSION_NAME='"bucles"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)

# --- Version 2: tareas. classifyAndEvaluate se enlaza en version SECUENCIAL
#     (objeto compilado sin -fopenmp) para no anidar regiones paralelas. ---
build/obj/knn_seq.o: omp/knn_omp.cc | build
	@mkdir -p build/obj
	$(CXX) $(OPT) $(INC) -c -o $@ omp/knn_omp.cc

build/knn_omp_tareas: omp/main_tareas.cc omp/comun.h build/obj/knn_seq.o $(COMUN) | build
	$(CXX) $(OPT) $(OMP) $(INC) -o $@ omp/main_tareas.cc build/obj/knn_seq.o $(COMUN)

# --- Variantes para los experimentos de la Tarea 1 ---
build/knn_omp_bucles_atomic: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DSYNC=1 -DVERSION_NAME='"bucles_atomic"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
build/knn_omp_bucles_critical: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DSYNC=2 -DVERSION_NAME='"bucles_critical"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
build/knn_omp_distancias: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DPAR_DISTANCIAS -DVERSION_NAME='"distancias"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)

# --- Practica 3 (comparacion y comprobacion) ---
mpi: build/knn_mpi
build/knn_mpi: $(P3)/knn_mpi.cc $(COMUN) | build
	$(MPICXX) -O2 -std=c++17 -I$(P3) -o $@ $(P3)/knn_mpi.cc $(COMUN)

ref: build/knn_p3_seq
build/knn_p3_seq: $(P3)/main_seq.cc $(P3)/knn.cc $(CV) $(COMUN) | build
	$(CXX) $(OPT) -I$(P3) -o $@ $(P3)/main_seq.cc $(P3)/knn.cc $(CV) $(COMUN)

datos:
	./scripts/get_dataset.sh

clean:
	rm -rf build/knn_* build/obj build/gmon.out

# --- Demostraciones de condiciones de carrera (INCORRECTAS a proposito) ---
carreras: build/knn_sin_reduction build/knn_pushback build/knn_tareas_sin_depend build/knn_tareas_anidado
build/knn_sin_reduction: omp/main_bucles.cc omp/knn_omp.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DSYNC=3 -DVERSION_NAME='"sin_reduction"' -o $@ omp/main_bucles.cc omp/knn_omp.cc $(CV) $(COMUN)
build/knn_pushback: omp/main_bucles.cc omp/demo_pushback.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DVERSION_NAME='"pushback"' -o $@ omp/main_bucles.cc omp/demo_pushback.cc $(CV) $(COMUN)
build/knn_tareas_sin_depend: omp/main_tareas.cc omp/comun.h build/obj/knn_seq.o | build
	$(CXX) $(OPT) $(OMP) $(INC) -DDEMO_SIN_DEPEND -o $@ omp/main_tareas.cc build/obj/knn_seq.o $(COMUN)
build/knn_tareas_anidado: omp/main_tareas.cc omp/knn_omp.cc omp/comun.h | build
	$(CXX) $(OPT) $(OMP) $(INC) -DDEMO_ANIDADO -o $@ omp/main_tareas.cc omp/knn_omp.cc $(COMUN)

.PHONY: all variantes mpi ref datos clean carreras
