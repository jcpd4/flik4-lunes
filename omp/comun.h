// Practica 4 - Utilidades comunes a la version secuencial y a las dos OpenMP:
// lectura de argumentos, carga de MNIST, reloj de pared y linea CSV.
#ifndef P4_COMUN_H
#define P4_COMUN_H

#include "mnist.h"
#include "sample.h"
#include "timer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Reloj de PARED (no clock(), que suma el tiempo de CPU de todos los hilos).
inline double reloj() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return elapsedTime();     // std::chrono::steady_clock: tambien tiempo de pared
#endif
}

inline int hilos() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Politica de planificacion efectiva de schedule(runtime) (la de OMP_SCHEDULE).
inline std::string planificacion() {
#ifdef _OPENMP
    omp_sched_t kind; int chunk;
    omp_get_schedule(&kind, &chunk);
    std::string s;
    switch ((int)kind & 0x7fffffff) {   // quitar el bit de "monotonic"
        case omp_sched_static:  s = "static";  break;
        case omp_sched_dynamic: s = "dynamic"; break;
        case omp_sched_guided:  s = "guided";  break;
        default:                s = "auto";    break;
    }
    return s + ":" + std::to_string(chunk);
#else
    return "-";
#endif
}

struct Params {
    size_t nCV, nTrain, nTest;
    unsigned minK, maxK, folds;
    std::string dir;
};

inline bool leerParams(int argc, char** argv, Params& p) {
    if (argc < 7) {
        std::fprintf(stderr, "Uso: %s <nCV> <nTrainFinal> <nTest> <minK> <maxK> <folds> [dirDatos]\n"
                             "  (el main.cc original equivale a: 20000 60000 10000 1 10 5)\n", argv[0]);
        return false;
    }
    p.nCV = std::atol(argv[1]); p.nTrain = std::atol(argv[2]); p.nTest = std::atol(argv[3]);
    p.minK = std::atoi(argv[4]); p.maxK = std::atoi(argv[5]); p.folds = std::atoi(argv[6]);
    p.dir = (argc > 7) ? std::string(argv[7]) + "/" : "";
    if (p.minK < 1 || p.maxK < p.minK || p.folds < 2) {
        std::fprintf(stderr, "Parametros invalidos (minK>=1, maxK>=minK, folds>=2)\n");
        return false;
    }
    return true;
}

// Carga MNIST y recorta a las tallas pedidas (las mismas particiones que en la P3).
inline bool cargar(Params& p, std::vector<TSample>& train, std::vector<TSample>& test) {
    if (!mnist::loadMnist((p.dir + "train/train-images-idx3-ubyte").c_str(),
                          (p.dir + "train/train-labels-idx1-ubyte").c_str(), train) ||
        !mnist::loadMnist((p.dir + "test/t10k-images-idx3-ubyte").c_str(),
                          (p.dir + "test/t10k-labels-idx1-ubyte").c_str(), test)) {
        std::fprintf(stderr, "No se pudo leer MNIST (ejecutad desde build/ o pasad dirDatos)\n");
        return false;
    }
    p.nCV = std::min(p.nCV, train.size());
    p.nTrain = std::min(p.nTrain, train.size());
    p.nTest = std::min(p.nTest, test.size());
    return true;
}

// Linea CSV comun a todas las versiones:
// version,hilos,schedule,nCV,nTrain,nTest,folds,minK,maxK,bestK,testAcc,t_ajuste,t_test,t_total,t_carga
inline void imprimirCSV(const char* version, const std::string& sched, const Params& p, int bestK,
                        double acc, double tAjuste, double tTest, double tCarga) {
    std::printf("CSV,%s,%d,%s,%zu,%zu,%zu,%u,%u,%u,%d,%.6f,%.4f,%.4f,%.4f,%.4f\n",
                version, hilos(), sched.c_str(), p.nCV, p.nTrain, p.nTest, p.folds, p.minK, p.maxK,
                bestK, acc, tAjuste, tTest, tAjuste + tTest, tCarga);
}

#endif
