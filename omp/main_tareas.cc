// Practica 4 - kNN con OpenMP. VERSION 2: PARALELISMO DE TAREAS.
//
// Nivel de paralelismo DISTINTO al de la version 1: en vez de repartir las
// muestras, cada TAREA hace una evaluacion COMPLETA (K, fold) de la
// validacion cruzada. Son nK * folds tareas (10 * 5 = 50) de grano grueso.
//
// Descomposicion (todo dentro de "parallel" + "single": un hilo crea las
// tareas y todos los hilos del equipo las ejecutan):
//
//   1) folds tareas SPLIT: dividen el dataset en train/validacion del fold f
//      UNA sola vez (el original lo repetia para cada K: 50 veces).
//          depend(out: dep[f])
//   2) nK * folds tareas EVAL (K, f): KNN(tr[f], K).classifyAndEvaluate(va[f])
//          depend(in: dep[f])  -> esperan SOLO a su split, no a los demas.
//      Cada una escribe su accuracy en SU casilla acc[K][f]: sin carrera,
//      sin critical ni atomic.
//   3) taskwait: esperar a todas (dependencia real: el mejor K necesita
//      todas las accuracies).
//   4) SECUENCIAL: media por K sumando los folds EN EL MISMO ORDEN que
//      CrossValidation::validate, y mejor K con '>' estricto -> resultado
//      identico bit a bit al secuencial.
//   5) Evaluacion final del test (dependencia: necesita el mejor K):
//      taskloop sobre las muestras con grainsize G; cada tarea escribe
//      labels[i] (posiciones disjuntas) y los aciertos se cuentan despues.
//
// Paralelismo anidado: las tareas EVAL llaman a classifyAndEvaluate, que en
// este ejecutable se enlaza desde un objeto compilado SIN -fopenmp (version
// secuencial). Asi no se abre un "parallel for" dentro de cada tarea
// (sobresuscripcion). Ademas se fija omp_set_max_active_levels(1) por seguridad.
//
// Demos INCORRECTAS a proposito (make carreras):
//   -DDEMO_SIN_DEPEND : sin depend -> una evaluacion puede empezar antes de su split.
//   -DDEMO_ANIDADO    : sin max_active_levels(1) y enlazado con el classifyAndEvaluate
//                       PARALELO -> cada tarea abre otro equipo de hilos (sobresuscripcion).
//
// Uso: OMP_NUM_THREADS=8 ./knn_omp_tareas 4000 20000 1000 1 10 5
//      GRAIN=16 (variable de entorno) cambia el grainsize del taskloop final.
#include "comun.h"
#include "knn.h"

#include <iostream>
#include <omp.h>

using namespace knn;

static const int MAX_FOLDS = 64;

// Misma logica que CrossValidation::splitDataset (que es privada).
static void dividir(const std::vector<TSample>& dataset, unsigned folds, unsigned fold,
                    std::vector<TSample>& train, std::vector<TSample>& val) {
    const size_t n = dataset.size();
    const size_t start = n * fold / folds, end = n * (fold + 1) / folds;
    train.clear(); val.clear();
    train.reserve(n - (end - start)); val.reserve(end - start);
    for (size_t i = 0; i < n; i++) {
        if (i < start || i >= end) train.push_back(dataset[i]);
        else val.push_back(dataset[i]);
    }
}

static int fineTuningTareas(unsigned minK, unsigned maxK, const std::vector<TSample>& dataset, unsigned folds) {
    const int nK = maxK - minK + 1;
    std::vector<std::vector<TSample>> tr(folds), va(folds);   // shared: uno por fold
    std::vector<double> acc(nK * folds, 0.0);                 // shared: una casilla por tarea
    char dep[MAX_FOLDS];                                       // "testigos" para depend (array normal)
    (void)dep;                                                 // solo se usa su direccion en depend

    #pragma omp parallel shared(tr, va, acc, dep, dataset)
    #pragma omp single
    {
        for (unsigned f = 0; f < folds; f++) {
#ifdef DEMO_SIN_DEPEND
            #pragma omp task firstprivate(f)                         // DEMO incorrecta: sin depend
#else
            #pragma omp task depend(out: dep[f]) firstprivate(f)
#endif
            dividir(dataset, folds, f, tr[f], va[f]);

            for (unsigned k = minK; k <= maxK; k++) {
#ifdef DEMO_SIN_DEPEND
                #pragma omp task firstprivate(f, k)                  // DEMO incorrecta: sin depend
#else
                #pragma omp task depend(in: dep[f]) firstprivate(f, k)
#endif
                {
                    KNN knn(tr[f], k);                          // privado de la tarea
                    std::vector<int> labels;                    // privado de la tarea
                    acc[(k - minK) * folds + f] = knn.classifyAndEvaluate(va[f], labels);
                }
            }
        }
        #pragma omp taskwait                                     // esperar a las folds + nK*folds tareas
    }

    // Reduccion SECUENCIAL, en el mismo orden que el original.
    unsigned bestK = minK;
    double bestAccuracy = 0.0;
    for (int ki = 0; ki < nK; ki++) {
        double accuracy = 0.0;
        for (unsigned f = 0; f < folds; f++) accuracy += acc[ki * folds + f];
        accuracy /= folds;
        std::cout << "K: " << minK + ki << " Accuracy: " << accuracy * 100 << "%" << std::endl;
        if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = minK + ki; }
    }
    return bestK;
}

static double evaluarTestTareas(const KNN& knn, const std::vector<TSample>& test,
                                std::vector<int>& labels, int grain) {
    const int n = static_cast<int>(test.size());
    labels.assign(n, -1);
    #pragma omp parallel shared(knn, test, labels)
    #pragma omp single
    {
        #pragma omp taskloop grainsize(grain)
        for (int i = 0; i < n; i++)
            labels[i] = knn.classify(test[i]);                  // posiciones disjuntas
        // taskloop lleva un taskgroup implicito: aqui ya han terminado todas
    }
    int matches = 0;                                            // conteo secuencial, sin carreras
    for (int i = 0; i < n; i++)
        if (labels[i] == test[i].label) matches++;
    return matches / (double)n;
}

int main(int argc, char** argv) {
    Params p;
    if (!leerParams(argc, argv, p)) return 1;
    if (p.folds > (unsigned)MAX_FOLDS) { std::fprintf(stderr, "folds <= %d\n", MAX_FOLDS); return 1; }
    const char* g = std::getenv("GRAIN");
    const int grain = g ? std::max(1, std::atoi(g)) : 16;

#ifndef DEMO_ANIDADO
    omp_set_max_active_levels(1);   // evita paralelismo anidado inadvertido
#endif

    std::vector<TSample> train, test;
    double tc = reloj();
    if (!cargar(p, train, test)) return 1;
    double tCarga = reloj() - tc;

    double t0 = reloj();
    int k = fineTuningTareas(p.minK, p.maxK, std::vector<TSample>(train.begin(), train.begin() + p.nCV), p.folds);
    double t1 = reloj();
    std::cout << "Best k: " << k << " found in " << t1 - t0 << " seconds" << std::endl;

    std::vector<int> labels;
    KNN knnFinal(std::vector<TSample>(train.begin(), train.begin() + p.nTrain), k);
    double acc = evaluarTestTareas(knnFinal, std::vector<TSample>(test.begin(), test.begin() + p.nTest), labels, grain);
    double t2 = reloj();
    std::cout << "Test accuracy: " << acc << " completed in " << t2 - t1 << " seconds" << std::endl;
    std::cout << "Hilos: " << hilos() << " | grainsize test: " << grain
              << " | carga: " << tCarga << " s | TOTAL (sin carga): " << t2 - t0 << " s" << std::endl;

    imprimirCSV("tareas", "grain:" + std::to_string(grain), p, k, acc, t1 - t0, t2 - t1, tCarga);
    return 0;
}
