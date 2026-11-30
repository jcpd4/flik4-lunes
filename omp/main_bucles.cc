// Practica 4 - Programa principal de la version SECUENCIAL y de la version 1
// (BUCLES). Es el main_seq.cc de la Practica 3 (= main.cc del profesorado con
// la talla por parametro) con reloj de pared y la linea CSV comun.
//
// El algoritmo es el original: fineTuning -> CrossValidation::validate(k) ->
// KNN::classifyAndEvaluate. Lo unico paralelo esta DENTRO de
// classifyAndEvaluate (omp/knn_omp.cc), asi que se aprovecha en las dos fases:
// la validacion cruzada (50 llamadas) y la evaluacion final del test (1).
//
//   build/knn_seq        -> compilado SIN -fopenmp (los pragmas se ignoran)
//   build/knn_omp_bucles -> compilado CON -fopenmp
//
// Uso: OMP_NUM_THREADS=8 OMP_SCHEDULE=static ./knn_omp_bucles 4000 20000 1000 1 10 5
#include "comun.h"
#include "knn.h"
#include "crossValidation.h"

#include <iostream>

#ifndef VERSION_NAME
#define VERSION_NAME "secuencial"
#endif

using namespace knn;
using namespace crossValidation;

// Igual que el original: el mejor K se actualiza con '>' estricto
// (ante un empate gana el K menor).
static int fineTuning(unsigned minK, unsigned maxK, const std::vector<TSample>& dataset, unsigned folds) {
    CrossValidation cv = CrossValidation::NFold(dataset, folds);
    unsigned bestK = minK;
    double bestAccuracy = 0.0;
    for (unsigned k = minK; k <= maxK; k++) {
        double accuracy = cv.validate(k);
        std::cout << "K: " << k << " Accuracy: " << accuracy * 100 << "%" << std::endl;
        if (accuracy > bestAccuracy) { bestAccuracy = accuracy; bestK = k; }
    }
    return bestK;
}

int main(int argc, char** argv) {
    Params p;
    if (!leerParams(argc, argv, p)) return 1;

    std::vector<TSample> train, test;
    double tc = reloj();
    if (!cargar(p, train, test)) return 1;
    double tCarga = reloj() - tc;

    // Intervalo medido (igual que en la P3): desde despues de cargar MNIST
    // hasta el final del test. La carga se informa aparte (t_carga).
    double t0 = reloj();
    int k = fineTuning(p.minK, p.maxK, std::vector<TSample>(train.begin(), train.begin() + p.nCV), p.folds);
    double t1 = reloj();
    std::cout << "Best k: " << k << " found in " << t1 - t0 << " seconds" << std::endl;

    std::vector<int> labels;
    KNN knnFinal(std::vector<TSample>(train.begin(), train.begin() + p.nTrain), k);
    double acc = knnFinal.classifyAndEvaluate(std::vector<TSample>(test.begin(), test.begin() + p.nTest), labels);
    double t2 = reloj();
    std::cout << "Test accuracy: " << acc << " completed in " << t2 - t1 << " seconds" << std::endl;
    std::cout << "Hilos: " << hilos() << " | schedule: " << planificacion()
              << " | carga: " << tCarga << " s | TOTAL (sin carga): " << t2 - t0 << " s" << std::endl;

    imprimirCSV(VERSION_NAME, planificacion(), p, k, acc, t1 - t0, t2 - t1, tCarga);
    return 0;
}
