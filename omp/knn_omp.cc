// Practica 4 - kNN con OpenMP. VERSION 1: PARALELISMO DE BUCLES.
//
// Es el knn.cc del profesorado (prac3_knn/knn.cc) con estos cambios:
//
//  (a) classifyAndEvaluate: el bucle de MUESTRAS se reparte entre hilos con
//      "#pragma omp parallel for". Se eliminan las 3 condiciones de carrera
//      del original:
//        - labels.push_back(...)  -> labels se dimensiona ANTES y cada hilo
//                                    escribe SU posicion labels[i].
//        - matches++              -> reduction(+:matches)  (o atomic/critical
//                                    segun la macro SYNC, para comparar).
//        - std::cout de progreso  -> eliminado (E/S serializada dentro del
//                                    bucle; se quita tambien en la secuencial).
//  (b) classify: results.reserve(train.size()) para no realojar el vector
//      en cada push_back (mejora de la Tarea 0 de la Practica 3).
//  (c) La comprobacion de k se hace ANTES de la region paralela: una
//      excepcion no puede salir de una region paralela de OpenMP.
//
// El MISMO fichero da la version SECUENCIAL de referencia: compilado sin
// -fopenmp, los #pragma se ignoran. Asi secuencial y paralela comparten
// exactamente el mismo algoritmo y las mismas mejoras (comparacion justa).
//
// Macros (variantes para los experimentos de la Tarea 1):
//   SYNC=0  reduction(+:matches)   (por defecto, la correcta)
//   SYNC=1  #pragma omp atomic
//   SYNC=2  #pragma omp critical
//   PAR_DISTANCIAS  paraleliza el bucle INTERIOR (distancias) en vez del de
//                   muestras, para demostrar que es demasiado fino.
#include "knn.h"
#include "mnist.h"

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <map>
#include <vector>

#ifndef SYNC
#define SYNC 0
#endif

using namespace knn;

// ---------------------------------------------------------------------------
// Sin cambios respecto al original: euclidean, KNNResult, histogram, maxVotesLabel
// ---------------------------------------------------------------------------
float euclidean(const TSample &a, const TSample &b)
{
    if (a.image.rows != b.image.rows || a.image.cols != b.image.cols)
        throw std::invalid_argument("Image dimensions differ");
    float sum = 0.0f;
    const float *imageA = a.image.pixels.data();
    const float *imageB = b.image.pixels.data();
    for (int i = 0; i < a.image.rows * a.image.cols; i++)
    {
        float diff = imageA[i] - imageB[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

typedef struct KNNResult
{
    KNNResult() { this->label = 0; this->distance = 0.0; };
    KNNResult(int label, float distance) { this->label = label; this->distance = distance; };
    KNNResult(const TSample &testSample, const TSample &trainingSample)
    {
        this->label = trainingSample.label;
        this->distance = euclidean(testSample, trainingSample);
    };
    bool operator<(const KNNResult &b) const { return this->distance < b.distance; }
    int label;
    float distance;
} KNNResult;

std::map<int, int> histogram(const std::vector<KNNResult> &results, int k)
{
    std::map<int, int> votes;
    for (int i = 0; i < k; i++)
        votes[results[i].label]++;
    return votes;
}

int maxVotesLabel(std::map<int, int> histogram)
{
    int maxVotes = 0;
    int maxLabel = 0;
    for (auto itr = histogram.begin(); itr != histogram.end(); ++itr)
    {
        if (itr->second > maxVotes)
        {
            maxVotes = itr->second;
            maxLabel = itr->first;
        }
    }
    return maxLabel;
}

// ---------------------------------------------------------------------------
// classify: distancia a TODO el train, ordenar, votar entre los k primeros.
// "results" es una variable LOCAL -> cada hilo tiene la suya (privada).
// this->train y this->k son compartidos y de SOLO LECTURA -> sin carrera.
// ---------------------------------------------------------------------------
int KNN::classify(const TSample &test) const
{
    if (k < 1 || static_cast<std::size_t>(k) > train.size())
        throw std::invalid_argument("k must be between 1 and the training size");
    const int n = static_cast<int>(this->train.size());

#ifdef PAR_DISTANCIAS
    // Variante de experimento: bucle INTERIOR paralelo. Se abre y cierra una
    // region paralela POR CADA MUESTRA (miles de veces) para repartir trabajos
    // de 196 operaciones: el coste de sincronizar supera a la ganancia.
    std::vector<KNNResult> results(n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        results[i] = KNNResult(test, this->train[i]);   // posiciones disjuntas
#else
    std::vector<KNNResult> results;
    results.reserve(n);                                 // (b) sin realojos
    for (int i = 0; i < n; i++)
        results.push_back(KNNResult(test, this->train[i]));
#endif

    std::sort(results.begin(), results.end());
    return maxVotesLabel(histogram(results, this->k));
}

// ---------------------------------------------------------------------------
// classifyAndEvaluate: AQUI esta el paralelismo de la version de bucles.
// ---------------------------------------------------------------------------
double KNN::classifyAndEvaluate(const std::vector<TSample> &test, std::vector<int> &labels) const
{
    if (test.empty()) throw std::invalid_argument("Test set is empty");
    if (k < 1 || static_cast<std::size_t>(k) > train.size())        // (c) fuera de la region
        throw std::invalid_argument("k must be between 1 and the training size");

    const int n = static_cast<int>(test.size());
    labels.assign(n, -1);      // tamano fijo ANTES del bucle: nada de push_back concurrente
    int matches = 0;

    // Ambito de las variables:
    //   shared (solo lectura): this->train, this->k, test
    //   shared (escritura en posiciones disjuntas): labels
    //   private: i (variable del bucle), label (declarada dentro)
    //   reduction: matches
    // schedule(runtime): la politica se elige con OMP_SCHEDULE sin recompilar.
#if defined(PAR_DISTANCIAS)
    // Variante de experimento: este bucle queda SECUENCIAL (el paralelismo
    // esta en el bucle interior de classify); asi no se anidan regiones.
#elif SYNC == 0
    #pragma omp parallel for schedule(runtime) reduction(+:matches)
#else
    #pragma omp parallel for schedule(runtime)
#endif
    for (int i = 0; i < n; i++)
    {
        int label = this->classify(test[i]);
        labels[i] = label;
        if (label == test[i].label)
        {
#if SYNC == 1
            #pragma omp atomic
            matches++;
#elif SYNC == 2
            #pragma omp critical
            matches++;
#else
            matches++;          // copia privada de la reduction
#endif
        }
    }
    return matches / (double)n;
}
