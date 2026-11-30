# 5. Paso 0: preparar el proyecto (solución paso a paso)

## Partimos de

- La carpeta `knn2` de la Práctica 3, que funciona y compila con `make`, sin OpenMP.
- MNIST descargado.

**Código de partida (P3, sin tocar):**
- 📁 **Ver la carpeta en GitHub:** [`prac3_knn/`](https://github.com/jcpd4/flik4-lunes/tree/main/prac3_knn)
- 📦 **Descargar solo ese código en zip:** [prac3_knn.zip](https://github.com/jcpd4/flik4-lunes/raw/main/prac3_knn.zip)
- 📦 **Descargar el repo entero en zip** (código de la P3 + versiones OpenMP + guía): [flik4-lunes-main.zip](https://github.com/jcpd4/flik4-lunes/archive/refs/heads/main.zip)

> Los zips **no** traen las imágenes MNIST (52 MB). Se descargan con `./get_dataset.sh` (dentro de
> `prac3_knn`) o con `make datos` (en el repo entero).

## Paso 1: copiar el código de la P3 sin tocarlo

```bash
mkdir flik4-lunes && cd flik4-lunes
mkdir prac3_knn && cp ../prac3_ic/tarea4/knn2/*.{cc,h} ../prac3_ic/tarea4/knn2/{Makefile,README,get_dataset.sh} prac3_knn/
```
**Por qué sin tocarlo:** así tienes la referencia original para comparar (`make ref`) y queda claro qué es
del profesorado y qué es tuyo (originalidad).

✅ **Comprobación:** `ls prac3_knn` muestra `knn.cc knn.h crossValidation.cc main.cc main_seq.cc knn_mpi.cc mnist.* sample.* timer.h`.

## Paso 2: carpeta `omp/` para lo nuevo y `.gitignore`

```bash
mkdir omp scripts
printf 'build/\n*.o\ngmon.out\n.DS_Store\n' > .gitignore     # MNIST y ejecutables no van a git
```

## Paso 3: script para descargar MNIST en `build/`

`scripts/get_dataset.sh`: descarga los 4 ficheros `.gz` en `build/train` y `build/test` y los descomprime
(ver el del repo). ✅ `ls build/train` → `train-images-idx3-ubyte train-labels-idx1-ubyte`.

## Paso 4: "hola mundo" de OpenMP

```cpp
// hola.cpp
#include <omp.h>
#include <cstdio>
int main() {
    #pragma omp parallel
    printf("Hola desde el hilo %d de %d\n", omp_get_thread_num(), omp_get_num_threads());
}
```
```bash
g++ -fopenmp hola.cpp -o hola          # en Mac: g++-16
OMP_NUM_THREADS=4 ./hola
```
✅ **Debe salir** (el orden cambia de una ejecución a otra, **y eso es normal**):
```
Hola desde el hilo 2 de 4
Hola desde el hilo 0 de 4
Hola desde el hilo 3 de 4
Hola desde el hilo 1 de 4
```
❌ Si sale **una sola línea** `hilo 0 de 1`, has compilado **sin** `-fopenmp`: el pragma se ignora en silencio.
❌ En Mac, `clang: error: unsupported option '-fopenmp'` → usa `g++-16`.

📸 Captura para la memoria.

## Paso 5: Makefile con las mismas opciones para todo

Puntos clave (el completo está en el [Makefile](../Makefile)):
1. Elegir el compilador: `g++` en Linux y `g++-16` en Mac.
   ```make
   ifeq ($(origin CXX),default)
     ifeq ($(shell uname),Darwin)
       CXX = g++-16
     else
       CXX = g++
     endif
   endif
   ```
   (`CXX ?= g++` **no sirve**: make ya define `CXX` por defecto, así que `?=` no lo cambia.)
2. **Las mismas opciones de optimización** para todas: `OPT = -O2 -std=c++17 -Wall`.
3. Las rutas de include: `-Iomp -Iprac3_knn`.
4. Un objetivo `ref` que compila el **secuencial original** (`prac3_knn/main_seq.cc` + `prac3_knn/knn.cc`).

✅ **Comprobación:** `make ref && cd build && ./knn_p3_seq 2000 10000 500 1 10 5` da la
[referencia](README.md): `Best k: 4` y `Test accuracy: 0.948`.

## Paso 6: anotar lo de OpenCV para la memoria

`knn2` **no usa OpenCV** (ver `prac3_knn/README`). Frase para la memoria:
> "La versión del código utilizada (`knn2`) implementa su propio cargador de MNIST y el redimensionado de
> imágenes sin OpenCV. Ninguna biblioteca del proyecto crea hilos internos, así que todo el paralelismo
> medido es el introducido con OpenMP."

## Resultado del paso 0

```
flik4-lunes/
├── .gitignore  Makefile
├── prac3_knn/  (P3 sin tocar)
├── omp/        (vacío de momento)
├── scripts/get_dataset.sh
└── build/      (MNIST + knn_p3_seq)
```
