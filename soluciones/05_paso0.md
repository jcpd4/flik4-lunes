# 5. Paso 0: preparar el proyecto (paso a paso en Mac, con su traducción a Linux)

Cada paso tiene el comando para **🍎 Mac** y su equivalente para **🐧 Linux** (PCs del aula), y un
**✅ Comprobación** con lo que te tiene que salir. No pases al siguiente paso hasta que la comprobación salga bien.

> Todo esto se ha ejecutado de verdad, desde cero, en un MacBook Air M4 (macOS, Homebrew, GCC 16).

## Partimos de

- El código kNN de la Práctica 3 **sin tocar**:
  - 📁 **Ver la carpeta en GitHub:** [`prac3_knn/`](https://github.com/jcpd4/flik4-lunes/tree/main/prac3_knn)
  - 📦 **Descargar solo ese código en zip:** [prac3_knn.zip](https://github.com/jcpd4/flik4-lunes/raw/main/prac3_knn.zip)
  - 📦 **Descargar el repo entero en zip** (código de la P3 + versiones OpenMP + guía): [flik4-lunes-main.zip](https://github.com/jcpd4/flik4-lunes/archive/refs/heads/main.zip)
- Las imágenes MNIST, que **no** van en los zips (pesan 52 MB) y se descargan en el paso 3.

## Lo que tendrás al terminar

```
flik4-lunes/
├── .gitignore
├── Makefile                ← de momento, solo el objetivo "ref"
├── prac3_knn/              ← código de la P3 SIN TOCAR
├── omp/                    ← vacía (aquí irán las versiones OpenMP)
├── scripts/get_dataset.sh
├── hola.cpp
└── build/                  ← MNIST + knn_p3_seq + hola
```

---

## Paso 1: instalar las herramientas

| | 🍎 Mac | 🐧 Linux (Ubuntu/Debian) |
|---|---|---|
| Compilador base | `xcode-select --install` | `sudo apt install build-essential` |
| **Compilador con OpenMP** | `brew install gcc` (instala `g++-16`) | Ya lo trae `g++` |
| MPI (solo para la Tarea 4) | `brew install open-mpi` | `sudo apt install openmpi-bin libopenmpi-dev` |
| Descargas | `curl` (ya viene instalado) | `curl` o `wget` |

> **¿Por qué en Mac hace falta `g++-16`?** En macOS, el comando `g++` es en realidad **clang de Apple**,
> que **no trae OpenMP**. El GCC de Homebrew se llama `g++-16` (el número es la versión).
> En Linux, `g++` ya es GCC y trae OpenMP.

✅ **Comprobación**

| 🍎 Mac | 🐧 Linux |
|---|---|
| `g++-16 --version` → `g++-16 (Homebrew GCC 16.2.0) 16.2.0` | `g++ --version` → `g++ (Ubuntu …) 13.x` o similar |
| `which mpic++` → `/opt/homebrew/bin/mpic++` | `which mpic++` → `/usr/bin/mpic++` |

❌ `g++-16: command not found` en Mac → no has hecho `brew install gcc`. Si `ls /opt/homebrew/bin/g++-*`
muestra otro número (`g++-15`), usa ese en todos los comandos.

---

## Paso 2: crear la carpeta y descargar el código de la P3

🍎 **Mac** y 🐧 **Linux** (es igual en los dos):
```bash
mkdir -p ~/flik4-lunes && cd ~/flik4-lunes
curl -L -o prac3_knn.zip https://github.com/jcpd4/flik4-lunes/raw/main/prac3_knn.zip
unzip -q prac3_knn.zip && rm prac3_knn.zip
mkdir -p omp scripts
```
🐧 En Linux, si no tienes `curl`: `wget -O prac3_knn.zip <misma URL>`. Si no tienes `unzip`: `sudo apt install unzip`.

✅ **Comprobación:** `ls prac3_knn` muestra:
```
CMakeLists.txt Makefile README crossValidation.cc crossValidation.h get_dataset.sh knn.cc knn.h
knn_mpi.cc main.cc main_seq.cc mnist.cc mnist.h sample.cc sample.h tests.cc timer.h
```

**Por qué se deja sin tocar:** así tienes la referencia original para comprobar que tus versiones dan lo
mismo, y queda claro qué es del profesorado y qué es vuestro (originalidad).

---

## Paso 3: descargar MNIST en `build/`

🍎 **Mac** y 🐧 **Linux** (el script usa `wget` si existe y, si no, `curl`):
```bash
curl -L -o scripts/get_dataset.sh https://raw.githubusercontent.com/jcpd4/flik4-lunes/main/scripts/get_dataset.sh
chmod +x scripts/get_dataset.sh
./scripts/get_dataset.sh
```
✅ **Comprobación:** sale `MNIST listo en build/train y build/test`, y `ls -l build/train build/test` muestra
estos 4 ficheros **con estos tamaños exactos**:
```
build/test:   t10k-images-idx3-ubyte   7840016   ·   t10k-labels-idx1-ubyte    10008
build/train:  train-images-idx3-ubyte  47040016  ·   train-labels-idx1-ubyte   60008
```
❌ Si algún tamaño es distinto o es 0, la descarga se cortó: borra ese fichero y vuelve a ejecutar el script.

---

## Paso 4: compilar y ejecutar el secuencial ORIGINAL (la referencia)

| 🍎 Mac | 🐧 Linux |
|---|---|
| `g++-16 -O2 -std=c++17 -Iprac3_knn -o build/knn_p3_seq prac3_knn/main_seq.cc prac3_knn/knn.cc prac3_knn/crossValidation.cc prac3_knn/mnist.cc prac3_knn/sample.cc` | Lo mismo cambiando `g++-16` por `g++` |

Después, en los dos:
```bash
cd build
./knn_p3_seq 2000 10000 500 1 10 5 | tr '\r' '\n' | grep -E "^Best|^Test acc"
cd ..
```
(El `tr` quita el contador de progreso `\r` que imprime el original. Tarda unos 6 segundos.)

✅ **Comprobación**: **estos números exactos** (los tiempos sí cambian de un ordenador a otro):
```
Best k: 4 found in 4.8471 seconds
Test accuracy: 0.948 completed in 0.778166 seconds
```
**Apúntalos:** `Best k: 4` y `0.948` son **la referencia** que tendrán que dar **todas** tus versiones OpenMP.

❌ `No se pudo leer MNIST` → no estás dentro de `build/`, o falló el paso 3.

---

## Paso 5: "hola mundo" de OpenMP

Crea `hola.cpp`:
```cpp
#include <omp.h>
#include <cstdio>
int main() {
    #pragma omp parallel
    printf("Hola desde el hilo %d de %d\n", omp_get_thread_num(), omp_get_num_threads());
}
```

| 🍎 Mac | 🐧 Linux |
|---|---|
| `g++-16 -fopenmp hola.cpp -o build/hola` | `g++ -fopenmp hola.cpp -o build/hola` |
| `OMP_NUM_THREADS=4 ./build/hola` | `OMP_NUM_THREADS=4 ./build/hola` |

✅ **Comprobación:** **4 líneas, en un orden que cambia** de una ejecución a otra (eso es lo normal: los hilos
van a la vez):
```
Hola desde el hilo 1 de 4
Hola desde el hilo 3 de 4
Hola desde el hilo 2 de 4
Hola desde el hilo 0 de 4
```
Prueba también con `OMP_NUM_THREADS=2` y sin poner nada. Sin nada salen tantos hilos como núcleos tenga el
equipo (10 en un M4).

❌ **Errores que te puedes encontrar** (comprobados):

| Error | Causa | Solución |
|---|---|---|
| `clang++: error: unsupported option '-fopenmp'` | 🍎 Has usado `g++` (que es clang) | Usa `g++-16` |
| `Undefined symbols for architecture arm64: … omp_get_thread_num` (🍎) / `undefined reference to 'omp_get_thread_num'` (🐧) | Te has olvidado de `-fopenmp` | Añade `-fopenmp` |

📸 **Haz una captura para la memoria** (lo pide el enunciado: *"verificad que podéis compilar y ejecutar un
ejemplo paralelo y modificar el número de hilos"*).

---

## Paso 6: averiguar los núcleos del equipo (los necesitarás para medir)

| 🍎 Mac | 🐧 Linux |
|---|---|
| `sysctl -n hw.physicalcpu hw.logicalcpu` | `lscpu \| grep -E "^CPU\(s\)\|Core\(s\) per socket\|Thread\(s\) per core\|Socket"` |
| `sysctl -n machdep.cpu.brand_string` | `lscpu \| grep "Model name"` |
| `sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` (núcleos rápidos y eficientes) | `lscpu \| grep -i cache` (cachés) |

✅ **Comprobación (M4):** `10` físicos y `10` lógicos (no tiene hyperthreading), de los que **4 son de
rendimiento y 6 de eficiencia**. En un PC del aula con hyperthreading verás, por ejemplo, 6 núcleos
físicos y 12 lógicos (`Thread(s) per core: 2`).

📝 Apúntalo para la memoria: lo pide la Tarea 3 (*"hasta el número de núcleos físicos y, si procede,
procesadores lógicos"*).

---

## Paso 7: `.gitignore` y un Makefile mínimo

`.gitignore` (igual en los dos):
```bash
printf 'build/\n*.o\ngmon.out\n.DS_Store\n' > .gitignore
```

`Makefile` (de momento solo el objetivo de referencia; lo irás ampliando en las Tareas 1 y 2):
```make
# Elige el compilador: g++-16 en Mac, g++ en Linux
ifeq ($(origin CXX),default)
  ifeq ($(shell uname),Darwin)
    CXX = g++-16
  else
    CXX = g++
  endif
endif

P3  = prac3_knn
OPT = -O2 -std=c++17 -Wall -Wno-sign-compare
COMUN = $(P3)/mnist.cc $(P3)/sample.cc $(P3)/crossValidation.cc

ref: build/knn_p3_seq
build/knn_p3_seq: $(P3)/main_seq.cc $(P3)/knn.cc $(COMUN)
	@mkdir -p build
	$(CXX) $(OPT) -I$(P3) -o $@ $(P3)/main_seq.cc $(P3)/knn.cc $(COMUN)

.PHONY: ref
```
⚠️ Las líneas de la receta (la que empieza por `$(CXX)` y la de `@mkdir`) tienen que empezar por un
**tabulador**, no por espacios. Si no, `make` da `missing separator`.

> **¿Por qué no `CXX ?= g++`?** Porque `make` ya define `CXX` por defecto (`c++`), así que `?=` nunca la
> cambiaría y en Mac acabarías usando clang, sin OpenMP. `$(origin CXX)` vale `default` cuando no la has
> puesto tú.

| 🍎 Mac | 🐧 Linux |
|---|---|
| `rm build/knn_p3_seq && make ref` | igual |

✅ **Comprobación:** en el Mac, `make` imprime la línea de compilación **empezando por `g++-16`**; en Linux,
por `g++`. Después, `cd build && ./knn_p3_seq 2000 10000 500 1 10 5 | tr '\r' '\n' | grep "^Best"` vuelve a
dar `Best k: 4`.

---

## Paso 8: Python con matplotlib (para las gráficas de la Tarea 3)

| 🍎 Mac | 🐧 Linux |
|---|---|
| `python3 -m venv ~/venv-p4` | `sudo apt install python3-matplotlib` |
| `~/venv-p4/bin/pip install matplotlib` | (o, sin sudo: `python3 -m venv ~/venv-p4 && ~/venv-p4/bin/pip install matplotlib`) |
| Para usarlo: `~/venv-p4/bin/python scripts/graficas.py` | `python3 scripts/graficas.py` |

> En Mac, `pip3 install --user matplotlib` falla con `error: externally-managed-environment` (comprobado):
> el Python de Homebrew no deja instalar paquetes fuera de un entorno virtual. Por eso se usa `venv`.

✅ **Comprobación:** `~/venv-p4/bin/python -c "import matplotlib; print(matplotlib.__version__)"` (🍎) o
`python3 -c "import matplotlib; print(matplotlib.__version__)"` (🐧) imprime una versión, por ejemplo `3.x.x`.

---

## Paso 9: anotar lo de OpenCV para la memoria

El enunciado habla de OpenCV, pero `knn2` **no lo usa** (lo dice `prac3_knn/README`: *"No OpenCV or OpenMP is
needed"*). Frase para la memoria:
> "La versión del código utilizada (`knn2`) implementa su propio cargador de MNIST y el redimensionado de
> imágenes sin OpenCV. Ninguna biblioteca del proyecto crea hilos internos, así que todo el paralelismo
> medido es el introducido con OpenMP."

✅ **Comprobación:** `grep -ri opencv prac3_knn/*.cc prac3_knn/*.h` no devuelve **nada** (igual en Mac y en Linux).

---

## Resumen: comprobación final del paso 0

Ejecuta esto desde `~/flik4-lunes`. Si todo sale como en la columna de la derecha, el paso 0 está terminado:

| Comando (🍎 Mac; en 🐧 Linux cambia `g++-16` por `g++`) | Debe salir |
|---|---|
| `ls prac3_knn \| wc -l` | `17` |
| `ls build/train build/test` | los 4 ficheros `*-ubyte` |
| `make ref` | `make: Nothing to be done for 'ref'.` (ya estaba compilado), o la línea de compilación empezando por `g++-16`/`g++` |
| `cd build && ./knn_p3_seq 2000 10000 500 1 10 5 \| tr '\r' '\n' \| grep -E "^Best\|^Test acc"; cd ..` | `Best k: 4` y `Test accuracy: 0.948` |
| `OMP_NUM_THREADS=4 ./build/hola \| wc -l` | `4` |
| `cat .gitignore` | `build/  *.o  gmon.out  .DS_Store` |

**Siguiente:** [6. Tarea 0](06_tarea0.md).
