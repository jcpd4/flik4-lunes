#!/usr/bin/env python3
"""Practica 4 - Graficas y tablas a partir de resultados/omp.csv y resultados/mpi_local.csv.

Uso:  python3 scripts/graficas.py        (necesita matplotlib: pip install --user matplotlib)
Salida: graficas/*.png y resultados/tablas.md

Para cada configuracion se usa la MEDIANA de las repeticiones y se indica
la variabilidad como (max - min) / mediana.
"""
import csv
import math
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAIZ, "resultados")
GRA = os.path.join(RAIZ, "graficas")
os.makedirs(GRA, exist_ok=True)


def leer(nombre):
    ruta = os.path.join(RES, nombre)
    if not os.path.exists(ruta):
        print(f"(no existe {nombre}, se omite)")
        return []
    with open(ruta) as f:
        return list(csv.DictReader(f))


def resumen(valores):
    med = st.median(valores)
    var = (max(valores) - min(valores)) / med * 100 if med > 0 else 0.0
    return med, var


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(os.path.join(GRA, nombre), dpi=130)
    plt.close(fig)
    print(f"-> graficas/{nombre}")


omp = leer("omp.csv")
mpi = leer("mpi_local.csv")
md = ["# Tablas generadas por scripts/graficas.py\n",
      "Mediana de las repeticiones; *var* = (máx − mín) / mediana.\n"]

# ------------------------------------------------------------------ escalado
esc = [r for r in omp if r["parte"] == "escalado"]
if esc:
    t = defaultdict(list)
    for r in esc:
        t[(r["version"], int(r["hilos"]), int(r["nCV"]))].append(float(r["t_total"]))
    T = {k: resumen(v) for k, v in t.items()}
    ncvs = sorted({k[2] for k in T})
    hilos = sorted({k[1] for k in T if k[0] != "secuencial"})
    tseq = {n: T[("secuencial", 1, n)][0] for n in ncvs if ("secuencial", 1, n) in T}

    md.append("\n## Tarea 3: tiempos, speed-up y eficiencia\n")
    md.append("| nCV | Versión | Hilos | T (s) | var | Speed-up | Eficiencia |\n|---|---|---|---|---|---|---|\n")
    for n in ncvs:
        if n in tseq:
            md.append(f"| {n} | secuencial | 1 | {tseq[n]:.3f} | {T[('secuencial', 1, n)][1]:.0f} % | 1,00 | 1,00 |\n")
        for v in ("bucles", "tareas"):
            for h in hilos:
                if (v, h, n) in T and n in tseq:
                    tp, var = T[(v, h, n)]
                    s = tseq[n] / tp
                    md.append(f"| {n} | {v} | {h} | {tp:.3f} | {var:.0f} % | {s:.2f} | {s / h:.2f} |\n")

    for nombre, f_y, ylab in (("tiempo", lambda n, tp, h: tp, "tiempo (s)"),
                              ("speedup", lambda n, tp, h: tseq[n] / tp, "speed-up"),
                              ("eficiencia", lambda n, tp, h: tseq[n] / tp / h, "eficiencia")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, v in zip(axs, ("bucles", "tareas")):
            for n in ncvs:
                xs = [h for h in hilos if (v, h, n) in T and n in tseq]
                ax.plot(xs, [f_y(n, T[(v, h, n)][0], h) for h in xs], marker="o", label=f"nCV={n}")
            if nombre == "tiempo":
                for n in ncvs:
                    if n in tseq:
                        ax.axhline(tseq[n], ls=":", lw=0.8, color="gray")
            if nombre == "speedup":
                ax.plot(hilos, hilos, ls=":", color="gray", label="ideal S=p")
                if v == "tareas":
                    ax.plot(hilos, [50 / math.ceil(50 / h) for h in hilos], ls="--", color="black",
                            label="cota 50/⌈50/p⌉ (ajuste)")
            if nombre == "eficiencia":
                ax.axhline(1, ls=":", color="gray")
            ax.set_title(v)
            ax.set_xlabel("hilos (p)")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Tarea 3 - {ylab} frente a nº de hilos")
        guardar(fig, f"t3_{nombre}.png")

    # Bucles vs tareas en la talla mayor
    n = ncvs[-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for v, m in (("bucles", "o"), ("tareas", "s")):
        xs = [h for h in hilos if (v, h, n) in T]
        ax.plot(xs, [tseq[n] / T[(v, h, n)][0] for h in xs], marker=m, label=v)
    ax.plot(hilos, hilos, ls=":", color="gray", label="ideal")
    ax.set_xlabel("hilos (p)"); ax.set_ylabel("speed-up"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Bucles vs tareas (nCV={n})")
    guardar(fig, "t3_bucles_vs_tareas.png")

    # Sobrecoste de OpenMP con 1 hilo
    md.append("\n### Sobrecoste de OpenMP con 1 hilo (T(1 hilo) / T secuencial)\n\n| nCV | bucles | tareas |\n|---|---|---|\n")
    for n in ncvs:
        if n in tseq:
            b = T.get(("bucles", 1, n), (float("nan"),))[0] / tseq[n]
            ta = T.get(("tareas", 1, n), (float("nan"),))[0] / tseq[n]
            md.append(f"| {n} | {b:.3f} | {ta:.3f} |\n")


def barras(parte, clave, titulo, fichero, etiqueta):
    filas = [r for r in omp if r["parte"] == parte]
    if not filas:
        return
    t = defaultdict(list)
    for r in filas:
        t[clave(r)].append(float(r["t_total"]))
    claves = list(dict.fromkeys(clave(r) for r in filas))
    meds = [resumen(t[c]) for c in claves]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(claves)), 4))
    ax.bar(range(len(claves)), [m[0] for m in meds],
           yerr=[[m[0] - min(t[c]) for m, c in zip(meds, claves)], [max(t[c]) - m[0] for m, c in zip(meds, claves)]],
           capsize=4, color="#4C72B0")
    ax.set_xticks(range(len(claves)))
    ax.set_xticklabels(claves, rotation=20)
    ax.set_ylabel("tiempo total (s)")
    ax.set_title(titulo)
    ax.grid(axis="y", alpha=0.3)
    guardar(fig, fichero)
    md.append(f"\n## {titulo}\n\n| {etiqueta} | T (s) | var |\n|---|---|---|\n")
    for c, m in zip(claves, meds):
        md.append(f"| {c} | {m[0]:.3f} | {m[1]:.0f} % |\n")


h_sched = next((r["hilos"] for r in omp if r["parte"] == "schedule"), "?")
n_fijo = next((r["nCV"] for r in omp if r["parte"] in ("schedule", "sync", "grain")), "?")
barras("schedule", lambda r: r["schedule"], f"Tarea 1 - schedule (bucles, {h_sched} hilos, nCV={n_fijo})",
       "t1_schedule.png", "schedule")
barras("sync", lambda r: r["version"], f"Tarea 1 - reduction / atomic / critical / distancias (nCV={n_fijo})",
       "t1_sync.png", "variante")
barras("grain", lambda r: r["schedule"], f"Tarea 2 - grainsize del taskloop del test (nCV={n_fijo})",
       "t2_grain.png", "grainsize")

# ------------------------------------------------------------------ MPI vs OpenMP
if mpi and esc:
    tm = defaultdict(list)
    for r in mpi:
        tm[(r["modo"], int(r["P"]), int(r["nCV"]))].append(float(r["t_total"]))
    TM = {k: resumen(v)[0] for k, v in tm.items()}
    n = max(k[2] for k in TM)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    pares = (("bucles", "datos"), ("tareas", "tareas"))
    for (vo, vm), m in zip(pares, ("o", "s")):
        xs = [h for h in hilos if (vo, h, n) in T]
        axs[0].plot(xs, [T[(vo, h, n)][0] for h in xs], marker=m, label=f"OpenMP {vo}")
        xm = sorted(p for (mo, p, nn) in TM if mo == vm and nn == n)
        axs[0].plot(xm, [TM[(vm, p, n)] for p in xm], marker=m, ls="--", label=f"MPI {vm}")
        base_o = T.get((vo, 1, n), (None,))[0]
        base_m = TM.get((vm, 1, n)) or TM.get(("datos", 1, n))
        if base_o:
            axs[1].plot(xs, [base_o / T[(vo, h, n)][0] for h in xs], marker=m, label=f"OpenMP {vo}")
        if base_m:
            axs[1].plot(xm, [base_m / TM[(vm, p, n)] for p in xm], marker=m, ls="--", label=f"MPI {vm}")
    axs[0].set_title(f"Tiempo absoluto (nCV={n})"); axs[0].set_ylabel("tiempo (s)")
    axs[1].plot(hilos, hilos, ls=":", color="gray", label="ideal")
    axs[1].set_title("Escalabilidad: speed-up respecto a su propia versión con 1 hilo/proceso")
    axs[1].set_ylabel("speed-up relativo")
    for ax in axs:
        ax.set_xlabel("hilos / procesos (p)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    guardar(fig, "t4_mpi_vs_omp.png")

    md.append(f"\n## Tarea 4: MPI vs OpenMP en el mismo ordenador (nCV={n})\n\n"
              "| p | OpenMP bucles | MPI datos | OpenMP tareas | MPI tareas |\n|---|---|---|---|---|\n")
    for h in hilos:
        f = lambda d, k: f"{d[k]:.3f}" if k in d else "—"  # noqa: E731
        To = {k: v[0] for k, v in T.items()}
        md.append(f"| {h} | {f(To, ('bucles', h, n))} | {f(TM, ('datos', h, n))} | "
                  f"{f(To, ('tareas', h, n))} | {f(TM, ('tareas', h, n))} |\n")

with open(os.path.join(RES, "tablas.md"), "w") as f:
    f.writelines(md)
print("-> resultados/tablas.md")
