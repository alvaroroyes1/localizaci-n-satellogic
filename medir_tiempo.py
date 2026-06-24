import argparse
import time

import cv2
import numpy as np

from detector import MENSAJES_CODIGO, _localizar_objetivo


def entero_positivo(valor):
    try:
        numero = int(valor)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("debe ser un entero positivo") from exc

    if numero <= 0:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return numero


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mide solo el tiempo de localizacion del objetivo."
    )
    parser.add_argument(
        "--pattern",
        default="patron.bmp",
        help="ruta a la imagen patron",
    )
    parser.add_argument(
        "--image",
        default="imagen.tif",
        help="ruta a la imagen donde se busca el patron",
    )
    parser.add_argument(
        "--runs",
        type=entero_positivo,
        default=100,
        help="cantidad de iteraciones medidas",
    )
    parser.add_argument(
        "--warmup",
        type=entero_positivo,
        default=10,
        help="cantidad de iteraciones de calentamiento",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    patron_gray = cv2.imread(args.pattern, cv2.IMREAD_GRAYSCALE)
    imagen_gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if patron_gray is None or imagen_gray is None:
        print("No se pudo cargar patron.bmp o imagen.tif")
        return 1

    codigo = None
    puntos = None

    for _ in range(args.warmup):
        codigo, puntos = _localizar_objetivo(
            patron_gray, imagen_gray, factor_epsilon=0.1
        )

    tiempos_ms = []
    for _ in range(args.runs):
        inicio = time.perf_counter()
        codigo, puntos = _localizar_objetivo(
            patron_gray, imagen_gray, factor_epsilon=0.1
        )
        fin = time.perf_counter()
        tiempos_ms.append((fin - inicio) * 1000.0)

    tiempos = np.array(tiempos_ms, dtype=np.float64)
    promedio = float(np.mean(tiempos))
    mediana = float(np.median(tiempos))
    minimo = float(np.min(tiempos))
    maximo = float(np.max(tiempos))
    percentil_95 = float(np.percentile(tiempos, 95))
    significado = MENSAJES_CODIGO.get(codigo, "codigo desconocido")
    cumple = promedio <= 100.0

    print(f"Runs medidos: {args.runs}")
    print(f"Warmup: {args.warmup}")
    print(f"Promedio: {promedio:.3f} ms")
    print(f"Mediana: {mediana:.3f} ms")
    print(f"Minimo: {minimo:.3f} ms")
    print(f"Maximo: {maximo:.3f} ms")
    print(f"Percentil 95: {percentil_95:.3f} ms")
    print(f"Codigo ultima ejecucion: {codigo}")
    print(f"Significado: {significado}")
    print(f"Puntos ultima ejecucion: {puntos if puntos is not None else None}")
    print(f"Cumple 100 ms por promedio: {'si' if cumple else 'no'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
