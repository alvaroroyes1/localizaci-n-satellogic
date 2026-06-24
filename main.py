import argparse

import cv2

from detector import MENSAJES_CODIGO, detectar_objetivo, estimar_umbral_desde_patron


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detecta los tres extremos de un cuarto de circulo."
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
        "--show-threshold",
        action="store_true",
        help="imprime el umbral estimado desde el patron",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.show_threshold:
        patron_gray = cv2.imread(args.pattern, cv2.IMREAD_GRAYSCALE)
        umbral = estimar_umbral_desde_patron(patron_gray)
        print(f"Umbral estimado: {umbral}")

    codigo, puntos = detectar_objetivo(args.pattern, args.image)
    significado = MENSAJES_CODIGO.get(codigo, "codigo desconocido")

    print(f"Codigo: {codigo}")
    print(f"Significado: {significado}")
    print(f"Puntos: {puntos if puntos is not None else None}")

    return codigo


if __name__ == "__main__":
    raise SystemExit(main())
