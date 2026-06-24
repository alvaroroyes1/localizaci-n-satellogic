from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


CODIGO_EXITO = 0
CODIGO_ERROR_CARGA = 1
CODIGO_ENTRADA_INVALIDA = 2
CODIGO_SIN_CANDIDATOS = 3
CODIGO_SIN_CONTORNO = 4
CODIGO_EXTREMOS_INVALIDOS = 5
CODIGO_CANDIDATO_INCOMPATIBLE = 6
UMBRAL_SEGURO = 30
FACTOR_AREA_MIN = 0.5
FACTOR_AREA_MAX = 1.7

MENSAJES_CODIGO = {
    CODIGO_EXITO: "exito",
    CODIGO_ERROR_CARGA: "no se pudo cargar patron.bmp o imagen.tif",
    CODIGO_ENTRADA_INVALIDA: "entrada invalida",
    CODIGO_SIN_CANDIDATOS: "no se encontraron pixeles/candidatos del objeto",
    CODIGO_SIN_CONTORNO: "no se pudo obtener contorno",
    CODIGO_EXTREMOS_INVALIDOS: "no se obtuvieron exactamente 3 extremos",
    CODIGO_CANDIDATO_INCOMPATIBLE: "el candidato encontrado no es compatible con el patron",
}


def detectar_objetivo(path_patron: str, path_imagen: str, factor_epsilon: float = 0.1):
    """Carga las imagenes desde disco y detecta los tres extremos del objetivo."""
    factor = _validar_factor(factor_epsilon)
    if (
        factor is None
        or not isinstance(path_patron, str)
        or not path_patron.strip()
        or not isinstance(path_imagen, str)
        or not path_imagen.strip()
    ):
        return CODIGO_ENTRADA_INVALIDA, None

    patron_gray = cv2.imread(path_patron, cv2.IMREAD_GRAYSCALE)
    imagen_gray = cv2.imread(path_imagen, cv2.IMREAD_GRAYSCALE)

    if patron_gray is None or imagen_gray is None:
        return CODIGO_ERROR_CARGA, None

    return _localizar_objetivo(patron_gray, imagen_gray, factor)


def _localizar_objetivo(
    patron_gray: np.ndarray,
    imagen_gray: np.ndarray,
    factor_epsilon: float = 0.1,
):
    """Localiza el objetivo en imagen_gray, sin incluir lectura desde disco."""
    factor = _validar_factor(factor_epsilon)
    if (
        factor is None
        or not _es_imagen_gris_valida(patron_gray)
        or not _es_imagen_gris_valida(imagen_gray)
    ):
        return CODIGO_ENTRADA_INVALIDA, None

    umbral = estimar_umbral_desde_patron(patron_gray)
    patron_bin = _binarizar_patron(patron_gray)
    area_patron = int(cv2.countNonZero(patron_bin))
    if area_patron <= 0:
        return CODIGO_SIN_CANDIDATOS, None

    imagen_bin = _binarizar_con_umbral(imagen_gray, umbral)
    codigo_candidato, candidato = _obtener_candidato(imagen_bin, area_patron)
    if codigo_candidato != CODIGO_EXITO:
        return codigo_candidato, None

    x_min, y_min, ancho, alto, recorte = candidato
    if ancho <= 0 or alto <= 0:
        return CODIGO_SIN_CONTORNO, None

    contornos_info = cv2.findContours(
        recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contornos = contornos_info[0] if len(contornos_info) == 2 else contornos_info[1]
    if not contornos:
        return CODIGO_SIN_CONTORNO, None

    contorno = max(contornos, key=cv2.contourArea)
    perimetro = cv2.arcLength(contorno, True)
    if perimetro <= 0:
        return CODIGO_EXTREMOS_INVALIDOS, None

    for factor_actual in _factores_epsilon(factor):
        epsilon = factor_actual * perimetro
        aproximacion = cv2.approxPolyDP(contorno, epsilon, True)
        puntos_locales = aproximacion.reshape(-1, 2)

        if len(puntos_locales) == 3:
            puntos = [
                (int(x + x_min), int(y + y_min))
                for x, y in puntos_locales
            ]
            return CODIGO_EXITO, puntos

    return CODIGO_EXTREMOS_INVALIDOS, None


def _obtener_candidato(imagen_bin: np.ndarray, area_patron: int):
    codigo, candidato = _obtener_candidato_rapido(imagen_bin, area_patron)
    if codigo == CODIGO_EXITO:
        return codigo, candidato
    if codigo == CODIGO_SIN_CANDIDATOS:
        return codigo, None

    return _obtener_candidato_por_componentes(imagen_bin, area_patron)


def _obtener_candidato_rapido(imagen_bin: np.ndarray, area_patron: int):
    puntos_fg = cv2.findNonZero(imagen_bin)
    if puntos_fg is None:
        return CODIGO_SIN_CANDIDATOS, None

    area_fg = int(puntos_fg.shape[0])
    if not _area_compatible(area_fg, area_patron):
        return CODIGO_CANDIDATO_INCOMPATIBLE, None

    x_min, y_min, ancho, alto = cv2.boundingRect(puntos_fg)
    recorte = imagen_bin[y_min : y_min + alto, x_min : x_min + ancho]
    return CODIGO_EXITO, (x_min, y_min, ancho, alto, recorte)


def _obtener_candidato_por_componentes(imagen_bin: np.ndarray, area_patron: int):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        imagen_bin, connectivity=8
    )

    if num_labels <= 1:
        return CODIGO_SIN_CANDIDATOS, None

    areas = stats[1:, cv2.CC_STAT_AREA]
    labels_candidatos = np.flatnonzero(areas > 0) + 1
    if labels_candidatos.size == 0:
        return CODIGO_SIN_CANDIDATOS, None

    areas_candidatos = stats[labels_candidatos, cv2.CC_STAT_AREA].astype(np.float64)
    mejor_pos = int(np.argmin(np.abs(areas_candidatos - area_patron)))
    mejor_label = int(labels_candidatos[mejor_pos])
    mejor_area = float(areas_candidatos[mejor_pos])

    if not _area_compatible(mejor_area, area_patron):
        return CODIGO_CANDIDATO_INCOMPATIBLE, None

    x_min = int(stats[mejor_label, cv2.CC_STAT_LEFT])
    y_min = int(stats[mejor_label, cv2.CC_STAT_TOP])
    ancho = int(stats[mejor_label, cv2.CC_STAT_WIDTH])
    alto = int(stats[mejor_label, cv2.CC_STAT_HEIGHT])
    labels_recorte = labels[y_min : y_min + alto, x_min : x_min + ancho]
    recorte = ((labels_recorte == mejor_label).astype(np.uint8)) * 255

    return CODIGO_EXITO, (x_min, y_min, ancho, alto, recorte)


def _area_compatible(area_candidato: float, area_patron: int) -> bool:
    return FACTOR_AREA_MIN * area_patron <= area_candidato <= FACTOR_AREA_MAX * area_patron


def estimar_umbral_desde_patron(patron_gray: np.ndarray) -> int:
    """Estima un umbral fijo a partir del patron usando Otsu solo sobre el patron."""
    if not _es_imagen_gris_valida(patron_gray):
        return UMBRAL_SEGURO

    patron = _preparar_para_otsu(patron_gray)
    _, mascara = cv2.threshold(
        patron, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mascara = ((mascara > 0).astype(np.uint8)) * 255

    objeto = patron[mascara == 255]
    fondo = patron[mascara == 0]
    if objeto.size == 0 or fondo.size == 0:
        return UMBRAL_SEGURO

    intensidad_objeto = float(np.median(objeto))
    intensidad_fondo = float(np.median(fondo))
    if not np.isfinite(intensidad_objeto) or not np.isfinite(intensidad_fondo):
        return UMBRAL_SEGURO

    umbral = int((intensidad_fondo + intensidad_objeto) / 2.0)
    return int(np.clip(umbral, 1, 254))


def _validar_factor(factor_epsilon: float) -> Optional[float]:
    try:
        factor = float(factor_epsilon)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(factor) or factor <= 0:
        return None
    return factor


def _es_imagen_gris_valida(imagen: np.ndarray) -> bool:
    return isinstance(imagen, np.ndarray) and imagen.ndim == 2 and imagen.size > 0


def _binarizar_patron(imagen_gray: np.ndarray) -> np.ndarray:
    imagen = _preparar_para_otsu(imagen_gray)
    _, mascara = cv2.threshold(
        imagen, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mascara = ((mascara > 0).astype(np.uint8)) * 255

    pixeles_blancos = int(cv2.countNonZero(mascara))
    if pixeles_blancos > mascara.size // 2:
        mascara = cv2.bitwise_not(mascara)

    return mascara


def _binarizar_con_umbral(imagen_gray: np.ndarray, umbral: int) -> np.ndarray:
    return cv2.inRange(imagen_gray, int(umbral) + 1, 255)


def _preparar_para_otsu(imagen_gray: np.ndarray) -> np.ndarray:
    if imagen_gray.dtype in (np.uint8, np.uint16):
        return imagen_gray

    minimo = float(np.min(imagen_gray))
    maximo = float(np.max(imagen_gray))
    if minimo == maximo:
        return np.zeros(imagen_gray.shape, dtype=np.uint8)

    normalizada = (imagen_gray.astype(np.float32) - minimo) * (255.0 / (maximo - minimo))
    return normalizada.astype(np.uint8)


def _factores_epsilon(factor_epsilon: float) -> list[float]:
    factores = []
    for factor in [factor_epsilon, 0.08, 0.09, 0.11, 0.12]:
        if not any(np.isclose(factor, usado) for usado in factores):
            factores.append(float(factor))
    return factores
