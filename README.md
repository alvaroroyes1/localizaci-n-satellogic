# Detector de cuarto de circulo

Proyecto en Python para localizar en una imagen los tres extremos de un cuarto de
circulo usando una imagen patron.

La API publica recibe las rutas al patron y a la imagen donde se busca el objeto:

```python
from detector import detectar_objetivo

codigo, puntos = detectar_objetivo("patron.bmp", "imagen.tif")
```

Si la deteccion es exitosa, `codigo` vale `0` y `puntos` contiene tres tuplas
`(x, y)` en coordenadas de la imagen original. Si falla, `codigo` es distinto de
`0` y `puntos` vale `None`.

## Instalacion

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Con los nombres por defecto de la consigna:

```bash
python3 main.py
```

Con rutas explicitas:

```bash
python3 main.py --pattern patron.bmp --image imagen.tif
```

La salida incluye el codigo devuelto, su significado y los puntos detectados si
existen.

## Medicion de tiempo

```bash
python3 medir_tiempo.py --pattern patron.bmp --image imagen.tif --runs 100 --warmup 10
```

`medir_tiempo.py` carga las imagenes una sola vez antes del cronometro. La
medicion incluye unicamente la llamada a `_localizar_objetivo(...)`, no incluye
`cv2.imread`, impresiones, guardado de imagenes ni ventanas de OpenCV.

## Ejecucion con Docker

Construir la imagen:

```bash
docker build -t detector-cuarto-circulo .
```

Ejecutar deteccion normal:

```bash
docker run --rm detector-cuarto-circulo
```

Ejecutar con limite de 4 GB de RAM y 1 CPU logica:

```bash
docker run --rm --memory=4g --cpus=1 detector-cuarto-circulo
```

Medir tiempo de localizacion dentro del contenedor:

```bash
docker run --rm --memory=4g --cpus=1 detector-cuarto-circulo \
    python medir_tiempo.py --pattern patron.bmp --image imagen.tif --runs 100 --warmup 10
```

Medir memoria pico aproximada:

```bash
docker run --rm --memory=4g --cpus=1 detector-cuarto-circulo \
    /usr/bin/time -v python medir_tiempo.py --pattern patron.bmp --image imagen.tif --runs 100 --warmup 10
```

La medicion con Docker permite verificar ejecucion en un entorno limitado a 4 GB
de RAM y 1 CPU logica. Esta prueba no reemplaza una medicion en hardware ARMv7
real si Docker se ejecuta sobre una maquina x86/x64.

## Codigos de retorno

```text
0 = exito
1 = no se pudo cargar patron.bmp o imagen.tif
2 = entrada invalida
3 = no se encontraron pixeles/candidatos del objeto
4 = no se pudo obtener contorno
5 = no se obtuvieron exactamente 3 extremos
6 = el candidato encontrado no es compatible con el patron
```

## Formato de salida

Ejemplo exitoso:

```text
Codigo: 0
Significado: exito
Puntos: [(x1, y1), (x2, y2), (x3, y3)]
```

Ejemplo con error:

```text
Codigo: 1
Significado: no se pudo cargar patron.bmp o imagen.tif
Puntos: None
```
