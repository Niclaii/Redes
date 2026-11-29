# Clasificación federada de diabetes

Implementación inicial con tres redes PyTorch tipo MLP (16 neuronas ocultas) y
un coordinador C++ que recibe sus parámetros float32 por TCP, valida la ronda
y devuelve el promedio aritmético. Por defecto usa el archivo
`data/synthetic_diabetes_dataset_10000-v2.csv` y la etiqueta `Diagnosis`; se
pueden cambiar con `--csv` y `--target`. El formato se describe en
`data/README.md`.

## Requisitos

- Python 3.10 o posterior y las dependencias de `requirements.txt`.
- CMake 3.18 o posterior y un compilador C++17 (en Windows, Visual Studio con
  el componente de desarrollo de C++).

Desde esta carpeta:

```powershell
python -m pip install -r requirements.txt
$pybindDir = python -m pybind11 --cmakedir
cmake -S . -B build -A x64 "-Dpybind11_DIR=$pybindDir"
cmake --build build --config Release
```

## Ejecutar

En una terminal inicia el coordinador:

```powershell
build\Release\coordinator_server.exe --host 127.0.0.1 --port 5000
```

En otra terminal, con el CSV preparado:

```powershell
python trainer.py --rounds 10
```

Con el CSV actual, la partición queda en 9000 filas de entrenamiento (3000 por
red) y 1000 de prueba. Para usar otro archivo:

```powershell
python trainer.py --csv data\otro_dataset.csv --target Diagnosis --rounds 10
```

La partición de prueba contiene aproximadamente el 10% de los datos. El tamaño
de entrenamiento se ajusta hacia abajo al múltiplo de tres más cercano para
crear tres particiones de entrenamiento iguales. La prueba se mantiene en
Python y no se envía al coordinador. Cada ronda entrena una época local por
red; los valores iniciales son batch de 1 y una época, ajustables con
`--batch-size` y `--local-epochs`. Los resultados se guardan en
`outputs/training_log.csv` y `outputs/final_model.pt`.

`--local-only` permite recorrer el flujo de entrenamiento y promediar en el
mismo proceso sin TCP, útil mientras se prepara la compilación del coordinador.

## Flujo de una ronda

Las tres redes parten de los mismos parámetros. Cada una entrena con su propia
partición y entrega sus parámetros entrenables al cliente C++ enlazado con
PyBind11. El cliente abre una conexión TCP persistente al coordinador y usa los
mensajes M1–M6 descritos en el documento de arquitectura. PyBind11 solo conecta
Python con el cliente C++; los mensajes entre cliente y coordinador viajan por
TCP. El coordinador valida nombres, formas y tipos, promedia cada parámetro y
devuelve el conjunto completo antes de que Python actualice las tres redes.
El optimizador y su estado permanecen locales y se reinician al inicio de cada
ronda. La evaluación final calcula pérdida, accuracy, precision, recall y F1
para la clase positiva 1.

El protocolo usa cabecera de 1 byte de tipo y 4 bytes de longitud little-endian.
Los tensores iniciales se envían como float32 little-endian. Los mensajes de
error M6 no producen una actualización parcial en Python.
