# Clasificación federada de diabetes

Tres laptops entrenan una red PyTorch MLP cada una. En cada ronda, las tres
envían sus parámetros float32 al coordinador C++ por TCP; el coordinador espera
a los tres clientes, calcula el promedio aritmético y lo devuelve a todos.
Por defecto se usa `data/synthetic_diabetes_dataset_10000-v2.csv` y la etiqueta
`Diagnosis`. Se puede cambiar con `--csv` y `--target`.

## Requisitos y compilación

- Python 3.10 o posterior.
- CMake 3.18 o posterior y compilador C++17. En Windows: Visual Studio con el
  componente de desarrollo de C++.

En cada laptop, desde esta carpeta del proyecto:

```powershell
python -m pip install -r requirements.txt
$pybindDir = python -m pybind11 --cmakedir
cmake -S . -B build -A x64 "-Dpybind11_DIR=$pybindDir"
cmake --build build --config Release
```

El servidor solamente necesita el ejecutable `coordinator_server.exe`; los
tres clientes Python necesitan también la extensión `federated_client` que se
compila con esos comandos.

## Ejecución en la red local

Las tres laptops deben tener el mismo CSV y usar iguales `--target` y `--seed`.
El programa crea una partición de prueba del 10% y separa el conjunto de
entrenamiento en tres particiones iguales. `--client-id` selecciona cuál usa
cada laptop, así cada una entrena una única red. Esta configuración requiere
copiar el CSV en las tres máquinas; no se deben usar datos diferentes sin
coordinar también el preprocesamiento y el esquema de características.

1. En la laptop coordinadora, averigua su IPv4 local con `ipconfig` y permite
   TCP entrante por el puerto 5000 en el firewall. Luego inicia:

   ```powershell
   .\build\Release\coordinator_server.exe --host 0.0.0.0 --port 5000
   ```

2. En cada laptop cliente, ejecuta el entrenamiento usando la IPv4 de la
   coordinadora. Inicia un proceso con cada ID único `0`, `1` y `2`:

   ```powershell
   python trainer.py --host 192.168.1.20 --port 5000 --client-id 0 --rounds 10
   ```

   Sustituye `192.168.1.20` por la IPv4 real. En las otras laptops cambia
   `--client-id` a `1` y `2`. El servidor espera tres conexiones y se mantiene
   activo durante las rondas; los tres clientes deben usar el mismo número de
   rondas, semilla, arquitectura y columnas.

El cliente C++ abre una conexión persistente por laptop. El servidor alinea las
contribuciones por ronda, comprueba que los tres IDs sean distintos, promedia
los parámetros y devuelve el modelo promedio a cada cliente. Cada proceso
Python aplica el promedio antes de comenzar la ronda siguiente. Los resultados
locales se guardan en `outputs/training_log.csv` y `outputs/final_model.pt`.

`--local-only` simula las tres redes en una sola máquina sin conectarse al
servidor. La evaluación utiliza la partición de prueba y calcula pérdida,
accuracy, precision, recall y F1 para la clase positiva 1.
