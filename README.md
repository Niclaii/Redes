# Clasificación federada de diabetes

Tres clientes entrenan una red neuronal PyTorch cada uno. Al final de cada ronda, envían los
parámetros `float32` al coordinador C++ mediante TCP. El coordinador espera a los tres clientes,
calcula el promedio aritmético y lo devuelve a todos.

El proyecto usa `data/synthetic_diabetes_dataset_10000-v2.csv` y la columna `Diagnosis` por defecto.
Cada equipo necesita una copia del proyecto y del mismo archivo CSV.

## Requisitos

- Python 3.10 o posterior.
- CMake 3.18 o posterior.
- Un compilador compatible con C++17.
- Conexión entre las máquinas por una misma red local o red virtual compartida.

## Descargar el proyecto

Si todavía no tienes una copia, ejecuta en cada máquina:

```text
git clone https://github.com/Niclaii/Redes.git
cd Redes
```

Si ya tienes el repositorio, entra a su carpeta y actualízalo con `git pull`.

## Instalación y compilación en Windows

Instala Python 3.10 o posterior, CMake 3.18 o posterior y Visual Studio Build Tools con el
componente **Desarrollo para escritorio con C++**. Abre PowerShell para desarrolladores de Visual
Studio y, desde la carpeta del proyecto, ejecuta:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$pybindDir = & .\.venv\Scripts\python.exe -m pybind11 --cmakedir
cmake -S . -B build -A x64 "-Dpybind11_DIR=$pybindDir"
cmake --build build --config Release
```

El servidor queda en `build\Release\coordinator_server.exe`. Python carga el módulo cliente
`federated_client` desde `build\Release`.

## Instalación y compilación en Linux

En Ubuntu o Debian, instala las herramientas del sistema. Comprueba que las versiones de Python y
CMake cumplan los requisitos anteriores:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-dev build-essential cmake
python3 --version
cmake --version
```

Desde la carpeta del proyecto, crea el entorno Python, instala las dependencias y compila ambos
componentes:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r requirements.txt
python -m pip install pybind11
PYBIND11_CMAKE_DIR="$(python -m pybind11 --cmakedir)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$PYBIND11_CMAKE_DIR"
cmake --build build --config Release
```

El servidor queda en `build/Release/coordinator_server`. Python carga `federated_client` desde
`build/Release`.

Si CMake informa que no encuentra `pybind11Config.cmake`, confirma que el entorno virtual esté
activo, instala PyBind11 en ese entorno y vuelve a configurar el proyecto:

```bash
source .venv/bin/activate
python -m pip install pybind11
PYBIND11_CMAKE_DIR="$(python -m pybind11 --cmakedir)"
test -f "$PYBIND11_CMAKE_DIR/pybind11Config.cmake"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$PYBIND11_CMAKE_DIR"
cmake --build build --config Release
```

La red se entrena en CPU; no se necesita instalar CUDA. PyTorch publica el comando para elegir la
compilación CPU en su [guía oficial de instalación](https://pytorch.org/get-started/locally/).

Si `pip` muestra `Errno 122: Disk quota exceeded`, limpia su caché y revisa el espacio y la cuota de
tu usuario:

```bash
python -m pip cache purge
df -h ~
df -ih ~
quota -s
```

Si la cuota sigue agotada aunque el disco muestre espacio libre, aumenta la cuota o amplía el disco
virtual y la partición de Linux. Después vuelve a instalar PyTorch con el comando CPU anterior.

## Preparar las máquinas virtuales

El servidor no cuenta como uno de los tres clientes: espera exactamente tres conexiones de
clientes. Si solo tienes tres VM, puedes ejecutar el servidor y el cliente 0 en la VM 1; las VM 2 y
3 ejecutan los clientes 1 y 2. También puedes usar una cuarta máquina exclusivamente para el
servidor.

Configura las tres VM en modo puente o con el mismo conmutador/red virtual compartida. El modo NAT
aislado de cada VM normalmente no permite conexiones entre ellas. Todas deben tener el mismo CSV y
usar el mismo `--target`, `--seed`, arquitectura y número de rondas. El ID `--client-id` debe ser
único: 0, 1 o 2.

En la VM coordinadora, averigua la dirección IPv4 de la interfaz compartida:

- Windows: `ipconfig`.
- Linux: `ip -4 addr`.

En los ejemplos siguientes, sustituye `192.168.1.50` por esa dirección. `0.0.0.0` se usa solo para
que el servidor escuche en todas las interfaces; los clientes deben conectarse a la dirección IPv4
real de la VM coordinadora.

## Ejecutar en Windows

### Iniciar el coordinador

En una ventana de PowerShell de la VM 1:

```powershell
.\build\Release\coordinator_server.exe --host 0.0.0.0 --port 5000
```

Si el firewall bloquea la conexión, abre PowerShell como administrador en la VM coordinadora y
permite el puerto TCP desde la red local:

```powershell
New-NetFirewallRule -DisplayName "Redes TCP 5000" -Direction Inbound -Protocol TCP -LocalPort 5000 -RemoteAddress LocalSubnet -Action Allow
```

### Iniciar los clientes

En otra ventana de PowerShell de la VM 1, inicia el cliente 0 por loopback:

```powershell
.\.venv\Scripts\python.exe trainer.py --host 127.0.0.1 --port 5000 --client-id 0 --rounds 10
```

En la VM 2, inicia el cliente 1:

```powershell
.\.venv\Scripts\python.exe trainer.py --host 192.168.1.50 --port 5000 --client-id 1 --rounds 10
```

En la VM 3, inicia el cliente 2:

```powershell
.\.venv\Scripts\python.exe trainer.py --host 192.168.1.50 --port 5000 --client-id 2 --rounds 10
```

En las VM 2 y 3 usa la IPv4 de la VM 1; no uses `127.0.0.1`, que apunta a la propia máquina.

## Ejecutar en Linux

### Iniciar el coordinador

En una terminal de la VM 1:

```bash
./build/Release/coordinator_server --host 0.0.0.0 --port 5000
```

Si `ufw` está activo, permite TCP/5000 desde la subred compartida. Cambia `192.168.1.0/24` por la
subred real de tus VM:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 5000 proto tcp
```

### Iniciar los clientes

En otra terminal de la VM 1, inicia el cliente 0 por loopback:

```bash
.venv/bin/python trainer.py --host 127.0.0.1 --port 5000 --client-id 0 --rounds 10
```

En la VM 2, inicia el cliente 1:

```bash
.venv/bin/python trainer.py --host 192.168.1.50 --port 5000 --client-id 1 --rounds 10
```

En la VM 3, inicia el cliente 2:

```bash
.venv/bin/python trainer.py --host 192.168.1.50 --port 5000 --client-id 2 --rounds 10
```

Las VM remotas deben usar la IPv4 de la VM 1. No uses `127.0.0.1` desde las VM 2 y 3.

## Comprobar la conexión y el entrenamiento

Inicia primero el coordinador y después los tres clientes. El servidor mostrará tres conexiones y
`Ronda federada completada` al terminar cada ronda. Cada cliente mostrará el avance del
entrenamiento, la evaluación final y las rutas de `outputs/training_log.csv` y
`outputs/final_model.pt`.

Para revisar el puerto desde un cliente Windows, mientras el servidor está activo:

```powershell
Test-NetConnection 192.168.1.50 -Port 5000
```

Debe aparecer `TcpTestSucceeded : True`. En Linux puedes usar `nc -vz 192.168.1.50 5000` si tienes
instalado Netcat.

Si el servidor no avanza, confirma que los tres clientes estén ejecutándose. Si un cliente no se
conecta, revisa que el servidor esté activo, que la IP sea la de la VM coordinadora y que TCP/5000
esté permitido por el firewall y la red virtual.

`--local-only` simula las tres redes en un único proceso sin usar el servidor; no lo uses para la
ejecución entre VM. La evaluación calcula pérdida, accuracy, precision, recall y F1 para la clase
positiva 1.
