# UAV Autónomo 6-DoF en Unity 6 ML-Agents: Benchmark RL y Parallel Q-Learning (PQL)

> **Autores:** Luis Daniel Reyes Rodriguez · Alejandro Jose Falla Melendez  
> **Motor:** Unity 6 (`6000.6.4f1`, URP `17.6.0`, `com.unity.ml-agents` `4.1.0`, `Unity.InferenceEngine` `2.6.1`)  
> **Backend RL:** Python `3.10.12` · PyTorch `2.2.2+cu121` · ML-Agents `1.1.0`

Repositorio reproducible del gemelo digital de un cuadricóptero 6-DoF en **Unity 6**, que incluye:
- Escenas de entrenamiento visual (`SampleScene.unity`, 4 arenas 2×2) y entrenamiento *headless* masivo (`HeadlessTrainingScene.unity`, 16 arenas por proceso × 4 procesos = **64 drones en paralelo**).
- Comparativa controlada de **5 algoritmos de RL** (`PPO Base`, `SAC`, `PPO + ICM`, `PPO + RND` y **Parallel Q-Learning (`PQL`)**) evaluados en **5 semillas independientes** (`42, 101, 202, 303, 404`) a `500,000` pasos cada corrida (`25` corridas totales).
- Modelos neuronales preentrenados listos para inferencia nativa en formato **ONNX** (`Assets/*.onnx`).
- Puente **MCP** (`UnityMcpBridge.cs` + `unity_mcp_server.py`) para automatización programática de escenas desde Python/JSON-RPC.
- Datos consolidados en `data/*.csv` y scripts para regenerar las figuras comparativas.

---

## Resumen de Resultados (64 drones *headless*, 5 semillas × 500k pasos)

| Método | `R_final` (μ ± σ) | IC 95 % (`R_final`) | `R_máx` (μ ± σ) | Cruce `R > 0` | FPS (pasos/s) | Tiempo (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PPO Base** | `+12.14 ± 3.70` | `±4.60` | `+12.35 ± 3.84` | `220.0k ± 54.2k` | `1,134.5 ± 37.7` | `7.35 ± 0.24` |
| **SAC** | `+24.45 ± 24.62` | `±30.57` | `+32.11 ± 15.87` | `315.0k ± 57.6k` | `309.3 ± 26.0` | `27.08 ± 2.17` |
| **Curiosity (ICM)** | `+7.96 ± 5.11` | `±6.34` | `+8.11 ± 4.97` | `285.0k ± 94.5k` | `894.5 ± 86.4` | `9.39 ± 1.02` |
| **RND** | `+7.07 ± 6.50` | `±8.07` | `+7.49 ± 7.08` | `320.0k ± 109.5k` | `1,122.3 ± 48.7` | `7.44 ± 0.33` |
| **PQL (Propuesto)** | **`+26.07 ± 2.01`** | **`±2.50`** | `+31.63 ± 3.42` | **`50.0k ± 0.0k`** | **`1,383.3 ± 36.6`** | **`6.03 ± 0.16`** |

---

## Estructura del Repositorio

```text
uav-rl-unity-pql/
├── Assets/
│   ├── Drone_PQL.onnx                    # Política PQL entrenada (con RunningMeanStd integrado)
│   ├── DroneNavigation.onnx              # Política PPO base / refinada
│   ├── Drone_SAC.onnx                    # Política SAC entrenada
│   ├── Drone_Curiosity.onnx              # Política PPO + ICM entrenada
│   ├── Drone_RND.onnx                    # Política PPO + RND entrenada
│   ├── DroneNavigation_*.onnx            # Checkpoints adicionales (500k estático / 2M interceptor)
│   ├── Editor/
│   │   ├── HeadlessTrainingBuilder.cs    # Generador de escena headless y compilador .exe (Tools menu)
│   │   └── UnityMcpBridge.cs             # Servidor HTTP local (:8080) para automatización MCP
│   ├── Scenes/
│   │   ├── SampleScene.unity             # Escena interactiva con 4 arenas paralelas (2x2)
│   │   └── HeadlessTrainingScene.unity   # Escena optimizada de 16 arenas sin renderizado
│   └── Scripts/Drone/
│       ├── DroneAgent.cs                 # Agente ML-Agents (observaciones, acciones [-1,1]^4, recompensas)
│       ├── DroneController.cs            # Dinámica 6-DoF, sustentación, torques y auto-leveling
│       ├── DroneFpvCamera.cs             # Cámara FPV (FOV 85°, tilt 20°) y 3ª persona (tecla C)
│       ├── DronePropeller.cs             # Animación de rotores (3000°/s)
│       ├── DroneTrainingHUD.cs           # Telemetría en pantalla durante simulación
│       └── MovingTarget.cs               # Comportamiento del objetivo móvil / dinámico
├── Packages/                             # Manifiesto y lock de paquetes Unity (ML-Agents, URP, InferenceEngine)
├── ProjectSettings/                      # Configuración de físicas, calidad, InputSystem y proyecto Unity 6
├── pql/                                  # Implementación propia de Parallel Q-Learning (PQL)
│   ├── buffers.py                        # Replay buffers residentes en VRAM y retornos n-step
│   ├── networks.py                       # Actor determinista, doble crítico Q1/Q2, RunningMeanStd y export ONNX
│   ├── trainer.py                        # Entrenador concurrente en 3 hilos (Actor, V-learner, P-learner)
│   └── vec_env.py                        # Envoltura vectorizada multi-proceso para Unity headless
├── configs_5seeds/                       # Configuraciones YAML para benchmark headless multi-semilla
│   ├── ppo_headless.yaml
│   ├── sac_headless.yaml
│   ├── icm_headless.yaml
│   └── rnd_headless.yaml
├── data/                                 # Resultados experimentales consolidados en CSV
│   ├── logs_detallados_5modelos_5seeds.csv
│   ├── resumen_5modelos_5seeds.csv
│   ├── logs_detallados_pql_5seeds.csv
│   ├── resumen_pql_5seeds.csv
│   ├── logs_detallados_benchmark_4metodos_2026-11-22.csv
│   └── resumen_tiempos_entrenamiento_2026-11-22.csv
├── scripts/
│   ├── generate_all_model_plots.py       # Genera curvas individuales (n=5) y comparativa superpuesta
│   └── generate_stacked_plots.py         # Genera panel comparativo del benchmark en editor
├── drone_config.yaml                     # Configuración base de PPO en editor
├── drone_comparative_config.yaml         # Configuración paralela de 4 métodos en editor
├── drone_config_refinement.yaml          # Configuración de refinamiento
├── train_pql_unity.py                    # CLI para entrenar PQL sobre Unity headless
├── run_pql_multiseed.py                  # Ejecuta y consolida las 5 semillas de PQL
├── run_baselines_multiseed.py            # Ejecuta y consolida las 5 semillas de PPO, SAC, ICM y RND
├── benchmark_headless.py                 # Prueba de rendimiento (pasos/s) de procesos headless paralelos
├── run_headless_training.ps1             # Script PowerShell para lanzar mlagents-learn en modo headless
├── unity_mcp_server.py                   # Servidor FastMCP (JSON-RPC) conectado a UnityMcpBridge.cs
├── requirements.txt
└── .gitignore
```

---

## Requisitos Previos

1. **Unity 6 (`6000.6.4f1`)** con soporte de compilación **Windows Build Support (IL2CPP o Mono)** para generar ejecutables *headless*.
2. **Python `3.10.x`** (recomendado `3.10.12` vía `conda` o `venv`).
3. **GPU NVIDIA con CUDA** (obligatorio para `PQL`, ya que los *replay buffers* residen en VRAM; probado en RTX 3060 Ti de 8 GB con `< 2.2 GB` de VRAM usada).

### Creación del entorno Python

```powershell
# 1. Crear y activar entorno Python 3.10 (ejemplo con conda)
conda create -n mlagents python=3.10.12 -y
conda activate mlagents

# 2. Instalar PyTorch con CUDA 12.1
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 3. Instalar dependencias del proyecto
pip install -r requirements.txt
```

---

## Guía de Replicación Paso a Paso

### Modo 1: Inferencia y prueba visual inmediata en Unity 6 (sin entrenar)

1. Abre **Unity Hub** → **Add** → selecciona la carpeta raíz clonada (`uav-rl-unity-pql`) con **Unity 6 (`6000.6.4f1`)**.
   > La primera apertura regenerará automáticamente `Library/` a partir de `Packages/manifest.json` y `ProjectSettings/`.
2. Abre `Assets/Scenes/SampleScene.unity`.
3. Presiona **Play** para observar los drones volando de forma autónoma con inferencia nativa ONNX (`Unity.InferenceEngine`, `< 1.2 ms/paso`).
4. **Atajos interactivos en Play Mode:**
   - Tecla **`C`**: alterna entre cámara frontal **FPV** (`FOV 85°`, `tilt 20°`) y **tercera persona**.
   - Control manual (**`Behavior Type = Heuristic Only`** en `BehaviorParameters`):
     - `Espacio` / `Shift`: empuje vertical (Throttle)
     - `W` / `S`: cabeceo (Pitch)
     - `A` / `D`: alabeo (Roll)
     - `Q` / `E`: guiñada (Yaw)
5. Para probar otra política (`Drone_PQL.onnx`, `DroneNavigation.onnx`, `Drone_SAC.onnx`, `Drone_Curiosity.onnx`, `Drone_RND.onnx`), arrastra el asset `.onnx` deseado al campo **Model** del componente `BehaviorParameters` en cada `Drone_Agent`.

---

### Modo 2: Puente MCP con Unity Editor

`Assets/Editor/UnityMcpBridge.cs` levanta un servidor HTTP local en `http://localhost:8080` al abrir el Editor de Unity, y `unity_mcp_server.py` expone sus herramientas vía **FastMCP**:

```powershell
python unity_mcp_server.py
```

Endpoints principales disponibles en el menú `Tools` de Unity y en el servidor MCP: `/ping`, `/hierarchy`, `/logs`, `/play`, `/create_drone`, `/setup_environment`, `/setup_fpv_camera`, `/setup_parallel_training`, `/rebuild_all` y `/assign_trained_model`.

---

### Modo 3: Compilar el ejecutable Headless (16 arenas)

Para entrenar a alta velocidad sin renderizado gráfico (requerido para los Modos 4 y 5 en *headless*):

1. En Unity Editor ve al menú superior:
   **`Tools → Headless Training → Build Headless Exe (16 Arenas)`**
   *(Esto genera `Assets/Scenes/HeadlessTrainingScene.unity` y compila `Builds/DroneHeadless/DroneHeadless.exe`).*
2. Verifica el rendimiento de recolección paralela (`4 procesos × 16 arenas = 64 drones`):

```powershell
python benchmark_headless.py --num-envs 4 --steps 200 --time-scale 20
```

---

### Modo 4: Replicar entrenamiento con Parallel Q-Learning (PQL)

#### Corrida individual (con exportación automática a `Assets/Drone_PQL.onnx`)

```powershell
python train_pql_unity.py `
  --env Builds/DroneHeadless/DroneHeadless.exe `
  --num-envs 4 `
  --max-steps 500000 `
  --time-scale 20 `
  --seed 42 `
  --run-id pql_drone_s42 `
  --export-to-assets
```

#### Validación estadística completa (5 semillas: `42, 101, 202, 303, 404`)

```powershell
python run_pql_multiseed.py
```

Al finalizar, consolida las métricas en `data/logs_detallados_pql_5seeds.csv` y `data/resumen_pql_5seeds.csv`, valida el grafo ONNX y exporta la mejor política a `Assets/Drone_PQL.onnx`.

---

### Modo 5: Replicar los algoritmos base (PPO, SAC, ICM, RND)

#### Benchmark comparativo multi-semilla en modo Headless (20 corridas: 4 métodos × 5 semillas)

```powershell
# Ejecuta PPO, SAC, ICM y RND en 5 semillas y consolida los 5 modelos (incluido PQL) en data/
python run_baselines_multiseed.py --consolidate
```

*(Si `mlagents-learn` no está en el `PATH` activo, define la variable de entorno `$env:MLAGENTS_LEARN = "C:\ruta\a\mlagents-learn.exe"` antes de ejecutar).*

#### Entrenamiento directo en editor o headless individual

```powershell
# En editor gráfico (4 arenas en paralelo con los 4 métodos simultáneos):
mlagents-learn drone_comparative_config.yaml --run-id=bench_editor_4metodos

# En modo headless para una configuración específica:
.\run_headless_training.ps1 -Config configs_5seeds/ppo_headless.yaml -RunId ppo_test -NumEnvs 4
```

---

### Modo 6: Regenerar las gráficas de análisis desde `data/*.csv`

```powershell
python scripts/generate_all_model_plots.py
python scripts/generate_stacked_plots.py
```

Las figuras generadas en alta resolución (300 DPI) se guardan en `outputs/plots/`.
