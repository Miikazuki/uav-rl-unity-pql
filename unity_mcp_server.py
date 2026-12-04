"""
Servidor MCP para integracion con Unity Editor
Se comunica via HTTP con UnityMcpBridge.cs (en http://localhost:8080)
"""
import sys
import json
import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Unity-MCP-Bridge")
UNITY_URL = "http://localhost:8080"

@mcp.tool()
def ping_unity() -> str:
    """Verifica si Unity Editor esta abierto y respondiendo al puente MCP."""
    try:
        r = requests.get(f"{UNITY_URL}/ping", timeout=3)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return json.dumps({
            "status": "error",
            "message": "No se pudo conectar a Unity Editor en localhost:8080. Asegúrate de tener Unity abierto.",
            "details": str(e)
        })

@mcp.tool()
def get_scene_hierarchy() -> str:
    """Obtiene la jerarquia completa de GameObjects y componentes de la escena activa de Unity."""
    try:
        r = requests.get(f"{UNITY_URL}/hierarchy", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al consultar la escena de Unity: {e}"

@mcp.tool()
def create_drone() -> str:
    """Crea y ensambla en la escena activa de Unity la jerarquia completa del Drone con sus rotores, colisionadores y fisica."""
    try:
        r = requests.post(f"{UNITY_URL}/create_drone", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al crear el dron en Unity: {e}"

@mcp.tool()
def setup_environment() -> str:
    """Crea el suelo (Ground), el objetivo (Target) y configura DroneController, DroneAgent y ML-Agents en la escena."""
    try:
        r = requests.post(f"{UNITY_URL}/setup_environment", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al configurar el entorno en Unity: {e}"

@mcp.tool()
def setup_fpv_camera() -> str:
    """Configura la camara principal con visualizacion estilo FPV (First Person View) y alternador con tecla C."""
    try:
        r = requests.post(f"{UNITY_URL}/setup_fpv_camera", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al configurar la camara FPV: {e}"

@mcp.tool()
def setup_parallel_training() -> str:
    """Duplica el entorno creando 8 arenas de entrenamiento en paralelo con sus propios drones y targets."""
    try:
        r = requests.post(f"{UNITY_URL}/setup_parallel_training", timeout=10)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al configurar entrenamiento paralelo: {e}"

@mcp.tool()
def toggle_play_mode() -> str:
    """Alterna el modo Play (iniciar/detener simulacion) en Unity Editor."""
    try:
        r = requests.post(f"{UNITY_URL}/play", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al alternar Play Mode en Unity: {e}"

@mcp.tool()
def get_console_logs() -> str:
    """Lee los ultimos mensajes y errores registrados en la consola de Unity."""
    try:
        r = requests.get(f"{UNITY_URL}/logs", timeout=5)
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.RequestException as e:
        return f"Error al obtener logs de Unity: {e}"

if __name__ == "__main__":
    mcp.run()
