#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Actuators;

[InitializeOnLoad]
public static class UnityMcpBridge
{
    private static HttpListener listener;
    private static Thread listenerThread;
    private static bool isRunning = false;
    private const int PORT = 8080;
    private static readonly List<string> consoleLogs = new List<string>();

    static UnityMcpBridge()
    {
        Application.logMessageReceived += HandleLog;
        StartServer();
        AssemblyReloadEvents.beforeAssemblyReload += StopServer;
        EditorApplication.quitting += StopServer;
    }

    private static void HandleLog(string logString, string stackTrace, LogType type)
    {
        lock (consoleLogs)
        {
            if (consoleLogs.Count > 100) consoleLogs.RemoveAt(0);
            consoleLogs.Add($"[{type}] {logString}");
        }
    }

    public static void StartServer()
    {
        if (isRunning || Application.isBatchMode) return;
        try
        {
            listener = new HttpListener();
            listener.Prefixes.Add($"http://localhost:{PORT}/");
            listener.Start();
            isRunning = true;

            listenerThread = new Thread(ListenLoop) { IsBackground = true };
            listenerThread.Start();
            Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> Servidor activo en http://localhost:{PORT}/");
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[Unity MCP Bridge] Error al iniciar: {ex.Message}");
        }
    }

    public static void StopServer()
    {
        isRunning = false;
        try
        {
            listener?.Stop();
            listener?.Close();
        }
        catch { }
    }

    private static void ListenLoop()
    {
        while (isRunning && listener != null && listener.IsListening)
        {
            try
            {
                var context = listener.GetContext();
                ThreadPool.QueueUserWorkItem((_) => ProcessRequest(context));
            }
            catch { }
        }
    }

    private static void ProcessRequest(HttpListenerContext context)
    {
        string path = context.Request.Url.AbsolutePath.ToLower();
        string method = context.Request.HttpMethod;

        EditorApplication.delayCall += () =>
        {
            string responseJson = "{}";
            int statusCode = 200;

            try
            {
                switch (path)
                {
                    case "/ping":
                        responseJson = $"{{\"status\":\"ok\",\"unityVersion\":\"{Application.unityVersion}\",\"isPlaying\":{EditorApplication.isPlaying.ToString().ToLower()}}}";
                        break;

                    case "/hierarchy":
                        responseJson = GetSceneHierarchyJson();
                        break;

                    case "/play":
                        if (method == "POST")
                        {
                            EditorApplication.isPlaying = !EditorApplication.isPlaying;
                        }
                        responseJson = $"{{\"isPlaying\":{EditorApplication.isPlaying.ToString().ToLower()}}}";
                        break;

                    case "/logs":
                        responseJson = GetLogsJson();
                        break;

                    case "/create_drone":
                        responseJson = CreateDroneStructure();
                        break;

                    case "/setup_environment":
                        responseJson = SetupEnvironment();
                        break;

                    case "/setup_fpv_camera":
                        responseJson = SetupFpvCamera();
                        break;

                    case "/setup_parallel_training":
                        responseJson = SetupParallelTraining(4);
                        break;

                    case "/rebuild_all":
                        responseJson = RebuildAll();
                        break;

                    case "/setup_comparative_arenas":
                        responseJson = SetupComparativeArenas();
                        break;

                    case "/restore_ppo_arenas":
                        responseJson = RestoreParallelPpo();
                        break;

                    case "/assign_trained_model":
                        responseJson = AssignTrainedModel();
                        break;

                    default:
                        statusCode = 404;
                        responseJson = "{\"error\":\"Endpoint no encontrado\"}";
                        break;
                }
            }
            catch (Exception ex)
            {
                statusCode = 500;
                responseJson = $"{{\"error\":\"{EscapeJson(ex.Message)}\"}}";
            }

            try
            {
                byte[] buffer = Encoding.UTF8.GetBytes(responseJson);
                context.Response.StatusCode = statusCode;
                context.Response.ContentType = "application/json";
                context.Response.ContentLength64 = buffer.Length;
                context.Response.OutputStream.Write(buffer, 0, buffer.Length);
                context.Response.OutputStream.Close();
            }
            catch { }
        };
    }

    private static string GetSceneHierarchyJson()
    {
        var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
        var roots = scene.GetRootGameObjects();
        var sb = new StringBuilder();
        sb.Append("{\"scene\":\"" + EscapeJson(scene.name) + "\",\"rootObjects\":[");
        for (int i = 0; i < roots.Length; i++)
        {
            AppendGameObject(sb, roots[i]);
            if (i < roots.Length - 1) sb.Append(",");
        }
        sb.Append("]}");
        return sb.ToString();
    }

    private static void AppendGameObject(StringBuilder sb, GameObject go)
    {
        sb.Append("{");
        sb.Append($"\"name\":\"{EscapeJson(go.name)}\",");
        sb.Append($"\"active\":{go.activeSelf.ToString().ToLower()},");
        sb.Append($"\"position\":{{\"x\":{go.transform.position.x},\"y\":{go.transform.position.y},\"z\":{go.transform.position.z}}},");
        
        // Componentes
        var components = go.GetComponents<Component>();
        sb.Append("\"components\":[");
        for (int i = 0; i < components.Length; i++)
        {
            if (components[i] != null)
            {
                sb.Append($"\"{EscapeJson(components[i].GetType().Name)}\"");
                if (i < components.Length - 1) sb.Append(",");
            }
        }
        sb.Append("],");

        // Hijos
        sb.Append("\"children\":[");
        for (int i = 0; i < go.transform.childCount; i++)
        {
            AppendGameObject(sb, go.transform.GetChild(i).gameObject);
            if (i < go.transform.childCount - 1) sb.Append(",");
        }
        sb.Append("]}");
    }

    private static string GetLogsJson()
    {
        var sb = new StringBuilder();
        sb.Append("{\"logs\":[");
        lock (consoleLogs)
        {
            for (int i = 0; i < consoleLogs.Count; i++)
            {
                sb.Append($"\"{EscapeJson(consoleLogs[i])}\"");
                if (i < consoleLogs.Count - 1) sb.Append(",");
            }
        }
        sb.Append("]}");
        return sb.ToString();
    }

    private static string CreateDroneStructure()
    {
        // Crear objeto raíz
        GameObject drone = new GameObject("Drone_Agent");
        drone.transform.position = new Vector3(0, 1.5f, 0);

        // Rigidbody
        Rigidbody rb = drone.AddComponent<Rigidbody>();
        rb.mass = 1.2f;
        rb.linearDamping = 0.5f; // Unity 6 usa linearDamping / angularDamping
        rb.angularDamping = 2.5f;

        // Chasis visual (Cilindro aplanado para el cuerpo)
        GameObject body = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        body.name = "Body";
        body.transform.SetParent(drone.transform);
        body.transform.localPosition = Vector3.zero;
        body.transform.localScale = new Vector3(0.6f, 0.08f, 0.6f);
        GameObject.DestroyImmediate(body.GetComponent<Collider>());

        // 4 Brazos y Rotores
        Vector3[] rotorPositions = new Vector3[]
        {
            new Vector3( 0.4f, 0.05f,  0.4f), // Front-Right
            new Vector3(-0.4f, 0.05f,  0.4f), // Front-Left
            new Vector3( 0.4f, 0.05f, -0.4f), // Back-Right
            new Vector3(-0.4f, 0.05f, -0.4f)  // Back-Left
        };

        for (int i = 0; i < rotorPositions.Length; i++)
        {
            GameObject arm = GameObject.CreatePrimitive(PrimitiveType.Cube);
            arm.name = $"Arm_{i + 1}";
            arm.transform.SetParent(drone.transform);
            arm.transform.localPosition = rotorPositions[i] * 0.5f;
            arm.transform.LookAt(drone.transform.position + rotorPositions[i]);
            arm.transform.localScale = new Vector3(0.04f, 0.03f, Vector3.Distance(Vector3.zero, rotorPositions[i]));
            GameObject.DestroyImmediate(arm.GetComponent<Collider>());

            GameObject prop = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            prop.name = $"Propeller_{i + 1}";
            prop.transform.SetParent(drone.transform);
            prop.transform.localPosition = rotorPositions[i];
            prop.transform.localScale = new Vector3(0.25f, 0.01f, 0.25f);
            GameObject.DestroyImmediate(prop.GetComponent<Collider>());
            
            // Añadir script de rotación si existe
            var propScriptType = Type.GetType("DronePropeller, Assembly-CSharp");
            if (propScriptType != null)
            {
                prop.AddComponent(propScriptType);
            }
        }

        // Colisionador principal en la raíz
        BoxCollider collider = drone.AddComponent<BoxCollider>();
        collider.size = new Vector3(0.9f, 0.2f, 0.9f);

        // Centro de masa ligeramente inferior para estabilidad física
        GameObject com = new GameObject("CenterOfMass");
        com.transform.SetParent(drone.transform);
        com.transform.localPosition = new Vector3(0, -0.05f, 0);
        rb.centerOfMass = com.transform.localPosition;

        Selection.activeGameObject = drone;
        Undo.RegisterCreatedObjectUndo(drone, "Create Drone Structure");

        return $"{{\"status\":\"created\",\"name\":\"{drone.name}\"}}";
    }

    private static string SetupEnvironment()
    {
        // 1. Crear Suelo / Arena
        GameObject ground = GameObject.Find("Ground");
        if (ground == null)
        {
            ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.name = "Ground";
            ground.transform.position = Vector3.zero;
            ground.transform.localScale = new Vector3(3f, 1f, 3f); // 30m x 30m
            Undo.RegisterCreatedObjectUndo(ground, "Create Ground");
        }

        // 2. Crear Target (Esfera objetivo)
        GameObject target = GameObject.Find("Target");
        if (target == null)
        {
            target = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            target.name = "Target";
            target.transform.position = new Vector3(2f, 2.5f, 2f);
            target.transform.localScale = new Vector3(0.6f, 0.6f, 0.6f);

            // Hacer que sea trigger para que no choque físicamente con el dron de forma dura
            var collider = target.GetComponent<SphereCollider>();
            if (collider != null) collider.isTrigger = true;

            Undo.RegisterCreatedObjectUndo(target, "Create Target");
        }

        // 3. Vincular componentes DroneController y DroneAgent al Drone_Agent
        GameObject drone = GameObject.Find("Drone_Agent");
        if (drone != null)
        {
            var controllerType = Type.GetType("DroneController, Assembly-CSharp");
            var agentType = Type.GetType("DroneAgent, Assembly-CSharp");

            Component controller = null;
            if (controllerType != null)
            {
                controller = drone.GetComponent(controllerType) ?? drone.AddComponent(controllerType);
                
                // Asignar CenterOfMass al controller
                Transform comTransform = drone.transform.Find("CenterOfMass");
                if (comTransform != null)
                {
                    var comField = controllerType.GetField("centerOfMass", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                    if (comField != null) comField.SetValue(controller, comTransform);
                }
            }

            if (agentType != null)
            {
                Component agent = drone.GetComponent(agentType) ?? drone.AddComponent(agentType);
                
                // Asignar el Target al DroneAgent
                var targetField = agentType.GetField("target", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                if (targetField != null) targetField.SetValue(agent, target.transform);

                // Configurar BehaviorParameters de ML-Agents
                var bp = drone.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>() ?? drone.AddComponent<Unity.MLAgents.Policies.BehaviorParameters>();
                bp.BehaviorName = "DroneNavigation";
                bp.BehaviorType = Unity.MLAgents.Policies.BehaviorType.HeuristicOnly;
                bp.BrainParameters.VectorObservationSize = 16;
                bp.BrainParameters.ActionSpec = Unity.MLAgents.Actuators.ActionSpec.MakeContinuous(4);

                // Añadir DecisionRequester para que solicite acciones continuamente
                var dr = drone.GetComponent<Unity.MLAgents.DecisionRequester>() ?? drone.AddComponent<Unity.MLAgents.DecisionRequester>();
                dr.DecisionPeriod = 1;
                dr.TakeActionsBetweenDecisions = true;
            }

            EditorUtility.SetDirty(drone);
        }

        return $"{{\"status\":\"success\",\"ground\":\"created\",\"target\":\"created\",\"droneConfigured\":true}}";
    }

    private static string SetupFpvCamera()
    {
        Camera cam = Camera.main;
        if (cam == null) cam = GameObject.FindAnyObjectByType<Camera>();
        if (cam == null) return "{\"status\":\"error\",\"message\":\"No se encontro Camara en la escena\"}";

        GameObject drone = GameObject.Find("Drone_Agent");
        if (drone == null) return "{\"status\":\"error\",\"message\":\"No se encontro Drone_Agent en la escena\"}";

        var fpvCamType = Type.GetType("DroneFpvCamera, Assembly-CSharp");
        if (fpvCamType != null)
        {
            var fpvComponent = cam.GetComponent(fpvCamType) ?? cam.gameObject.AddComponent(fpvCamType);
            var droneField = fpvCamType.GetField("droneTransform", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (droneField != null) droneField.SetValue(fpvComponent, drone.transform);

            // Ajustar el Field of View (FOV) para sensacion FPV deportiva (85-90 grados)
            cam.fieldOfView = 85f;
            cam.nearClipPlane = 0.05f;

            // Añadir HUD de entrenamiento
            var hudType = Type.GetType("DroneTrainingHUD, Assembly-CSharp");
            if (hudType != null && cam.GetComponent(hudType) == null)
            {
                cam.gameObject.AddComponent(hudType);
            }

            EditorUtility.SetDirty(cam.gameObject);
        }

        return $"{{\"status\":\"success\",\"camera\":\"FPV configurada\",\"target\":\"{drone.name}\"}}";
    }

    private static string SetupParallelTraining(int count)
    {
        // 1. Buscar o limpiar áreas previas si existen
        GameObject trainingRoot = GameObject.Find("TrainingAreas");
        if (trainingRoot != null)
        {
            GameObject.DestroyImmediate(trainingRoot);
        }
        trainingRoot = new GameObject("TrainingAreas");

        GameObject droneOriginal = GameObject.Find("Drone_Agent");
        GameObject targetOriginal = GameObject.Find("Target");
        GameObject groundOriginal = GameObject.Find("Ground");

        if (droneOriginal == null || targetOriginal == null)
            return "{\"status\":\"error\",\"message\":\"Faltan objetos base (Drone_Agent o Target)\"}";

        // Asegurar que el comportamiento sea Default (para entrenamiento)
        var bpOrig = droneOriginal.GetComponent<BehaviorParameters>();
        if (bpOrig != null) bpOrig.BehaviorType = BehaviorType.Default;

        // Crear contenedor base Area 0
        GameObject baseArea = new GameObject("TrainingArea_0");
        baseArea.transform.SetParent(trainingRoot.transform);
        baseArea.transform.position = Vector3.zero;

        droneOriginal.transform.SetParent(baseArea.transform);
        targetOriginal.transform.SetParent(baseArea.transform);
        if (groundOriginal != null) groundOriginal.transform.SetParent(baseArea.transform);

        // 2. Clonar hasta count areas en una cuadrícula 2x2
        int cols = 2;
        float spacing = 35f;

        for (int i = 1; i < count; i++)
        {
            int row = i / cols;
            int col = i % cols;
            Vector3 pos = new Vector3(col * spacing, 0f, row * spacing);

            GameObject cloneArea = GameObject.Instantiate(baseArea, pos, Quaternion.identity, trainingRoot.transform);
            cloneArea.name = $"TrainingArea_{i}";

            // Re-vincular Target local de cada clon a su respectivo DroneAgent
            Transform cloneDrone = cloneArea.transform.Find("Drone_Agent");
            Transform cloneTarget = cloneArea.transform.Find("Target");

            if (cloneDrone != null && cloneTarget != null)
            {
                var agentType = Type.GetType("DroneAgent, Assembly-CSharp");
                if (agentType != null)
                {
                    var agentComp = cloneDrone.GetComponent(agentType);
                    var targetField = agentType.GetField("target", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                    if (targetField != null && agentComp != null)
                    {
                        targetField.SetValue(agentComp, cloneTarget);
                    }
                }
            }
        }

        Undo.RegisterCreatedObjectUndo(trainingRoot, "Setup Parallel Training");
        return $"{{\"status\":\"success\",\"areasCreated\":{count}}}";
    }

    [MenuItem("Tools/Setup 4 Comparative Arenas (PPO, SAC, Curiosity, RND)")]
    public static void ManualSetupComparative()
    {
        string result = SetupComparativeArenas();
        Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> Arenas comparativas configuradas: {result}");
    }

    [MenuItem("Tools/Setup 5 Comparative Arenas (PPO, SAC, ICM, RND, PQL)")]
    public static void ManualSetupFiveComparative()
    {
        string result = SetupFiveComparativeArenas();
        Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> 5 arenas comparativas configuradas: {result}");
    }

    public static string SetupFiveComparativeArenas()
    {
        GameObject trainingRoot = GameObject.Find("TrainingAreas");
        if (trainingRoot == null)
        {
            return "{\"status\":\"error\",\"message\":\"No se encontro TrainingAreas en la escena activa\"}";
        }

        Transform area0 = trainingRoot.transform.Find("TrainingArea_0");
        if (area0 == null)
        {
            return "{\"status\":\"error\",\"message\":\"No se encontro TrainingArea_0 bajo TrainingAreas\"}";
        }

        Transform area4 = trainingRoot.transform.Find("TrainingArea_4");
        Vector3 area4Pos = new Vector3(70f, 0f, 0f);
        if (area4 == null)
        {
            GameObject clone = UnityEngine.Object.Instantiate(area0.gameObject, area4Pos, Quaternion.identity, trainingRoot.transform);
            clone.name = "TrainingArea_4";
            area4 = clone.transform;
            Undo.RegisterCreatedObjectUndo(clone, "Create TrainingArea_4 (PQL)");
        }
        else
        {
            area4.position = area4Pos;
            area4.gameObject.SetActive(true);
        }

        var configs = new (string areaName, string behaviorName, string modelPath)[]
        {
            ("TrainingArea_0", "Drone_PPO", "Assets/DroneNavigation.onnx"),
            ("TrainingArea_1", "Drone_SAC", "Assets/Drone_SAC.onnx"),
            ("TrainingArea_2", "Drone_Curiosity", "Assets/Drone_Curiosity.onnx"),
            ("TrainingArea_3", "Drone_RND", "Assets/Drone_RND.onnx"),
            ("TrainingArea_4", "Drone_PQL", "Assets/Drone_PQL.onnx"),
        };

        var sb = new StringBuilder();
        sb.Append("{\"status\":\"success\",\"arenas\":[");

        for (int i = 0; i < configs.Length; i++)
        {
            var cfg = configs[i];
            Transform area = trainingRoot.transform.Find(cfg.areaName);
            if (area == null)
            {
                return $"{{\"status\":\"error\",\"message\":\"Falta {EscapeJson(cfg.areaName)} bajo TrainingAreas\"}}";
            }

            area.gameObject.SetActive(true);
            Transform drone = area.Find("Drone_Agent");
            Transform target = area.Find("Target");
            if (drone == null || target == null)
            {
                return $"{{\"status\":\"error\",\"message\":\"Falta Drone_Agent o Target en {EscapeJson(cfg.areaName)}\"}}";
            }

            drone.gameObject.SetActive(true);
            target.gameObject.SetActive(true);

            // Re-vincular Target local del DroneAgent
            DroneAgent agent = drone.GetComponent<DroneAgent>();
            string boundTargetName = "null";
            if (agent != null)
            {
                var so = new SerializedObject(agent);
                var targetProp = so.FindProperty("target");
                if (targetProp != null)
                {
                    targetProp.objectReferenceValue = target;
                    so.ApplyModifiedPropertiesWithoutUndo();
                    boundTargetName = target.parent != null ? $"{target.parent.name}/{target.name}" : target.name;
                }
                EditorUtility.SetDirty(agent);
            }

            // Configurar BehaviorParameters y asignar modelo ONNX
            var bp = drone.GetComponent<BehaviorParameters>() ?? drone.gameObject.AddComponent<BehaviorParameters>();
            var modelAsset = AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(cfg.modelPath);
            bp.BehaviorName = cfg.behaviorName;
            bp.BehaviorType = BehaviorType.Default;
            bp.BrainParameters.VectorObservationSize = 22;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(4);
            bp.Model = modelAsset;

            EditorUtility.SetDirty(bp);
            EditorUtility.SetDirty(drone.gameObject);
            EditorUtility.SetDirty(area.gameObject);

            if (i > 0) sb.Append(",");
            sb.Append("{");
            sb.Append($"\"area\":\"{EscapeJson(cfg.areaName)}\",");
            sb.Append($"\"behavior\":\"{EscapeJson(cfg.behaviorName)}\",");
            sb.Append($"\"boundTarget\":\"{EscapeJson(boundTargetName)}\",");
            sb.Append($"\"model\":\"{EscapeJson(modelAsset != null ? modelAsset.name : "null")}\"");
            sb.Append("}");
        }

        sb.Append("],\"saved\":");
        bool saved = EditorSceneManager.SaveOpenScenes();
        sb.Append(saved ? "true" : "false");
        sb.Append("}");
        return sb.ToString();
    }

    [MenuItem("Tools/Restore 4 Parallel PPO Arenas")]
    public static void ManualRestorePpo()
    {
        string result = RestoreParallelPpo();
        Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> Arenas restauradas a PPO: {result}");
    }

    public static string SetupComparativeArenas()
    {
        string[] behaviors = new string[] { "Drone_PPO", "Drone_SAC", "Drone_Curiosity", "Drone_RND" };
        int updated = 0;

        var allTransforms = Resources.FindObjectsOfTypeAll<Transform>();
        for (int i = 0; i < 4; i++)
        {
            string areaName = $"TrainingArea_{i}";
            Transform areaTransform = null;
            foreach (var t in allTransforms)
            {
                if (t.name == areaName && t.gameObject.scene.isLoaded)
                {
                    areaTransform = t;
                    break;
                }
            }

            if (areaTransform != null)
            {
                areaTransform.gameObject.SetActive(true);
                Transform drone = areaTransform.Find("Drone_Agent");
                if (drone != null)
                {
                    drone.gameObject.SetActive(true);
                    var bp = drone.GetComponent<BehaviorParameters>();
                    if (bp != null)
                    {
                        bp.BehaviorName = behaviors[i];
                        bp.BehaviorType = BehaviorType.Default;
                        bp.BrainParameters.VectorObservationSize = 22;
                        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(4);
                        EditorUtility.SetDirty(drone.gameObject);
                        updated++;
                    }
                }
                EditorUtility.SetDirty(areaTransform.gameObject);
            }
        }

        EditorSceneManager.SaveOpenScenes();
        return $"{{\"status\":\"success\",\"updatedDrones\":{updated}}}";
    }

    public static string RestoreParallelPpo()
    {
        int updated = 0;
        var allTransforms = Resources.FindObjectsOfTypeAll<Transform>();
        for (int i = 0; i < 4; i++)
        {
            string areaName = $"TrainingArea_{i}";
            Transform areaTransform = null;
            foreach (var t in allTransforms)
            {
                if (t.name == areaName && t.gameObject.scene.isLoaded)
                {
                    areaTransform = t;
                    break;
                }
            }

            if (areaTransform != null)
            {
                areaTransform.gameObject.SetActive(true);
                Transform drone = areaTransform.Find("Drone_Agent");
                if (drone != null)
                {
                    drone.gameObject.SetActive(true);
                    var bp = drone.GetComponent<BehaviorParameters>();
                    if (bp != null)
                    {
                        bp.BehaviorName = "DroneNavigation";
                        bp.BehaviorType = BehaviorType.Default;
                        EditorUtility.SetDirty(drone.gameObject);
                        updated++;
                    }
                }
                EditorUtility.SetDirty(areaTransform.gameObject);
            }
        }

        EditorSceneManager.SaveOpenScenes();
        return $"{{\"status\":\"success\",\"restoredDrones\":{updated}}}";
    }

    [MenuItem("Tools/Rebuild Drone Scene (4 Areas)")]
    public static void ManualRebuild()
    {
        string result = RebuildAll();
        Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> Reconstrucción completada: {result}");
    }

    [MenuItem("Tools/Assign Trained Model (ONNX)")]
    public static void ManualAssignModel()
    {
        string result = AssignTrainedModel();
        Debug.Log($"<color=#00FFAA>[Unity MCP Bridge]</color> Modelo asignado: {result}");
    }

    private static string AssignTrainedModel()
    {
        // Cargar el asset ONNX como ModelAsset para Unity 6
        var modelAsset = AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/DroneNavigation.onnx");
        if (modelAsset == null)
        {
            return "{\"status\":\"error\",\"message\":\"No se encontro Assets/DroneNavigation.onnx\"}";
        }

        var drones = GameObject.FindObjectsByType<BehaviorParameters>(FindObjectsInactive.Exclude);
        int count = 0;

        foreach (var bp in drones)
        {
            bp.BehaviorType = BehaviorType.Default;
            bp.Model = modelAsset;
            EditorUtility.SetDirty(bp.gameObject);
            count++;
        }

        EditorSceneManager.SaveOpenScenes();
        return $"{{\"status\":\"success\",\"dronesUpdated\":{count},\"model\":\"DroneNavigation.onnx\"}}";
    }

    private static string RebuildAll()
    {
        // 1. Limpiar objetos viejos si los hubiera
        var oldTraining = GameObject.Find("TrainingAreas");
        if (oldTraining != null) GameObject.DestroyImmediate(oldTraining);
        var oldDrone = GameObject.Find("Drone_Agent");
        if (oldDrone != null) GameObject.DestroyImmediate(oldDrone);
        var oldGround = GameObject.Find("Ground");
        if (oldGround != null) GameObject.DestroyImmediate(oldGround);
        var oldTarget = GameObject.Find("Target");
        if (oldTarget != null) GameObject.DestroyImmediate(oldTarget);

        // 2. Construir dron base
        CreateDroneStructure();

        // 3. Suelo, target y scripts
        SetupEnvironment();

        // 4. Cámara FPV
        SetupFpvCamera();

        // 5. Replicar 4 áreas
        SetupParallelTraining(4);

        // 6. Guardar la escena en disco automáticamente
        EditorSceneManager.SaveOpenScenes();

        return "{\"status\":\"success\",\"rebuilt\":true,\"areas\":4,\"saved\":true}";
    }

    private static string EscapeJson(string s)
    {
        if (string.IsNullOrEmpty(s)) return "";
        return s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "\\r");
    }
}
#endif
