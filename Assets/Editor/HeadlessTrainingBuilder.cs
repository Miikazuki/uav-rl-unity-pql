#if UNITY_EDITOR
using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

/// <summary>
/// Generates a headless multi-arena scene from SampleScene.unity without modifying it
/// and builds a standalone Windows player for high-throughput parallel RL training.
/// </summary>
public static class HeadlessTrainingBuilder
{
    private const string SourceScenePath = "Assets/Scenes/SampleScene.unity";
    private const string HeadlessScenePath = "Assets/Scenes/HeadlessTrainingScene.unity";
    private const string BuildOutputDir = "Builds/DroneHeadless";
    private const string BuildExecutablePath = "Builds/DroneHeadless/DroneHeadless.exe";

    [MenuItem("Tools/Headless Training/Create Scene (16 Arenas)")]
    public static void CreateHeadlessScene16() => CreateHeadlessScene(16);

    [MenuItem("Tools/Headless Training/Create Scene (32 Arenas)")]
    public static void CreateHeadlessScene32() => CreateHeadlessScene(32);

    [MenuItem("Tools/Headless Training/Build Headless Exe (16 Arenas)")]
    public static void BuildHeadless16Arenas() => BuildHeadlessPlayer(16);

    [MenuItem("Tools/Headless Training/Build Headless Exe (32 Arenas)")]
    public static void BuildHeadless32Arenas() => BuildHeadlessPlayer(32);

    public static void CreateHeadlessScene(int arenaCount)
    {
        if (arenaCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(arenaCount), "arenaCount must be > 0.");

        var scene = EditorSceneManager.OpenScene(SourceScenePath, OpenSceneMode.Single);
        if (!EditorSceneManager.SaveScene(scene, HeadlessScenePath))
            throw new InvalidOperationException($"Failed to save initial copy to {HeadlessScenePath}");

        DisableRootVisuals();

        GameObject oldTrainingRoot = GameObject.Find("TrainingAreas");
        if (oldTrainingRoot == null)
            throw new InvalidOperationException("Could not find 'TrainingAreas' in SampleScene.unity.");

        Transform area0 = oldTrainingRoot.transform.Find("TrainingArea_0");
        if (area0 == null)
            throw new InvalidOperationException("Could not find 'TrainingArea_0' under 'TrainingAreas'.");

        GameObject templateArea = UnityEngine.Object.Instantiate(area0.gameObject);
        templateArea.name = "TrainingArea_Template";
        UnityEngine.Object.DestroyImmediate(oldTrainingRoot);

        ConfigureTemplateArea(templateArea);

        GameObject newTrainingRoot = new GameObject("TrainingAreas");
        int cols = Mathf.CeilToInt(Mathf.Sqrt(arenaCount));
        const float spacing = 35f;

        for (int i = 0; i < arenaCount; i++)
        {
            int row = i / cols;
            int col = i % cols;
            Vector3 pos = new Vector3(col * spacing, 0f, row * spacing);

            GameObject clone = UnityEngine.Object.Instantiate(templateArea, pos, Quaternion.identity, newTrainingRoot.transform);
            clone.name = $"TrainingArea_{i}";
            BindLocalTarget(clone);
        }

        UnityEngine.Object.DestroyImmediate(templateArea);

        if (!EditorSceneManager.SaveScene(scene, HeadlessScenePath))
            throw new InvalidOperationException($"Failed to save final headless scene to {HeadlessScenePath}");

        Debug.Log($"[HeadlessTrainingBuilder] Created {HeadlessScenePath} with {arenaCount} parallel arenas.");
    }

    public static void BuildHeadlessPlayer(int arenaCount)
    {
        try
        {
            CreateHeadlessScene(arenaCount);

            if (!Directory.Exists(BuildOutputDir))
                Directory.CreateDirectory(BuildOutputDir);

            var buildOptions = new BuildPlayerOptions
            {
                scenes = new[] { HeadlessScenePath },
                locationPathName = BuildExecutablePath,
                target = BuildTarget.StandaloneWindows64,
                subtarget = (int)StandaloneBuildSubtarget.Player,
                options = BuildOptions.None
            };

            BuildReport report = BuildPipeline.BuildPlayer(buildOptions);
            if (report.summary.result != BuildResult.Succeeded)
            {
                Debug.LogError($"[HeadlessTrainingBuilder] Build failed: {report.summary.result}, errors: {report.summary.totalErrors}");
                if (Application.isBatchMode)
                    EditorApplication.Exit(1);
                return;
            }

            Debug.Log($"[HeadlessTrainingBuilder] Build succeeded: {BuildExecutablePath} ({report.summary.totalSize / (1024f * 1024f):F1} MB)");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[HeadlessTrainingBuilder] Exception during build: {ex}");
            if (Application.isBatchMode)
                EditorApplication.Exit(1);
        }
    }

    private static void DisableRootVisuals()
    {
        foreach (var cam in UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            cam.enabled = false;

        foreach (var light in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            light.enabled = false;

        foreach (var audio in UnityEngine.Object.FindObjectsByType<AudioListener>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            audio.enabled = false;

        foreach (var fpv in UnityEngine.Object.FindObjectsByType<DroneFpvCamera>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            fpv.enabled = false;

        foreach (var hud in UnityEngine.Object.FindObjectsByType<DroneTrainingHUD>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            hud.enabled = false;
    }

    private static void ConfigureTemplateArea(GameObject templateArea)
    {
        templateArea.SetActive(true);

        Transform droneTransform = templateArea.transform.Find("Drone_Agent");
        Transform targetTransform = templateArea.transform.Find("Target");
        if (droneTransform == null || targetTransform == null)
            throw new InvalidOperationException("Template area must contain 'Drone_Agent' and 'Target'.");

        droneTransform.gameObject.SetActive(true);
        targetTransform.gameObject.SetActive(true);

        var bp = droneTransform.GetComponent<BehaviorParameters>() ?? droneTransform.gameObject.AddComponent<BehaviorParameters>();
        bp.BehaviorName = "DroneNavigation";
        bp.BehaviorType = BehaviorType.Default;
        bp.Model = null;
        bp.BrainParameters.VectorObservationSize = 22;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(4);

        var dr = droneTransform.GetComponent<DecisionRequester>() ?? droneTransform.gameObject.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 1;
        dr.TakeActionsBetweenDecisions = true;

        foreach (var renderer in templateArea.GetComponentsInChildren<Renderer>(true))
            renderer.enabled = false;

        foreach (var propeller in templateArea.GetComponentsInChildren<DronePropeller>(true))
            propeller.enabled = false;

        BindLocalTarget(templateArea);
    }

    private static void BindLocalTarget(GameObject area)
    {
        Transform droneTransform = area.transform.Find("Drone_Agent");
        Transform targetTransform = area.transform.Find("Target");
        if (droneTransform == null || targetTransform == null) return;

        DroneAgent agent = droneTransform.GetComponent<DroneAgent>();
        if (agent == null) return;

        var so = new SerializedObject(agent);
        var targetProp = so.FindProperty("target");
        if (targetProp != null)
        {
            targetProp.objectReferenceValue = targetTransform;
            so.ApplyModifiedPropertiesWithoutUndo();
        }
    }
}
#endif
