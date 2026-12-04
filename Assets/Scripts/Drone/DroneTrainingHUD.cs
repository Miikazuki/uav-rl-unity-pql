using UnityEngine;
using UnityEngine.InputSystem;
using Unity.MLAgents.Policies;

public class DroneTrainingHUD : MonoBehaviour
{
    private DroneAgent[] agents;
    private BehaviorParameters[] behaviorParams;
    private string[] methodLabels;
    private Color[] methodColors;

    private DroneFpvCamera fpvCamera;
    private int selectedArenaIndex = 0;

    // Cached GUIStyles to avoid per-frame allocations in OnGUI
    private bool stylesInitialized;
    private GUIStyle headerStyle;
    private GUIStyle bannerStyle;
    private GUIStyle rowStyle;
    private GUIStyle rowButtonStyle;
    private GUIStyle selectedRowButtonStyle;
    private GUIStyle navButtonStyle;
    private GUIStyle hintStyle;

    public int SelectedArenaIndex => selectedArenaIndex;
    public int ArenaCount => agents != null ? agents.Length : 0;

    void Awake()
    {
        if (Application.isBatchMode) enabled = false;
    }

    void Start()
    {
        if (Application.isBatchMode) return;
        ResolveCamera();
        FindAndCategorizeAgents();
    }

    void Update()
    {
        if (Application.isBatchMode) return;
        if (agents == null || agents.Length == 0) return;

        var kb = Keyboard.current;
        if (kb == null) return;

        // Teclas numéricas 1..9 (fila superior y teclado numérico) para saltar directo a cada arena
        Key[] digitKeys =
        {
            Key.Digit1, Key.Digit2, Key.Digit3, Key.Digit4, Key.Digit5,
            Key.Digit6, Key.Digit7, Key.Digit8, Key.Digit9
        };
        Key[] numpadKeys =
        {
            Key.Numpad1, Key.Numpad2, Key.Numpad3, Key.Numpad4, Key.Numpad5,
            Key.Numpad6, Key.Numpad7, Key.Numpad8, Key.Numpad9
        };

        int maxKeys = Mathf.Min(agents.Length, digitKeys.Length);
        for (int i = 0; i < maxKeys; i++)
        {
            if (kb[digitKeys[i]].wasPressedThisFrame || kb[numpadKeys[i]].wasPressedThisFrame)
            {
                SelectArena(i);
                return;
            }
        }

        // Tab / Shift+Tab para ciclar entre arenas
        if (kb.tabKey.wasPressedThisFrame)
        {
            if (kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed)
                SelectPreviousArena();
            else
                SelectNextArena();
        }
    }

    private void ResolveCamera()
    {
        if (fpvCamera == null)
        {
            fpvCamera = GetComponent<DroneFpvCamera>() ?? Object.FindAnyObjectByType<DroneFpvCamera>();
        }
    }

    public void SelectArena(int index)
    {
        if (agents == null || agents.Length == 0) return;

        int count = agents.Length;
        selectedArenaIndex = ((index % count) + count) % count;

        ResolveCamera();
        if (fpvCamera != null && agents[selectedArenaIndex] != null)
        {
            fpvCamera.SetTarget(agents[selectedArenaIndex].transform, snapImmediately: true);
        }
    }

    public void SelectNextArena() => SelectArena(selectedArenaIndex + 1);

    public void SelectPreviousArena() => SelectArena(selectedArenaIndex - 1);

    private static bool TryParseArenaIndex(string parentName, out int index)
    {
        index = 0;
        if (string.IsNullOrEmpty(parentName)) return false;
        int underscore = parentName.LastIndexOf('_');
        if (underscore < 0 || underscore >= parentName.Length - 1) return false;
        return int.TryParse(parentName.Substring(underscore + 1), out index);
    }

    private void FindAndCategorizeAgents()
    {
        agents = Object.FindObjectsByType<DroneAgent>(FindObjectsInactive.Exclude);
        if (agents == null || agents.Length == 0) return;

        // Ordenar numéricamente por índice de la arena padre (TrainingArea_0, 1, ..., 4)
        System.Array.Sort(agents, (a, b) =>
        {
            string pA = a.transform.parent != null ? a.transform.parent.name : a.name;
            string pB = b.transform.parent != null ? b.transform.parent.name : b.name;

            if (TryParseArenaIndex(pA, out int idxA) && TryParseArenaIndex(pB, out int idxB))
            {
                int cmp = idxA.CompareTo(idxB);
                if (cmp != 0) return cmp;
            }
            return string.Compare(pA, pB, System.StringComparison.Ordinal);
        });

        behaviorParams = new BehaviorParameters[agents.Length];
        methodLabels = new string[agents.Length];
        methodColors = new Color[agents.Length];

        for (int i = 0; i < agents.Length; i++)
        {
            behaviorParams[i] = agents[i].GetComponent<BehaviorParameters>();
            string bName = behaviorParams[i] != null ? behaviorParams[i].BehaviorName : "Drone";

            // Asignar etiqueta amigable y color temático por método
            if (bName.Contains("PPO") && !bName.Contains("Curiosity") && !bName.Contains("RND"))
            {
                methodLabels[i] = "PPO (On-Policy)";
                methodColors[i] = new Color(0.2f, 0.8f, 1f); // Cian
            }
            else if (bName.Contains("SAC"))
            {
                methodLabels[i] = "SAC (Off-Policy)";
                methodColors[i] = new Color(1f, 0.55f, 0.1f); // Naranja
            }
            else if (bName.Contains("Curiosity"))
            {
                methodLabels[i] = "Curiosity (ICM)";
                methodColors[i] = new Color(0.3f, 1f, 0.4f); // Verde
            }
            else if (bName.Contains("RND"))
            {
                methodLabels[i] = "RND (Distillation)";
                methodColors[i] = new Color(0.85f, 0.4f, 1f); // Púrpura
            }
            else if (bName.Contains("PQL"))
            {
                methodLabels[i] = "PQL (Off-Policy)";
                methodColors[i] = new Color(1f, 0.85f, 0.2f); // Dorado / Amarillo
            }
            else
            {
                methodLabels[i] = $"Arena {i} ({bName})";
                methodColors[i] = Color.white;
            }
        }

        // Sincronizar con el objetivo actual de la cámara si ya está asignado
        ResolveCamera();
        if (fpvCamera != null && fpvCamera.CurrentTarget != null)
        {
            for (int i = 0; i < agents.Length; i++)
            {
                if (agents[i] != null && agents[i].transform == fpvCamera.CurrentTarget)
                {
                    selectedArenaIndex = i;
                    return;
                }
            }
        }

        SelectArena(0);
    }

    private void EnsureStyles()
    {
        if (stylesInitialized) return;

        headerStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold
        };
        headerStyle.normal.textColor = Color.yellow;

        bannerStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold
        };
        bannerStyle.normal.textColor = Color.white;

        rowStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 13,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleLeft
        };

        navButtonStyle = new GUIStyle(GUI.skin.button)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold
        };

        rowButtonStyle = new GUIStyle(GUI.skin.button)
        {
            fontSize = 12,
            fontStyle = FontStyle.Normal
        };

        selectedRowButtonStyle = new GUIStyle(GUI.skin.button)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold
        };
        selectedRowButtonStyle.normal.textColor = Color.yellow;

        hintStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 11
        };
        hintStyle.normal.textColor = new Color(0.85f, 0.85f, 0.85f);

        stylesInitialized = true;
    }

    void OnGUI()
    {
        if (Application.isBatchMode) return;
        if (agents == null || agents.Length == 0)
        {
            FindAndCategorizeAgents();
            if (agents == null || agents.Length == 0) return;
        }

        EnsureStyles();
        ResolveCamera();

        const float panelX = 10f;
        const float panelY = 10f;
        const float panelWidth = 420f;
        const float rowHeight = 30f;

        float totalHeight = 118f + (agents.Length * rowHeight) + 32f;
        GUI.Box(new Rect(panelX, panelY, panelWidth, totalHeight), $"ML-Agents Drone Benchmark ({agents.Length} Arenas)");

        // Barra superior de selector de arenas y modo de cámara
        float barY = panelY + 26f;
        if (GUI.Button(new Rect(panelX + 10f, barY, 96f, 24f), "< Anterior", navButtonStyle))
        {
            SelectPreviousArena();
        }
        if (GUI.Button(new Rect(panelX + 112f, barY, 96f, 24f), "Siguiente >", navButtonStyle))
        {
            SelectNextArena();
        }

        string camLabel = (fpvCamera != null && !fpvCamera.IsThirdPerson) ? "Cam: FPV" : "Cam: 3ra Pers.";
        if (GUI.Button(new Rect(panelX + 216f, barY, 194f, 24f), camLabel, navButtonStyle))
        {
            if (fpvCamera != null) fpvCamera.ToggleCameraMode();
        }

        // Banner indicando la arena actualmente enfocada
        int activeIdx = Mathf.Clamp(selectedArenaIndex, 0, agents.Length - 1);
        string activeLabel = methodLabels != null && activeIdx < methodLabels.Length ? methodLabels[activeIdx] : $"Arena {activeIdx}";
        Color activeColor = methodColors != null && activeIdx < methodColors.Length ? methodColors[activeIdx] : Color.white;
        bannerStyle.normal.textColor = activeColor;
        GUI.Label(new Rect(panelX + 12f, barY + 28f, panelWidth - 24f, 22f),
            $"Viendo: [{activeIdx + 1}] {activeLabel}", bannerStyle);

        // Encabezado de tabla
        float headerY = barY + 52f;
        GUI.Label(new Rect(panelX + 12f, headerY, panelWidth - 24f, 20f),
            "Arena | Método | Recompensa Acum. | Pasos Ep.", headerStyle);

        // Filas clicables por cada arena
        float startY = headerY + 24f;
        for (int i = 0; i < agents.Length; i++)
        {
            if (agents[i] == null) continue;

            float rowY = startY + (i * rowHeight);
            bool isSelected = i == activeIdx;

            string btnText = isSelected ? $"▶ [{i + 1}]" : $"[{i + 1}]";
            GUIStyle btnStyle = isSelected ? selectedRowButtonStyle : rowButtonStyle;
            if (GUI.Button(new Rect(panelX + 10f, rowY, 58f, 24f), btnText, btnStyle))
            {
                SelectArena(i);
            }

            float r = agents[i].GetCumulativeReward();
            int steps = agents[i].StepCount;

            rowStyle.normal.textColor = methodColors != null && i < methodColors.Length ? methodColors[i] : Color.white;
            string arenaName = agents[i].transform.parent != null ? agents[i].transform.parent.name : $"Area_{i}";
            string label = methodLabels != null && i < methodLabels.Length ? methodLabels[i] : arenaName;

            if (GUI.Button(new Rect(panelX + 74f, rowY, panelWidth - 84f, 24f),
                $"{label,-18} | R: {r,+6:F2} | S: {steps,4}", rowStyle))
            {
                SelectArena(i);
            }
        }

        float footerY = startY + (agents.Length * rowHeight) + 6f;
        int maxKeyHint = Mathf.Min(agents.Length, 9);
        GUI.Label(new Rect(panelX + 12f, footerY, panelWidth - 24f, 20f),
            $"[1-{maxKeyHint}] Arena | [Tab] Siguiente | [C] FPV / 3ra Persona", hintStyle);
    }
}
