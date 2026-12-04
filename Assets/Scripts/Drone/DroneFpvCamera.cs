using UnityEngine;

public class DroneFpvCamera : MonoBehaviour
{
    [Header("Objetivo")]
    [SerializeField] private Transform droneTransform;

    [Header("Ajustes FPV")]
    [Tooltip("Offset respecto al centro del dron (frente y ligeramente arriba)")]
    [SerializeField] private Vector3 fpvOffset = new Vector3(0f, 0.12f, 0.38f);
    
    [Tooltip("Inclinación hacia arriba en grados")]
    [Range(0f, 45f)]
    [SerializeField] private float tiltAngle = 18f;

    [Header("Ajustes Tercera Persona (Chase Cam)")]
    [SerializeField] private bool thirdPersonMode = true;
    [SerializeField] private Vector3 thirdPersonOffset = new Vector3(0f, 1.2f, -2.8f);
    [SerializeField] private float smoothSpeed = 12f;
    [SerializeField] private float rotationSmoothSpeed = 10f;

    public Transform CurrentTarget => droneTransform;
    public bool IsThirdPerson => thirdPersonMode;

    public void SetTarget(Transform newTarget, bool snapImmediately = true)
    {
        droneTransform = newTarget;
        if (snapImmediately && droneTransform != null)
        {
            SnapToPosition();
        }
    }

    public void ToggleCameraMode()
    {
        thirdPersonMode = !thirdPersonMode;
        SnapToPosition();
    }

    void Awake()
    {
        if (Application.isBatchMode)
        {
            enabled = false;
            var cam = GetComponent<Camera>();
            if (cam != null) cam.enabled = false;
        }
    }

    void Start()
    {
        if (Application.isBatchMode) return;
        FindDrone();
        SnapToPosition();
    }

    void OnEnable()
    {
        if (Application.isBatchMode) return;
        FindDrone();
        SnapToPosition();
    }

    private void FindDrone()
    {
        if (droneTransform == null)
        {
            var area0 = GameObject.Find("TrainingArea_0");
            if (area0 != null)
            {
                var droneInArea = area0.transform.Find("Drone_Agent");
                if (droneInArea != null) droneTransform = droneInArea;
            }
            if (droneTransform == null)
            {
                var drone = GameObject.Find("Drone_Agent");
                if (drone != null) droneTransform = drone.transform;
            }
        }
    }

    private void SnapToPosition()
    {
        if (droneTransform == null) return;
        if (thirdPersonMode)
        {
            transform.position = droneTransform.TransformPoint(thirdPersonOffset);
            transform.rotation = Quaternion.LookRotation(droneTransform.position + Vector3.up * 0.2f - transform.position);
        }
        else
        {
            transform.position = droneTransform.TransformPoint(fpvOffset);
            transform.rotation = droneTransform.rotation * Quaternion.Euler(tiltAngle, 0f, 0f);
        }
    }

    void LateUpdate()
    {
        if (droneTransform == null)
        {
            FindDrone();
            if (droneTransform == null) return;
        }

        // Alternar entre FPV y Tercera Persona con la tecla C
        if (UnityEngine.InputSystem.Keyboard.current != null &&
            UnityEngine.InputSystem.Keyboard.current.cKey.wasPressedThisFrame)
        {
            ToggleCameraMode();
        }

        if (thirdPersonMode)
        {
            // Tercera persona suave: posición detrás del dron
            Vector3 desiredPosition = droneTransform.TransformPoint(thirdPersonOffset);
            transform.position = Vector3.Lerp(transform.position, desiredPosition, smoothSpeed * Time.deltaTime);

            // Orientación mirando hacia el frente del dron y ligeramente hacia su centro
            Vector3 targetLookAt = droneTransform.position + droneTransform.forward * 2f + Vector3.up * 0.2f;
            Quaternion desiredRotation = Quaternion.LookRotation(targetLookAt - transform.position, Vector3.up);
            transform.rotation = Quaternion.Slerp(transform.rotation, desiredRotation, rotationSmoothSpeed * Time.deltaTime);
        }
        else
        {
            // FPV: Montada en la punta del dron con inclinación
            transform.position = droneTransform.TransformPoint(fpvOffset);
            transform.rotation = droneTransform.rotation * Quaternion.Euler(tiltAngle, 0f, 0f);
        }
    }
}
