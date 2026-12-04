using UnityEngine;
using UnityEngine.InputSystem;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;

[RequireComponent(typeof(Rigidbody))]
[RequireComponent(typeof(DroneController))]
public class DroneAgent : Agent
{
    [Header("Objetivo (Target)")]
    [SerializeField] private Transform target;

    [Header("Límites de Arena / Reset")]
    [SerializeField] private float boundaryRadius = 15f;
    [SerializeField] private float maxHeight = 10f;

    [Header("Guiado Aerodinámico Continuo (Navegación Proporcional Natural)")]
    [Tooltip("Ajusta los mandos de vuelo (Pitch, Roll, Yaw, Throttle) para una intercepción fluida y realista")]
    [SerializeField] private bool enableAerodynamicGuidance = true;
    [SerializeField] private float guidanceRange = 10f;
    [SerializeField] private float leadTimeHorizon = 0.8f;

    [Header("Reward Shaping")]
    [SerializeField] private float successReward = 8.0f;
    [SerializeField] private float failureReward = -1.0f;
    [SerializeField] private float alignmentRewardScale = 0.03f;
    [SerializeField] private float approachRewardScale = 0.08f;
    [SerializeField] private float lateralDriftPenaltyScale = 0.015f;
    [SerializeField] private float wobblePenaltyScale = 0.005f;
    [SerializeField] private float actionSmoothnessPenaltyScale = 0.002f;
    [SerializeField] private float stepPenalty = -0.0005f;
    [SerializeField] private float captureRadius = 0.95f;

    [Header("Suavizado de Mandos")]
    [SerializeField] private float actionSmoothingFactor = 0.25f;

    private Rigidbody rb;
    private DroneController droneController;
    private MovingTarget movingTarget;
    private Rigidbody targetRb;
    private int episodeStepCounter = 0;
    private float previousDistance;

    private float[] previousActions = new float[4];
    private float[] smoothedActions = new float[4];
    private bool effectiveAerodynamicGuidance;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        droneController = GetComponent<DroneController>();
        effectiveAerodynamicGuidance = enableAerodynamicGuidance;

        if (target != null)
        {
            movingTarget = target.GetComponent<MovingTarget>();
            targetRb = target.GetComponent<Rigidbody>();
        }
    }

    public override void OnEpisodeBegin()
    {
        episodeStepCounter = 0;

        float guidanceParam = Academy.Instance.EnvironmentParameters.GetWithDefault(
            "enable_guidance", enableAerodynamicGuidance ? 1f : 0f);
        effectiveAerodynamicGuidance = guidanceParam > 0.5f;

        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        transform.localPosition = new Vector3(0f, 1.5f, 0f);
        transform.localRotation = Quaternion.identity;

        droneController.Throttle = 0f;
        droneController.Pitch = 0f;
        droneController.Roll = 0f;
        droneController.Yaw = 0f;

        for (int i = 0; i < 4; i++)
        {
            previousActions[i] = 0f;
            smoothedActions[i] = 0f;
        }

        if (movingTarget != null)
        {
            movingTarget.interceptor = transform;
            Vector3 arenaCenter = transform.parent != null
                ? transform.parent.position
                : Vector3.zero;
            movingTarget.ResetTarget(arenaCenter);
        }
        else if (target != null)
        {
            float randomX = Random.Range(-2.5f, 2.5f);
            float randomY = Random.Range(1.5f, 3.5f);
            float randomZ = Random.Range(2.0f, 4.5f);
            target.localPosition = new Vector3(randomX, randomY, randomZ);
        }

        if (target != null)
            previousDistance = Vector3.Distance(transform.position, target.position);
    }

    /// <summary>
    /// Calcula el punto de encuentro futuro mediante navegación proporcional suave.
    /// </summary>
    public Vector3 GetInterceptionAimPoint()
    {
        if (target == null) return transform.position + transform.forward * 5f;

        Vector3 toTarget = target.position - transform.position;
        float dist = toTarget.magnitude;
        Vector3 targetVel = targetRb != null ? targetRb.linearVelocity : Vector3.zero;

        // Tiempo estimado de impacto proporcional a la distancia y velocidad de aproximación
        float speed = Mathf.Max(rb.linearVelocity.magnitude, 2.5f);
        float timeToHit = Mathf.Clamp(dist / speed, 0.05f, leadTimeHorizon);

        return target.position + (targetVel * timeToHit);
    }

    private static float Sanitize(float v) =>
        float.IsFinite(v) ? Mathf.Clamp(v, -100f, 100f) : 0f;

    private static Vector3 Sanitize(Vector3 v) =>
        new Vector3(Sanitize(v.x), Sanitize(v.y), Sanitize(v.z));

    public override void CollectObservations(VectorSensor sensor)
    {
        if (target == null) return;

        Vector3 aimPoint = GetInterceptionAimPoint();

        Vector3 toAim = transform.InverseTransformPoint(aimPoint);
        sensor.AddObservation(Sanitize(toAim / boundaryRadius));

        Vector3 relativeVelocity = Vector3.zero;
        if (targetRb != null)
            relativeVelocity = targetRb.linearVelocity - rb.linearVelocity;
        else
            relativeVelocity = -rb.linearVelocity;
        sensor.AddObservation(Sanitize(transform.InverseTransformDirection(relativeVelocity) / 10f));

        sensor.AddObservation(Sanitize(transform.up));
        sensor.AddObservation(Sanitize(transform.forward));

        sensor.AddObservation(Sanitize(transform.InverseTransformDirection(rb.linearVelocity) / 10f));
        sensor.AddObservation(Sanitize(transform.InverseTransformDirection(rb.angularVelocity) / 10f));

        sensor.AddObservation(Sanitize(transform.InverseTransformDirection(Physics.gravity.normalized)));

        sensor.AddObservation(Sanitize(transform.localPosition.y / maxHeight));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        episodeStepCounter++;

        if (!float.IsFinite(transform.localPosition.x) ||
            !float.IsFinite(transform.localPosition.y) ||
            !float.IsFinite(transform.localPosition.z))
        {
            SetReward(failureReward);
            EndEpisode();
            return;
        }

        float[] rawActions = new float[4];
        for (int i = 0; i < 4; i++)
        {
            float act = actions.ContinuousActions[i];
            rawActions[i] = float.IsFinite(act) ? Mathf.Clamp(act, -1f, 1f) : 0f;
        }

        // === GUIADO AERODINÁMICO FLUIDO (Controlador de Actitud Físico) ===
        // Todos los ajustes se aplican como comandos de palanca (Throttle, Pitch, Roll, Yaw),
        // permitiendo que las físicas de Unity gobiernen el movimiento de manera 100% orgánica.
        if (effectiveAerodynamicGuidance && target != null)
        {
            Vector3 aimPoint = GetInterceptionAimPoint();
            Vector3 toAim = aimPoint - transform.position;
            float dist = toAim.magnitude;

            if (dist < guidanceRange)
            {
                float blend = Mathf.Clamp01(1f - (dist / guidanceRange));

                Vector3 localDir = transform.InverseTransformDirection(toAim.normalized);
                Vector3 horizDir = Vector3.ProjectOnPlane(toAim, Vector3.up);
                float horizDist = horizDir.magnitude;
                float heightDiff = aimPoint.y - transform.position.y;

                // 1. Throttle natural: modula empuje vertical para igualar la altura del objetivo
                float desiredThrottle = Mathf.Clamp(heightDiff * 0.8f, -0.8f, 0.9f);
                rawActions[0] = Mathf.Lerp(rawActions[0], desiredThrottle, blend * 0.65f);

                // 2. Pitch natural: inclina suavemente el dron hacia adelante para avanzar sin brusquedad
                float desiredPitch = Mathf.Clamp(localDir.z * 0.9f, -0.4f, 0.85f);
                rawActions[1] = Mathf.Lerp(rawActions[1], desiredPitch, blend * 0.70f);

                // 3. Yaw y Roll coordinados: gira el morro suavemente hacia el objetivo
                // Si está casi debajo (horizDist < 1.0m), reduce el yaw para no sobregirar
                float yawWeight = Mathf.Clamp01(horizDist / 1.5f);
                float desiredYaw = Mathf.Clamp(localDir.x * 1.8f * yawWeight, -0.8f, 0.8f);
                rawActions[3] = Mathf.Lerp(rawActions[3], desiredYaw, blend * 0.70f);

                // Alabeo natural (banca ligeramente en las curvas)
                float desiredRoll = Mathf.Clamp(localDir.x * 0.4f * yawWeight, -0.4f, 0.4f);
                rawActions[2] = Mathf.Lerp(rawActions[2], -desiredRoll, blend * 0.50f);
            }
        }

        // Suavizado EMA ligero para eliminar vibraciones sin añadir latencia
        for (int i = 0; i < 4; i++)
        {
            smoothedActions[i] = Mathf.Lerp(rawActions[i], smoothedActions[i], actionSmoothingFactor);
        }

        // Enviar exclusivamente a través del controlador físico
        droneController.Throttle = smoothedActions[0];
        droneController.Pitch    = smoothedActions[1];
        droneController.Roll     = smoothedActions[2];
        droneController.Yaw      = smoothedActions[3];

        // === REWARD SHAPING ===
        if (target != null)
        {
            Vector3 toTargetWorld = target.position - transform.position;
            float distance = toTargetWorld.magnitude;

            if (distance < captureRadius)
            {
                SetReward(successReward);
                EndEpisode();
                return;
            }

            Vector3 aimPoint = GetInterceptionAimPoint();
            Vector3 toAimWorld = aimPoint - transform.position;
            Vector3 dirToAim = toAimWorld.normalized;

            float closingSpeed = Vector3.Dot(rb.linearVelocity, dirToAim);
            AddReward(Mathf.Max(0f, closingSpeed) * approachRewardScale);

            float alignment = Vector3.Dot(transform.forward, dirToAim);
            AddReward(alignment * alignmentRewardScale);

            Vector3 lateralVelocity = rb.linearVelocity - (Vector3.Dot(rb.linearVelocity, dirToAim) * dirToAim);
            AddReward(-lateralVelocity.sqrMagnitude * lateralDriftPenaltyScale);

            AddReward(-rb.angularVelocity.sqrMagnitude * wobblePenaltyScale);

            float actionDeltaSqr = 0f;
            for (int i = 0; i < 4; i++)
            {
                float delta = rawActions[i] - previousActions[i];
                actionDeltaSqr += delta * delta;
            }
            AddReward(-actionDeltaSqr * actionSmoothnessPenaltyScale);

            AddReward(stepPenalty);
            previousDistance = distance;
        }

        for (int i = 0; i < 4; i++)
            previousActions[i] = rawActions[i];

        if (episodeStepCounter < 15) return;

        if (transform.up.y < 0.1f)
        {
            SetReward(failureReward);
            EndEpisode();
            return;
        }

        if (transform.localPosition.y < 0.15f || transform.localPosition.y > maxHeight ||
            Mathf.Abs(transform.localPosition.x) > boundaryRadius ||
            Mathf.Abs(transform.localPosition.z) > boundaryRadius)
        {
            SetReward(failureReward);
            EndEpisode();
            return;
        }
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var acts = actionsOut.ContinuousActions;
        var keyboard = Keyboard.current;
        if (keyboard == null) return;

        acts[0] = 0f;
        if (keyboard.spaceKey.isPressed) acts[0] = 1f;
        else if (keyboard.leftShiftKey.isPressed) acts[0] = -1f;

        acts[1] = 0f;
        if (keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed) acts[1] = 1f;
        else if (keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed) acts[1] = -1f;

        acts[2] = 0f;
        if (keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed) acts[2] = 1f;
        else if (keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed) acts[2] = -1f;

        acts[3] = 0f;
        if (keyboard.eKey.isPressed) acts[3] = 1f;
        else if (keyboard.qKey.isPressed) acts[3] = -1f;
    }
}
