using UnityEngine;
using Unity.MLAgents;

/// <summary>
/// Objetivo móvil con Curriculum Learning para entrenamiento de dron interceptor.
/// Nivel 1 (0.0): Movimiento rectilíneo uniforme a baja velocidad.
/// Nivel 2 (1.0): Trayectorias curvas (senoidales/circulares 3D) a velocidad media.
/// Nivel 3 (2.0): Evasión dinámica estándar.
/// Nivel 4 (3.0): Evasión Extrema de combate: fintas, cambios bruscos de altitud y aceleraciones.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class MovingTarget : MonoBehaviour
{
    [Header("Límites de Arena")]
    [SerializeField] private float boundaryRadius = 12f;
    [SerializeField] private float minHeight = 1.5f;
    [SerializeField] private float maxHeight = 8f;

    [Header("Parámetros de Curriculum (sobrescritos por Academy)")]
    [SerializeField] private float baseSpeed = 2.0f;
    [SerializeField] private float maxSpeed = 8.5f;         // Aumentado para mayor desafío
    [SerializeField] private float evasionIntensity = 0f;

    [Header("Movimiento")]
    [SerializeField] private float directionChangeInterval = 2.5f;
    [SerializeField] private float smoothTime = 0.4f;        // Respuesta más rápida del evasor

    // Referencia al interceptor para evasión reactiva
    [HideInInspector] public Transform interceptor;

    private Rigidbody rb;
    private Vector3 currentDirection;
    private Vector3 targetVelocity;
    private Vector3 velocitySmooth;
    private float timeSinceDirectionChange;
    private float currentSpeed;

    private float curriculumLevel = 0f; // 0..3 continuo

    private float sinFrequency;
    private float sinAmplitude;
    private Vector3 orbitCenter;
    private float orbitAngle;
    private float orbitRadius;
    private bool useOrbitalMotion;
    private float jinkCooldown = 0f; // Para fintas bruscas en nivel 4

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.useGravity = false;
        rb.isKinematic = false;
        rb.linearDamping = 2f;
        rb.angularDamping = 5f;
        rb.interpolation = Application.isBatchMode ? RigidbodyInterpolation.None : RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
    }

    public void ResetTarget(Vector3 arenaCenter)
    {
        var envParams = Academy.Instance.EnvironmentParameters;
        curriculumLevel = envParams.GetWithDefault("target_difficulty", 2.0f); // Default nivel 3

        float levelFraction = Mathf.Clamp01(curriculumLevel / 3f);
        currentSpeed = Mathf.Lerp(baseSpeed, maxSpeed, levelFraction);

        Vector3 randomPos = arenaCenter + new Vector3(
            Random.Range(-boundaryRadius * 0.6f, boundaryRadius * 0.6f),
            Random.Range(minHeight, maxHeight),
            Random.Range(-boundaryRadius * 0.6f, boundaryRadius * 0.6f)
        );

        transform.position = randomPos;
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;

        currentDirection = Random.onUnitSphere;
        currentDirection.y *= 0.3f;
        currentDirection.Normalize();

        targetVelocity = currentDirection * currentSpeed;
        velocitySmooth = Vector3.zero;
        timeSinceDirectionChange = 0f;
        jinkCooldown = 0f;

        ConfigureMovementPattern();
    }

    private void ConfigureMovementPattern()
    {
        sinFrequency = Random.Range(0.8f, 2.0f);
        sinAmplitude = Mathf.Lerp(0f, 4f, Mathf.Clamp01(curriculumLevel - 0.5f));
        evasionIntensity = Mathf.Clamp01((curriculumLevel - 1f) / 2f);

        useOrbitalMotion = curriculumLevel >= 1f && Random.value > 0.4f;
        if (useOrbitalMotion)
        {
            orbitCenter = transform.position + Random.insideUnitSphere * 3f;
            orbitCenter.y = Mathf.Clamp(orbitCenter.y, minHeight, maxHeight);
            orbitRadius = Random.Range(2.5f, 6f);
            orbitAngle = Random.Range(0f, 360f);
        }

        directionChangeInterval = Mathf.Lerp(3.5f, 1.0f, Mathf.Clamp01(curriculumLevel / 3f));
    }

    void FixedUpdate()
    {
        timeSinceDirectionChange += Time.fixedDeltaTime;
        jinkCooldown -= Time.fixedDeltaTime;

        if (curriculumLevel < 1f)
        {
            UpdateLinearMotion();
        }
        else if (curriculumLevel < 2f)
        {
            UpdateCurvedMotion();
        }
        else
        {
            UpdateEvasiveMotion();
        }

        ApplyBoundaryRepulsion();

        Vector3 smoothedVelocity = Vector3.SmoothDamp(
            rb.linearVelocity, targetVelocity, ref velocitySmooth, smoothTime);

        if (float.IsFinite(smoothedVelocity.x) && float.IsFinite(smoothedVelocity.y) && float.IsFinite(smoothedVelocity.z))
        {
            rb.linearVelocity = smoothedVelocity;
        }
        else
        {
            rb.linearVelocity = Vector3.zero;
            velocitySmooth = Vector3.zero;
        }

        if (rb.linearVelocity.sqrMagnitude > 0.1f)
        {
            Vector3 velNorm = rb.linearVelocity.normalized;
            if (Mathf.Abs(Vector3.Dot(velNorm, Vector3.up)) < 0.999f)
            {
                Quaternion lookRot = Quaternion.LookRotation(velNorm, Vector3.up);
                transform.rotation = Quaternion.Slerp(transform.rotation, lookRot, Time.fixedDeltaTime * 4f);
            }
        }
    }

    private void UpdateLinearMotion()
    {
        if (timeSinceDirectionChange >= directionChangeInterval)
        {
            Vector3 newDir = Random.onUnitSphere;
            newDir.y *= 0.3f;
            currentDirection = Vector3.Slerp(currentDirection, newDir.normalized, 0.5f).normalized;
            timeSinceDirectionChange = 0f;
        }
        targetVelocity = currentDirection * currentSpeed;
    }

    private void UpdateCurvedMotion()
    {
        if (useOrbitalMotion)
        {
            orbitAngle += currentSpeed / orbitRadius * Time.fixedDeltaTime * Mathf.Rad2Deg;

            Vector3 orbitTarget = orbitCenter + new Vector3(
                Mathf.Cos(orbitAngle * Mathf.Deg2Rad) * orbitRadius,
                Mathf.Sin(Time.time * sinFrequency) * sinAmplitude * 0.5f,
                Mathf.Sin(orbitAngle * Mathf.Deg2Rad) * orbitRadius
            );

            Vector3 toOrbit = (orbitTarget - transform.position);
            targetVelocity = toOrbit.normalized * currentSpeed;
        }
        else
        {
            if (timeSinceDirectionChange >= directionChangeInterval)
            {
                Vector3 newDir = Random.onUnitSphere;
                newDir.y *= 0.4f;
                currentDirection = Vector3.Slerp(currentDirection, newDir.normalized, 0.6f).normalized;
                timeSinceDirectionChange = 0f;
            }

            Vector3 perpendicular = Vector3.Cross(currentDirection, Vector3.up).normalized;
            float sinOffset = Mathf.Sin(Time.time * sinFrequency) * sinAmplitude;
            float verticalOsc = Mathf.Cos(Time.time * sinFrequency * 0.7f) * sinAmplitude * 0.4f;

            targetVelocity = (currentDirection * currentSpeed)
                + (perpendicular * sinOffset)
                + (Vector3.up * verticalOsc);
        }
    }

    private void UpdateEvasiveMotion()
    {
        UpdateCurvedMotion();

        if (interceptor != null)
        {
            Vector3 toInterceptor = interceptor.position - transform.position;
            float distToInterceptor = toInterceptor.magnitude;

            if (distToInterceptor < 10f) // Radio de detección ampliado
            {
                Vector3 awayDir = -toInterceptor.normalized;
                Vector3 perpDir = Vector3.Cross(awayDir, Vector3.up).normalized;

                float urgency = Mathf.Clamp01(1f - distToInterceptor / 10f);
                float evasionForce = urgency * evasionIntensity * currentSpeed * 1.8f;

                float perpSign = Mathf.Sign(Mathf.Sin(Time.time * 2.5f + transform.position.x));

                targetVelocity += awayDir * evasionForce * 0.4f;
                targetVelocity += perpDir * perpSign * evasionForce * 0.6f;

                float altChange = Mathf.Sin(Time.time * 3.5f) * evasionForce * 0.35f;
                targetVelocity.y += altChange;

                // Finta brusca en nivel extremo (nivel >= 2.5) cuando el interceptor está muy cerca
                if (curriculumLevel >= 2.5f && distToInterceptor < 4f && jinkCooldown <= 0f)
                {
                    Vector3 jinkDir = Vector3.Cross(toInterceptor.normalized, Random.onUnitSphere).normalized;
                    targetVelocity += jinkDir * currentSpeed * 1.2f;
                    jinkCooldown = 1.2f; // Cooldown entre fintas
                }
            }
        }

        if (targetVelocity.magnitude > maxSpeed * 1.2f)
        {
            targetVelocity = targetVelocity.normalized * maxSpeed * 1.2f;
        }
    }

    private void ApplyBoundaryRepulsion()
    {
        Vector3 localPos = transform.parent != null
            ? transform.parent.InverseTransformPoint(transform.position)
            : transform.position;

        Vector3 repulsion = Vector3.zero;
        float margin = 2f;

        if (Mathf.Abs(localPos.x) > boundaryRadius - margin)
            repulsion.x = -Mathf.Sign(localPos.x) * currentSpeed;
        if (Mathf.Abs(localPos.z) > boundaryRadius - margin)
            repulsion.z = -Mathf.Sign(localPos.z) * currentSpeed;

        if (localPos.y < minHeight + 0.5f)
            repulsion.y = currentSpeed * 0.5f;
        else if (localPos.y > maxHeight - 0.5f)
            repulsion.y = -currentSpeed * 0.5f;

        if (repulsion.sqrMagnitude > 0.01f)
        {
            targetVelocity += repulsion;
            currentDirection = targetVelocity.normalized;
        }
    }
}
