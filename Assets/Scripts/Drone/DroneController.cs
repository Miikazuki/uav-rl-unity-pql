using UnityEngine;

[RequireComponent(typeof(Rigidbody))]
public class DroneController : MonoBehaviour
{
    [Header("Referencias")]
    [SerializeField] private Transform centerOfMass;

    [Header("Parámetros de Vuelo Físico")]
    [SerializeField] private float hoverForce = 9.81f;
    [SerializeField] private float throttlePower = 14f;
    [SerializeField] private float pitchPower = 5.0f;
    [SerializeField] private float rollPower = 4.5f;
    [SerializeField] private float yawPower = 3.2f;

    [Header("Resistencia Aerodinámica Realista")]
    [SerializeField] private float targetLinearDamping = 1.1f;   // Fricción aerodinámica natural
    [SerializeField] private float targetAngularDamping = 2.8f;  // Inercia rotacional fluida

    [Header("Estabilización Automática (Auto-leveling)")]
    [SerializeField] private float autoLevelSpeed = 2.0f;

    [Header("Estabilidad Direccional Suave")]
    [SerializeField] private float directionalStabilityStrength = 1.2f;
    [SerializeField] private float maxAngularRate = 5f;

    private Rigidbody rb;

    public float Throttle { get; set; }
    public float Pitch { get; set; }
    public float Roll { get; set; }
    public float Yaw { get; set; }

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
        if (centerOfMass != null)
        {
            rb.centerOfMass = centerOfMass.localPosition;
        }
        ApplyDamping();
    }

    void OnValidate()
    {
        if (rb == null) rb = GetComponent<Rigidbody>();
        ApplyDamping();
    }

    public void ApplyDamping()
    {
        if (rb != null)
        {
            rb.linearDamping = targetLinearDamping;
            rb.angularDamping = targetAngularDamping;
        }
    }

    void FixedUpdate()
    {
        ApplyForces();
        ApplyDirectionalStability();
        AutoLevel();
        ClampAngularVelocity();
    }

    private void ApplyForces()
    {
        // Fuerza de sustentación vertical pura a través de los rotores
        float totalUpForce = Mathf.Max(0f, (rb.mass * hoverForce) + (Throttle * throttlePower));
        rb.AddForce(transform.up * totalUpForce, ForceMode.Force);

        // Torques de orientación físicamente realistas
        Vector3 torque = new Vector3(
            Pitch * pitchPower,
            Yaw * yawPower,
            -Roll * rollPower
        );

        rb.AddRelativeTorque(torque, ForceMode.Force);
    }

    private void ApplyDirectionalStability()
    {
        Vector3 velHoriz = Vector3.ProjectOnPlane(rb.linearVelocity, Vector3.up);

        if (velHoriz.magnitude > 1.5f)
        {
            Vector3 forwardHoriz = Vector3.ProjectOnPlane(transform.forward, Vector3.up).normalized;
            Vector3 velHorizNorm = velHoriz.normalized;

            if (forwardHoriz.sqrMagnitude > 0.1f)
            {
                Vector3 yawTorque = Vector3.Cross(forwardHoriz, velHorizNorm);
                if (IsFinite(yawTorque))
                {
                    rb.AddTorque(yawTorque * directionalStabilityStrength, ForceMode.Acceleration);
                }
            }
        }
    }

    private void AutoLevel()
    {
        // Auto-nivelación suave cuando los mandos de inclinación están cerca de cero
        if (Mathf.Abs(Pitch) < 0.08f && Mathf.Abs(Roll) < 0.08f)
        {
            Vector3 predictedUp = transform.up;
            float angSpeed = rb.angularVelocity.magnitude;
            if (angSpeed > 1e-4f)
            {
                predictedUp = Quaternion.AngleAxis(
                    angSpeed * Mathf.Rad2Deg * autoLevelSpeed / 10f,
                    rb.angularVelocity / angSpeed
                ) * transform.up;
            }

            Vector3 torqueVector = Vector3.Cross(predictedUp, Vector3.up);
            if (IsFinite(torqueVector))
            {
                rb.AddTorque(torqueVector * autoLevelSpeed, ForceMode.Acceleration);
            }
        }
    }

    private static bool IsFinite(Vector3 v) =>
        float.IsFinite(v.x) && float.IsFinite(v.y) && float.IsFinite(v.z);

    private void ClampAngularVelocity()
    {
        Vector3 angVel = rb.angularVelocity;
        angVel.x = Mathf.Clamp(angVel.x, -maxAngularRate, maxAngularRate);
        angVel.y = Mathf.Clamp(angVel.y, -maxAngularRate, maxAngularRate);
        angVel.z = Mathf.Clamp(angVel.z, -maxAngularRate, maxAngularRate);
        rb.angularVelocity = angVel;
    }
}
