using UnityEngine;

public class DronePropeller : MonoBehaviour
{
    [SerializeField] private float maxRpm = 3000f;
    [SerializeField] private Vector3 rotationAxis = Vector3.up;

    void Awake()
    {
        if (Application.isBatchMode) enabled = false;
    }

    void Update()
    {
        transform.Rotate(rotationAxis * maxRpm * Time.deltaTime, Space.Self);
    }
}
