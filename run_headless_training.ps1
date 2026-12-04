param(
    [string]$Config = "drone_config.yaml",
    [string]$RunId = "drone_headless_1",
    [int]$NumEnvs = 4,
    [float]$TimeScale = 20,
    [int]$BasePort = 5020
)

$MlAgentsLearn = if ($env:MLAGENTS_LEARN) { $env:MLAGENTS_LEARN } else { "mlagents-learn" }
$EnvExe = Join-Path $PSScriptRoot "Builds\DroneHeadless\DroneHeadless.exe"

if (-not (Test-Path $EnvExe)) {
    Write-Error "No se encontro $EnvExe. Compila primero con HeadlessTrainingBuilder.BuildHeadless16Arenas."
    exit 1
}

& $MlAgentsLearn $Config `
    --env="$EnvExe" `
    --num-envs=$NumEnvs `
    --no-graphics `
    --time-scale=$TimeScale `
    --base-port=$BasePort `
    --run-id=$RunId `
    --force
