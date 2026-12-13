# D5.4 — Demo POST /external-fraud/predict and GET /external-fraud/health (synthetic data only).
# Prerequisite: API running, e.g.  python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

$ErrorActionPreference = "Stop"
$BaseUrl = if ($env:API_BASE_URL) { $env:API_BASE_URL } else { "http://127.0.0.1:8000" }

function Invoke-FraudApi {
    param(
        [string]$Method,
        [string]$Path,
        [object]$Body = $null
    )
    $uri = "$BaseUrl$Path"
  if ($Body -ne $null) {
        return Invoke-RestMethod -Method $Method -Uri $uri -ContentType "application/json" -Body ($Body | ConvertTo-Json -Depth 6)
    }
    return Invoke-RestMethod -Method $Method -Uri $uri
}

Write-Host "=== GET /external-fraud/health ===" -ForegroundColor Cyan
try {
    $health = Invoke-FraudApi -Method GET -Path "/external-fraud/health"
    $health | ConvertTo-Json
} catch {
    Write-Host "Health request failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

$common = @{
    trans_date_trans_time = "2020-03-15 14:22:10"
    merchant             = "fraud_Rippin, Kub and Mann"
    category             = "grocery_pos"
    gender               = "F"
    state                = "NC"
    city_pop             = 3495
    job                  = "Analyst"
    dob                  = "1988-03-09"
    lat                  = 36.0788
    long                 = -81.1781
    merch_lat            = 36.011293
    merch_long           = -82.048315
}

$cases = @(
    @{ name = "normal_low_amount"; body = @{ amt = 12.50 } }
    @{ name = "high_amount"; body = @{ amt = 8500.00; category = "travel" } }
    @{ name = "unknown_category"; body = @{ amt = 40.00; category = "unknown_cat_xyz" } }
)

foreach ($case in $cases) {
    Write-Host "`n=== POST /external-fraud/predict — $($case.name) ===" -ForegroundColor Cyan
    $body = @{}
    $common.GetEnumerator() | ForEach-Object { $body[$_.Key] = $_.Value }
    $case.body.GetEnumerator() | ForEach-Object { $body[$_.Key] = $_.Value }
    try {
        $result = Invoke-FraudApi -Method POST -Path "/external-fraud/predict" -Body $body
        $result | ConvertTo-Json
    } catch {
        $resp = $_.ErrorDetails.Message
        Write-Host "HTTP error: $resp" -ForegroundColor Yellow
    }
}

Write-Host "`nDone. Synthetic transactions only — no real PII." -ForegroundColor Green