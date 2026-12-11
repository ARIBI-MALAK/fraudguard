# FraudGuard — exemples PowerShell pour POST /predict (démonstration)
# Prérequis: API démarrée sur http://127.0.0.1:8000
# Ces exemples sont synthétiques. SUSPICIOUS ≠ fraude confirmée.

$ErrorActionPreference = "Stop"
$base = "http://127.0.0.1:8000"

function New-FeatureBody {
    param(
        [string]$TransactionId,
        [double]$Amount,
        [double]$VSeed = 0.0
    )
    $body = @{ transaction_id = $TransactionId; Amount = $Amount }
    1..28 | ForEach-Object {
        $body["V$_"] = [math]::Round(($VSeed + ($_ * 0.01) - 0.15), 4)
    }
    return $body
}

Write-Host "1) Transaction a faible risque (attendu: NORMAL / NOT_REQUIRED)" -ForegroundColor Cyan
$low = New-FeatureBody -TransactionId "demo-low-$(Get-Random)" -Amount 12.5 -VSeed 0.0
$r1 = Invoke-RestMethod -Uri "$base/predict" -Method Post -ContentType "application/json" -Body ($low | ConvertTo-Json)
$r1 | Select-Object transaction_id, prediction, risk_score, risk_level, review_status | Format-List

Write-Host "2) Transaction a montant eleve (le score depend du moteur; peut etre NORMAL ou SUSPICIOUS)" -ForegroundColor Cyan
$high = New-FeatureBody -TransactionId "demo-amount-$(Get-Random)" -Amount 150.0 -VSeed -1.35
# Aligné sur l'exemple documenté
$high.V1 = -1.35; $high.V2 = 0.45; $high.V3 = 1.20; $high.V4 = -0.85; $high.V5 = 0.32
$high.V6 = -0.21; $high.V7 = 0.15; $high.V8 = -0.12; $high.V9 = 0.54; $high.V10 = -0.42
$high.V11 = 0.18; $high.V12 = -0.65; $high.V13 = 0.22; $high.V14 = -0.91; $high.V15 = 0.31
$high.V16 = -0.17; $high.V17 = 0.28; $high.V18 = -0.33; $high.V19 = 0.41; $high.V20 = -0.14
$high.V21 = 0.26; $high.V22 = -0.19; $high.V23 = 0.12; $high.V24 = -0.08; $high.V25 = 0.17
$high.V26 = -0.11; $high.V27 = 0.09; $high.V28 = -0.05
$r2 = Invoke-RestMethod -Uri "$base/predict" -Method Post -ContentType "application/json" -Body ($high | ConvertTo-Json)
$r2 | Select-Object transaction_id, prediction, risk_score, risk_level, review_status | Format-List

Write-Host "3) Si review_status = PENDING_REVIEW, exemple de faux positif humain:" -ForegroundColor Cyan
if ($r2.review_status -eq "PENDING_REVIEW") {
    $detail = Invoke-RestMethod -Uri "$base/transactions/$($r2.transaction_id)"
    $review = @{
        status = "FALSE_POSITIVE"
        comment = "Exemple demo: comportement considere non frauduleux apres examen."
        reviewer_id = "demo-analyst"
        expected_version = $detail.review.version
    } | ConvertTo-Json
    $r3 = Invoke-RestMethod -Uri "$base/transactions/$($r2.transaction_id)/review" -Method Post -ContentType "application/json" -Body $review
    $r3.review | Format-List
} else {
    Write-Host "Pas de revue humaine requise pour cet exemple." -ForegroundColor Yellow
}

Write-Host "Operational stats:" -ForegroundColor Cyan
Invoke-RestMethod -Uri "$base/stats/operational" | Format-List total_received, pending_review, confirmed_fraud, false_positive, not_required
