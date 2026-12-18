# push_to_github.ps1
# Creates a GitHub repo and pushes all project files in one clean commit.
#
# BEFORE RUNNING:
#   1. Create a Personal Access Token at: https://github.com/settings/tokens/new
#      - Note name: "rag-upload"
#      - Expiration: 7 days
#      - Scope: check "repo" (Full control of private repositories)
#      - Click "Generate token" and copy it
#   2. In PowerShell, set these two variables:
#        $env:GITHUB_TOKEN    = "ghp_xxxxxxxxxxxx"
#        $env:GITHUB_USERNAME = "your-github-username"
#   3. Update $SourceDir below to point to where you saved the rag-system folder
#   4. Run:  .\push_to_github.ps1

param(
    [string]$SourceDir   = $PSScriptRoot,
    [string]$RepoName    = "production-rag-system",
    [string]$Description = "Production RAG system: hybrid search (BM25 + pgvector), cross-encoder reranking, query rewriting, and eval harness measuring Recall@k and answer faithfulness"
)

$Token = $env:GITHUB_TOKEN
$User  = $env:GITHUB_USERNAME

if (-not $Token)       { Write-Error "Set `$env:GITHUB_TOKEN first";    exit 1 }
if (-not $User)        { Write-Error "Set `$env:GITHUB_USERNAME first"; exit 1 }
if (-not (Test-Path $SourceDir)) { Write-Error "SourceDir not found: $SourceDir"; exit 1 }

$Headers = @{
    Authorization          = "Bearer $Token"
    "User-Agent"           = "rag-upload/1.0"
    Accept                 = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
}
$Base = "https://api.github.com"

function Invoke-GH {
    param([string]$Uri, [string]$Method = "GET", [string]$Body = $null)
    $params = @{ Uri = $Uri; Method = $Method; Headers = $Headers; ContentType = "application/json" }
    if ($Body) { $params.Body = $Body }
    Invoke-RestMethod @params
}

# ── 1. Create the repo ───────────────────────────────────────────────────────
Write-Host "`n[1/4] Creating repository '$RepoName'..." -ForegroundColor Cyan
$repoJson = @{ name = $RepoName; description = $Description; private = $false; auto_init = $false } | ConvertTo-Json
$repo = Invoke-GH -Uri "$Base/user/repos" -Method POST -Body $repoJson
Write-Host "      $($repo.html_url)" -ForegroundColor Green
Start-Sleep -Seconds 1

# ── 2. Create git blobs for every file ──────────────────────────────────────
Write-Host "`n[2/4] Uploading files as git blobs..." -ForegroundColor Cyan
$treeItems = [System.Collections.Generic.List[hashtable]]::new()
$absSource = (Resolve-Path $SourceDir).Path

Get-ChildItem -Path $SourceDir -Recurse -File | Where-Object {
    # Skip .env (secrets), .git internals, and Python cache
    $_.Name -ne ".env" -and
    $_.Name -ne "push_to_github.ps1" -and
    $_.FullName -notlike "$absSource\rag-system\*" -and
    $_.FullName -notmatch '\\\.git\\' -and
    $_.FullName -notmatch '\\__pycache__\\'
} | ForEach-Object {
    $rel  = $_.FullName.Substring($absSource.Length + 1).Replace("\", "/")
    $b64  = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($_.FullName))
    $blob = Invoke-GH -Uri "$Base/repos/$User/$RepoName/git/blobs" -Method POST `
                      -Body (@{ content = $b64; encoding = "base64" } | ConvertTo-Json)
    $treeItems.Add(@{ path = $rel; mode = "100644"; type = "blob"; sha = $blob.sha })
    Write-Host "      ✓ $rel" -ForegroundColor Gray
}

# ── 3. Create the file tree ──────────────────────────────────────────────────
Write-Host "`n[3/4] Creating git tree ($($treeItems.Count) files)..." -ForegroundColor Cyan
$treeJson = @{ tree = $treeItems.ToArray() } | ConvertTo-Json -Depth 10
$tree = Invoke-GH -Uri "$Base/repos/$User/$RepoName/git/trees" -Method POST -Body $treeJson

# ── 4. Single initial commit + update HEAD ───────────────────────────────────
Write-Host "`n[4/4] Creating initial commit..." -ForegroundColor Cyan
$commitMsg = "feat: initial production RAG system`n`n- Hybrid search: BM25 (rank-bm25) + pgvector, fused with Reciprocal Rank Fusion`n- Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)`n- Query rewriting via Claude`n- FastAPI server with /query, /health, /stats`n- Eval harness: Recall@5/10, faithfulness, answer relevancy`n- Docker Compose + pgvector setup"
$commitJson = @{ message = $commitMsg; tree = $tree.sha; parents = @() } | ConvertTo-Json
$commit = Invoke-GH -Uri "$Base/repos/$User/$RepoName/git/commits" -Method POST -Body $commitJson

$refJson = @{ ref = "refs/heads/main"; sha = $commit.sha } | ConvertTo-Json
Invoke-GH -Uri "$Base/repos/$User/$RepoName/git/refs" -Method POST -Body $refJson | Out-Null

Write-Host "`n✓ Done! Your repo is live at:" -ForegroundColor Green
Write-Host "  $($repo.html_url)" -ForegroundColor Cyan
Write-Host "`n  Share this link on your resume and LinkedIn." -ForegroundColor White
