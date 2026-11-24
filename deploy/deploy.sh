#!/usr/bin/env bash
# Deploy CHIP to Azure Container Apps, then smoke-test the live URL.
#
#   ./deploy/deploy.sh --what-if     preview the deployment; only registers the providers and
#                                    creates the empty resource group (both free)
#   ./deploy/deploy.sh               deploy (or update) and smoke-test
#   ./deploy/deploy.sh --smoke       smoke-test the existing deployment only
#   ./deploy/deploy.sh --retrain     run the retrain job now, wait for it, show its report
#
# Settings (environment variables, all optional):
#   CHIP_RG          resource group                  default chip-rg
#   CHIP_LOCATION    region                          default canadacentral
#   CHIP_IMAGE       linux/amd64 image               default ghcr.io/aloshi456/chip:latest
#   CHIP_MIN_REPLICAS  0 = scale to zero, 1 = warm   default 0
#   CHIP_RETRAIN_SCHEDULE  cron, UTC               default 0 7 * * * (daily)
#   GHCR_USERNAME / GHCR_TOKEN   only for a private image (token needs read:packages)
#   CHIP_LLM_BASE_URL / CHIP_LLM_MODEL / CHIP_LLM_API_KEY   optional LLM handoff
#
# The API key is generated on the first run and kept in deploy/.chip-api-key (git-ignored).
# Remove everything:  az group delete -n "$CHIP_RG"
set -euo pipefail

RG="${CHIP_RG:-chip-rg}"
LOCATION="${CHIP_LOCATION:-canadacentral}"
IMAGE="${CHIP_IMAGE:-ghcr.io/aloshi456/chip:latest}"
MIN_REPLICAS="${CHIP_MIN_REPLICAS:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
KEY_FILE="$HERE/.chip-api-key"
MODE="${1:-deploy}"

export PYTHONWARNINGS=ignore   # silence the CLI's SyntaxWarnings on Python 3.14

log() { printf '\n[deploy] %s\n' "$*" >&2; }
die() { printf '[deploy] error: %s\n' "$*" >&2; exit 1; }

command -v az >/dev/null || die "Azure CLI not found (brew install azure-cli)"
command -v curl >/dev/null || die "curl not found"
az account show >/dev/null 2>&1 || die "not signed in: run az login"
log "subscription: $(az account show --query name -o tsv)   group: $RG   region: $LOCATION"

api_key() {
    if [[ ! -s "$KEY_FILE" ]]; then
        (umask 077; openssl rand -hex 24 > "$KEY_FILE")
        log "generated a new API key in $KEY_FILE"
    fi
    tr -d '\n' < "$KEY_FILE"
}

smoke() {
    local url key code body out
    url="$(az deployment group show -g "$RG" -n chip --query properties.outputs.url.value -o tsv 2>/dev/null || true)"
    [[ -n "$url" ]] || die "no CHIP deployment in $RG: run ./deploy/deploy.sh first"
    key="$(api_key)"
    log "smoke test $url (a cold start can take up to a few minutes)"
    for _ in $(seq 1 60); do
        code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$url/health" || true)"
        [[ "$code" == 200 ]] && break
        sleep 5
    done
    [[ "$code" == 200 ]] || die "/health never returned 200 (last: $code); check the app's log stream in the Azure portal"
    echo "  /health                    200"

    body='{"state":{"platform":"P1","firmware":"4.5","test_stage":"System Test","failure_code":"DIMM_INIT_FAIL","log_text":"DIMM B2 failed memory training","tried":[]}}'
    code="$(curl -s -o /dev/null -w '%{http_code}' -X POST "$url/v1/rank_actions" \
        -H 'content-type: application/json' -d "$body")"
    echo "  rank_actions without key   $code (want 401)"
    [[ "$code" == 401 ]] || die "the API answered without a key"

    out="$(curl -fsS -X POST "$url/v1/rank_actions" -H 'content-type: application/json' \
        -H "authorization: Bearer $key" -d "$body")" || die "rank_actions with the key failed"
    echo "  rank_actions with key      200: ${out:0:160}..."
    log "OK. URL: $url   API key: $KEY_FILE"
}

retrain_now() {
    local job="chip-retrain" run status
    run="$(az containerapp job start -g "$RG" -n "$job" --query name -o tsv)" \
        || die "could not start $job: run ./deploy/deploy.sh first"
    log "started $run (training on CPU takes several minutes)"
    for _ in $(seq 1 120); do
        status="$(az containerapp job execution show -g "$RG" -n "$job" --job-execution-name "$run" \
            --query properties.status -o tsv)"
        [[ "$status" == Running || "$status" == Processing ]] || break
        sleep 15
    done
    echo "  $run: $status"
    [[ "$status" == Succeeded ]] || die "retrain $status; logs: az containerapp job logs show -g $RG -n $job --execution $run --container retrain"
    log "retrain_report.json from the share:"
    local share tmp
    share="$(az deployment group show -g "$RG" -n chip --query properties.outputs.storageAccount.value -o tsv)"
    tmp="$(mktemp)"
    az storage file download --account-name "$share" -s chip-data -p retrain_report.json --dest "$tmp" \
        --auth-mode key --only-show-errors -o none && cat "$tmp"; echo
    rm -f "$tmp"
    log "a running app loads a promoted model within about two minutes; /health shows model_updated"
}

if [[ "$MODE" == "--smoke" ]]; then smoke; exit 0; fi
if [[ "$MODE" == "--retrain" ]]; then retrain_now; exit 0; fi
[[ "$MODE" == "deploy" || "$MODE" == "--what-if" ]] || die "unknown option $MODE"

log "registering resource providers (one-time, free)"
for p in Microsoft.App Microsoft.OperationalInsights Microsoft.Storage; do
    state="$(az provider show -n "$p" --query registrationState -o tsv)"
    if [[ "$state" != "Registered" ]]; then
        echo "  $p: $state -> registering"
        az provider register -n "$p" --wait -o none
    fi
done

az group create -n "$RG" -l "$LOCATION" -o none

# Secure parameters go through a private temp file, not the command line.
PARAMS="$(mktemp)"
trap 'rm -f "$PARAMS"' EXIT
chmod 600 "$PARAMS"
API_KEY="$(api_key)" IMAGE="$IMAGE" MIN_REPLICAS="$MIN_REPLICAS" python3 - "$PARAMS" <<'PY'
import json, os, sys
e = os.environ
p = {
    "image": e["IMAGE"],
    "apiKey": e["API_KEY"],
    "minReplicas": int(e["MIN_REPLICAS"]),
    "registryUsername": e.get("GHCR_USERNAME", ""),
    "registryPassword": e.get("GHCR_TOKEN", ""),
    "llmBaseUrl": e.get("CHIP_LLM_BASE_URL", ""),
    "llmModel": e.get("CHIP_LLM_MODEL", ""),
    "llmApiKey": e.get("CHIP_LLM_API_KEY", ""),
}
if e.get("CHIP_RETRAIN_SCHEDULE"):
    p["retrainSchedule"] = e["CHIP_RETRAIN_SCHEDULE"]
json.dump({"$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#",
           "contentVersion": "1.0.0.0", "parameters": {k: {"value": v} for k, v in p.items()}},
          open(sys.argv[1], "w"))
PY

if [[ "$MODE" == "--what-if" ]]; then
    log "what-if: nothing will be changed"
    az deployment group what-if -g "$RG" -f "$HERE/main.bicep" -p "@$PARAMS"
    exit 0
fi

log "deploying $IMAGE"
az deployment group create -g "$RG" -n chip -f "$HERE/main.bicep" -p "@$PARAMS" \
    --query properties.outputs -o json
smoke
