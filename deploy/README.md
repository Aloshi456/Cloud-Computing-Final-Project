# Deploying CHIP to Azure Container Apps

`main.bicep` creates, in one resource group:

| Resource | Purpose |
| --- | --- |
| Container Apps environment `chip-wp-env` (workload-profiles mode, Consumption profile) + app `chip-app` | `chip serve` on HTTPS, 1 vCPU / 2 GiB, scales 0..1 |
| Storage account + Azure Files share `chip-data` | mounted at `/data`: case store, head, calibration, embedding cache |
| Log Analytics workspace | container logs, 30-day retention |

The API key and the optional LLM key are Container Apps secrets. `CHIP_ALLOWED_HOSTS` is set
to the app's own hostname, so `/mcp/` works behind it.

## Before the first deploy

1. `az login` and pick the subscription (`az account set -s "Azure for Students"`).
2. The image must exist. CI publishes `ghcr.io/aloshi456/chip:latest` on every merge to `main`.
   GHCR packages start **private**: either the package owner makes it public
   (GitHub → Packages → chip → Package settings → Change visibility), or export
   `GHCR_USERNAME` and `GHCR_TOKEN` (a classic token with `read:packages`).
   A locally built image on Apple Silicon is arm64 and will not run on Container Apps.

## Deploy

```bash
./deploy/deploy.sh --what-if    # preview; registers providers and creates the empty group only
./deploy/deploy.sh              # deploy or update, then smoke-test
./deploy/deploy.sh --smoke      # smoke-test the running app
```

The smoke test checks that `/health` answers, that `/v1/rank_actions` returns 401 without the key,
and that it returns a ranking with it. The key is in `deploy/.chip-api-key` (git-ignored):

```bash
curl -H "authorization: Bearer $(cat deploy/.chip-api-key)" https://<url>/v1/cases/C-00001
```

Settings: `CHIP_RG` (default `chip-rg`), `CHIP_LOCATION` (default `canadacentral`; the Rutgers
student subscription allows only canadacentral, norwayeast, denmarkeast, belgiumcentral, westus),
`CHIP_IMAGE`, `CHIP_MIN_REPLICAS`, and `CHIP_LLM_BASE_URL` / `CHIP_LLM_MODEL` / `CHIP_LLM_API_KEY`
for the LLM handoff. Without an LLM, low-confidence cases show the CLM list marked unreviewed.

## Cost and limits

- **Scale to zero** (default): idle costs almost nothing, but the first request after idle
  waits for the container to start and load the encoder (~20-40 s). For a demo, warm it up
  first or redeploy with `CHIP_MIN_REPLICAS=1`, which bills one replica around the clock.
- **One replica only.** SQLite on Azure Files needs `nobrl` (no byte-range locks), which is
  safe only with a single writer. More replicas need a real database.
- On first start the empty share is seeded from the image's `chip/data`; later deploys keep
  the share, so recorded outcomes survive restarts and image updates.

## Troubleshooting

`ExpressEnvironmentResourceNotSupported: 'Storage' resources are not supported on express
environments`: the environment was created in Express mode, which Azure now picks when a template
doesn't set `environmentMode` (API `2026-07-01` or later). The template sets
`environmentMode: 'WorkloadProfiles'`. An Express environment left over from an earlier attempt
(`chip-env`) can't be switched in place. It is unused and can be deleted:
`az containerapp env delete -g chip-rg -n chip-env` (or delete it in the portal).

## Remove everything

```bash
az group delete -n chip-rg
```
