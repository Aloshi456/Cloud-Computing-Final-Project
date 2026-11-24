// CHIP on Azure Container Apps: the app, a scheduled retrain job, an Azure Files share for /data,
// Log Analytics.
//
// Deploy with deploy/deploy.sh, which registers the resource providers, fills the secure
// parameters and smoke-tests the result. Everything lands in one resource group, so
// `az group delete -n <group>` removes all of it.

@description('Azure region. Azure for Students (Rutgers) allows canadacentral, norwayeast, denmarkeast, belgiumcentral, westus.')
param location string = resourceGroup().location

@description('Prefix for resource names.')
@minLength(2)
@maxLength(12)
param name string = 'chip'

@description('Container image, built for linux/amd64 (CI publishes ghcr.io/<owner>/chip).')
param image string

@description('Registry login for a private image. Leave empty for a public image.')
param registryServer string = 'ghcr.io'
param registryUsername string = ''
@secure()
param registryPassword string = ''

@description('Bearer key required on every route except /health.')
@secure()
@minLength(16)
param apiKey string

@description('OpenAI-compatible chat endpoint for the low-confidence LLM handoff. Empty disables it in practice: triage falls back to the CLM list.')
param llmBaseUrl string = ''
param llmModel string = ''
@secure()
param llmApiKey string = ''

@description('0 scales to zero when idle (cold start ~20-40 s). 1 keeps one replica warm, which uses more credit.')
@minValue(0)
@maxValue(1)
param minReplicas int = 0

@description('When the retrain job runs, as a cron expression in UTC. Default: 07:00 UTC daily (2-3 a.m. US Eastern).')
param retrainSchedule string = '0 7 * * *'

var suffix = uniqueString(resourceGroup().id)
var appName = '${name}-app'
var shareName = 'chip-data'
var storageLink = 'chipdata'
var useRegistry = !empty(registryUsername) && !empty(registryPassword)

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${name}-logs-${suffix}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: take('${name}${suffix}', 24)
  location: location
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
    allowSharedKeyAccess: true // Container Apps mounts Azure Files with the account key
  }
}

resource fileService 'Microsoft.Storage/storageAccounts/fileServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource share 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  parent: fileService
  name: shareName
  properties: { shareQuota: 5 }
}

// environmentMode needs API 2026-07-01. Left unset, Azure now creates an Express environment,
// which rejects Azure Files storage (ExpressEnvironmentResourceNotSupported). The name differs
// from the first attempt's Express 'chip-env', because a mode can't be changed in place.
resource env 'Microsoft.App/managedEnvironments@2026-07-01' = {
  name: '${name}-wp-env'
  location: location
  properties: {
    environmentMode: 'WorkloadProfiles'
    workloadProfiles: [
      { name: 'Consumption', workloadProfileType: 'Consumption' } // serverless, scales to zero
    ]
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource envStorage 'Microsoft.App/managedEnvironments/storages@2026-07-01' = {
  parent: env
  name: storageLink
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: share.name
      accessMode: 'ReadWrite'
    }
  }
}

var baseSecrets = [
  { name: 'api-key', value: apiKey }
  { name: 'llm-api-key', value: empty(llmApiKey) ? 'unset' : llmApiKey }
]
var registrySecrets = useRegistry ? [{ name: 'registry-password', value: registryPassword }] : []

var registries = useRegistry ? [
  { server: registryServer, username: registryUsername, passwordSecretRef: 'registry-password' }
] : []

// The app and the retrain job mount the same share.
// nobrl: SQLite's byte-range locks fail on SMB. Safe only with a single writer: the app runs
// one replica (maxReplicas 1), and the job only reads the store, through a snapshot.
// uid 10001 is the non-root `chip` user in the image.
var dataVolume = {
  name: 'data'
  storageType: 'AzureFile'
  storageName: storageLink
  mountOptions: 'nobrl,uid=10001,file_mode=0600,dir_mode=0700'
}

var llmEnv = empty(llmBaseUrl) ? [] : [
  { name: 'CHIP_LLM_BASE_URL', value: llmBaseUrl }
  { name: 'CHIP_LLM_MODEL', value: llmModel }
  { name: 'CHIP_LLM_API_KEY', secretRef: 'llm-api-key' }
]

resource app 'Microsoft.App/containerApps@2026-07-01' = {
  name: appName
  location: location
  dependsOn: [envStorage]
  properties: {
    managedEnvironmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8710
        transport: 'auto'
        allowInsecure: false
      }
      secrets: concat(baseSecrets, registrySecrets)
      registries: registries
    }
    template: {
      containers: [
        {
          name: 'chip'
          image: image
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: concat([
            { name: 'CHIP_API_KEY', secretRef: 'api-key' }
            // the app's public hostname, so /mcp/ accepts it (DNS-rebinding protection)
            { name: 'CHIP_ALLOWED_HOSTS', value: '${appName}.${env.properties.defaultDomain}' }
          ], llmEnv)
          volumeMounts: [
            { volumeName: 'data', mountPath: '/data' }
          ]
          probes: [
            {
              type: 'Startup' // the encoder takes a while to load on a cold start
              httpGet: { path: '/health', port: 8710 }
              periodSeconds: 5
              failureThreshold: 36
            }
            {
              type: 'Liveness'
              httpGet: { path: '/health', port: 8710 }
              periodSeconds: 30
            }
          ]
        }
      ]
      volumes: [dataVolume]
      scale: {
        minReplicas: minReplicas
        maxReplicas: 1
      }
    }
  }
}

// Scheduled retrain: `chip retrain` trains on a snapshot of the case store and promotes the new
// heads only if they score no worse on validation. The app reloads them within a minute.
resource retrain 'Microsoft.App/jobs@2026-07-01' = {
  name: '${name}-retrain'
  location: location
  dependsOn: [envStorage]
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Schedule'
      scheduleTriggerConfig: {
        cronExpression: retrainSchedule
        parallelism: 1
        replicaCompletionCount: 1
      }
      replicaTimeout: 3600
      replicaRetryLimit: 0 // a failed run leaves the live model in place; the next one tries again
      secrets: registrySecrets
      registries: registries
    }
    template: {
      containers: [
        {
          name: 'retrain'
          image: image
          args: ['retrain'] // the image's entrypoint runs `chip retrain`
          resources: {
            cpu: json('2.0')
            memory: '4Gi'
          }
          volumeMounts: [
            { volumeName: 'data', mountPath: '/data' }
          ]
        }
      ]
      volumes: [dataVolume]
    }
  }
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
output appName string = app.name
output storageAccount string = storage.name
output retrainJob string = retrain.name
