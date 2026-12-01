# Deploying the Seldon MCP server

How `https://mcp.neuralk.ai` is run, and how to run another one. The chart is
[`helm/seldon-mcp`](helm/seldon-mcp); the Neuralk production values are
[`helm/seldon-mcp/values-neuralk.yaml`](helm/seldon-mcp/values-neuralk.yaml).

## What it is

One stateless process behind the cluster's nginx ingress. It holds **no Neuralk
key**: every MCP request carries the client's own credentials
(`REQUIRE_CLIENT_API_KEY=true`), the server validates them against the
prediction API and forwards the work. Users connect from Claude or ChatGPT
with a Connect button (OAuth sign-in, `SELDON_OAUTH_SECRET`): the server is its
own authorization server, signs them in on the Neuralk Keycloak realm and
creates an API key for the connection. Clients that don't do OAuth send a key
in a header. An MCP request without credentials is answered `401` with the
challenge that starts sign-in. The server writes one kind of file — the
single-use prediction CSVs behind `/downloads/<token>` — into an emptyDir that
lives five minutes.

With the upload relay on (step 2c), the same host also takes the presigned
uploads and the ingress passes them on to the object storage: a client in a
sandbox with a network allowlist then has one host to allow. The server never
sees those bytes.

Because those files are pod-local, the chart runs **one replica** and refuses
to render more unless `downloads.existingClaim` names a ReadWriteMany volume
every pod can see. Rollouts are gapless anyway (`maxSurge: 1`,
`maxUnavailable: 0`).

## The Neuralk deployment, step by step

Everything below was done once on 2026-09-02 and is recorded here so the next
person can redo it, on this cluster or another.

### 1. The image

`.github/workflows/image.yml` builds `rg.fr-par.scw.cloud/neuralk-prod/seldon-mcp`
on every push to `main` that touches the server, tagged `main-<sha>`. It needs
one repository secret, `SCW_REGISTRY_SECRET_KEY`: the secret key of the
Scaleway IAM application **`seldon-mcp-ci`**, whose only policy is
`ContainerRegistryFullAccess` on the Production project.

To build by hand (Apple Silicon: the nodes are x86, build for them), tag it
`git-<sha>` so it is never mistaken for a CI build of `main`:

```bash
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  -t rg.fr-par.scw.cloud/neuralk-prod/seldon-mcp:git-$(git rev-parse --short HEAD) --push .
```

### 2. The namespace and the pull secret

The registry is private. The pull secret carries the key of the IAM application
**`seldon-mcp-pull`** (`ContainerRegistryReadOnly` on Production — it can pull
and do nothing else):

```bash
NS=seldon-mcp
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" create secret docker-registry scaleway-registry \
  --docker-server=rg.fr-par.scw.cloud \
  --docker-username=nologin \
  --docker-password='<seldon-mcp-pull secret key>' \
  --dry-run=client -o yaml | kubectl apply -f -
```

### 2b. The sign-in secret and the Keycloak client

"Continue with Neuralk" signs users in through a confidential client of the
`Neuralk` realm. Create it once in the Keycloak admin console
(`https://auth.neuralk-ai.com/admin/master/console/#/Neuralk/clients`):

| Setting | Value |
|---|---|
| Client ID | `seldon-mcp` (what `config.NEURALK_OIDC_CLIENT_ID` names) |
| Client authentication | On (confidential) |
| Authentication flow | Standard flow only (no direct access grants, no implicit) |
| Valid redirect URIs | `https://mcp.neuralk.ai/oauth/callback` |
| Web origins | empty |
| Advanced → PKCE method | `S256` |

Copy the secret from its **Credentials** tab, then put both secrets in the
release Secret. `SELDON_OAUTH_SECRET` seals every token the server hands out:
changing it signs every user out, so generate it once and keep it.

```bash
kubectl -n "$NS" create secret generic seldon-mcp-oauth \
  --from-literal=SELDON_OAUTH_SECRET="$(openssl rand -base64 48)" \
  --from-literal=NEURALK_OIDC_CLIENT_SECRET='<the seldon-mcp client secret>'
```

The Secret must exist before the pods (they fail to start without it). A
change to it is not in the config checksum: `kubectl -n "$NS" rollout restart
deploy/seldon-mcp` to apply it. Without `NEURALK_OIDC_CLIENT_SECRET`, sign-in
still works and the page only asks for an API key.

Creating a key at sign-in needs the admin or owner role in the user's Neuralk
organization; members are told to paste a key instead.

Keycloak's login page takes a password only, which users who sign in with
magic links don't have. Once the dashboard release with the `/connect` page is
live, set `config.NEURALK_DASHBOARD_URL: https://prediction.neuralk.ai` in the
Neuralk values and `helm upgrade`: "Continue with Neuralk" then goes through
the dashboard (password or magic link), and the Keycloak client and its
secret can go.

### 2c. The upload relay

`create_upload` answers with presigned URLs, which the client `PUT`s its file
to from code it runs itself. As the prediction API signs them they point at
the storage, `s3.fr-par.scw.cloud`. A code-execution sandbox with a network
allowlist (Claude's) cannot reach it unless its administrator allows that
host, which is the endpoint of every Scaleway bucket of the region, not only
ours. With `uploadRelay` on, the server hands the URLs out on `mcp.neuralk.ai`
instead, the host the sandbox needs anyway for the download links:

- A second Ingress on the same host routes `/neuralk-prod-client-uploads/` to
  the storage (an ExternalName Service) over HTTPS, with the storage's name as
  `Host`. A presigned URL is signed over its path, its query and that `Host`:
  the first two are passed on as they came, no rewrite, and nginx sets the
  third. Nothing else of the endpoint is reachable through the relay, and the
  bytes go through nginx, not through the pod.
- Before it relays anything, nginx asks the server (`/upload-relay/check`),
  which lets a `PUT` through and nothing else. A presigned `GET` relayed from
  `mcp.neuralk.ai` would serve a file a user uploaded on the origin of the
  sign-in page.
- The storage still decides who may write: an unsigned or altered URL gets
  its `403`.

nginx checks the storage's certificate against the authorities in a Secret,
created once like the other two. Any public CA bundle does (macOS:
`/etc/ssl/cert.pem`, Debian: `/etc/ssl/certs/ca-certificates.crt`). Use
`create`, not `apply`: the bundle is larger than the annotation `apply` would
copy it into.

```bash
kubectl -n "$NS" create secret generic seldon-mcp-storage-ca \
  --from-file=ca.crt=/etc/ssl/cert.pem
```

Then the `uploadRelay` block of the Neuralk values, with an image that has
`/upload-relay/check` (an older one answers `404` there, and the relay then
refuses everything):

```yaml
uploadRelay:
  enabled: true
  endpoint: s3.fr-par.scw.cloud
  bucket: neuralk-prod-client-uploads
  caSecret: seldon-mcp/seldon-mcp-storage-ca
```

The endpoint and the bucket are the ones the prediction API uploads to. If
they change there and not here, nothing breaks: the server only moves URLs
that are under the address it was given, logs a warning for the others and
hands them out as they are.

### 3. DNS

`mcp.neuralk.ai` is an `A` record on Cloudflare, DNS-only (grey cloud), TTL 300,
pointing at the ingress load balancer — the same address as every other
`*.neuralk.ai` product of the cluster:

```bash
kubectl -n ingress-nginx get svc ingress-nginx-controller \
  -o jsonpath='{.status.loadBalancer.ingress[0].ip}'
```

The certificate is issued by the `letsencrypt-prod-cloudflare` ClusterIssuer
(DNS-01), so the record must exist before the release is installed or the
challenge waits on it.

### 4. Install

Pin the image tag in `values-neuralk.yaml`, then:

```bash
helm upgrade --install seldon-mcp deploy/helm/seldon-mcp \
  -n seldon-mcp -f deploy/helm/seldon-mcp/values-neuralk.yaml
kubectl -n seldon-mcp get certificate,pods,ingress
```

### 5. Verify from outside

```bash
curl -fsS https://mcp.neuralk.ai/healthz                       # ok
curl -s -o /dev/null -w '%{http_code}\n' -X POST https://mcp.neuralk.ai/mcp   # 401: no credentials
curl -s -D - -o /dev/null -X POST https://mcp.neuralk.ai/mcp | grep -i www-authenticate   # resource_metadata=...
curl -fsS https://mcp.neuralk.ai/.well-known/oauth-authorization-server        # the OAuth metadata
# a real MCP handshake, with a key
curl -s https://mcp.neuralk.ai/mcp \
  -H "x-neuralk-api-key: $NEURALK_API_KEY" \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'
```

The upload relay, without a key. Neither request writes anything:

```bash
# reaches the storage, which refuses what is not signed: 403, an S3 <Error> with AccessDenied
curl -s -w '\n%{http_code}\n' -X PUT --data-binary x https://mcp.neuralk.ai/neuralk-prod-client-uploads/relay-check
# anything but a PUT stops before the storage: 403, nginx's own page, no <Error>
curl -s -w '\n%{http_code}\n' https://mcp.neuralk.ai/neuralk-prod-client-uploads/relay-check
```

Then with a key: call `create_upload` from a client. `upload_host` must be
`mcp.neuralk.ai`, and the `recipe` it returns must upload a file (the `PUT`
answers `200` with an `ETag`).

Then, from a client: `claude mcp add --transport http seldon https://mcp.neuralk.ai/mcp --header "x-neuralk-api-key: $NEURALK_API_KEY"`
and call `list_models`. For sign-in, add `https://mcp.neuralk.ai/mcp` as a
custom connector in Claude (Settings → Connectors), press Connect, and go
through "Continue with Neuralk".

## Upgrading

1. Merge to `main`; the Image workflow pushes `main-<sha>`.
2. Set `image.tag` in `values-neuralk.yaml` to that tag, in the same change as
   anything else the release needs.
3. `helm upgrade` as above. A rollback is the previous tag and the same command.

## What can go wrong

- **Pods stuck in `CreateContainerConfigError`**: the `seldon-mcp-oauth` Secret
  is missing (step 2b).
- **"Neuralk sign-in did not complete"** on the sign-in page: Keycloak refused
  the code exchange. Check the client secret in the Secret and the redirect
  URI of the `seldon-mcp` client; the pod logs the status Keycloak answered.
- **Everyone signed out at once**: `SELDON_OAUTH_SECRET` changed. Users press
  Connect again.

- **`421` or "Invalid Host header"** from the pod: the process was started on a
  loopback host with FastMCP's DNS-rebinding protection on. The chart binds
  `0.0.0.0`, which turns it off; do not change `--host`.
- **Download links `404` after a scale-up**: two replicas, pod-local files.
  Scale back to one or name a shared claim.
- **Tool calls cut at 60 s**: the ingress timeout annotations were dropped from
  values. The chart's default is 3600 s.
- **`401` for a key that works in the SDK**: the key check goes to
  `NEURALK_PREDICTION_URL/api/v1/auth/whoami`; check that URL from the pod.
- **An upload through the relay fails.** The status says where:
  - `403` with an S3 `<Error>` body: the storage refused the URL (expired,
    altered, or signed for another key). The relay did its part.
  - `403` with nginx's page: the request was not a `PUT`.
  - `500`: the server did not answer `/upload-relay/check` with `204` or
    `403`. The pod is down, or its image predates the relay.
  - `502`: nginx could not reach the storage, or its certificate did not check
    out against the `caSecret` bundle (the ingress controller's log says
    `certificate verify error`).
  - `503`: the Secret named by `uploadRelay.caSecret` does not exist.
  - `413`: the file is larger than `uploadRelay.maxBodySize`; a multipart
    upload (`create_upload(num_parts=...)`) splits it.
- **`create_upload` still returns `s3.fr-par.scw.cloud` URLs with the relay
  on**: the prediction API signs for another endpoint or bucket than
  `uploadRelay` names. The pod logs `not under SELDON_UPLOAD_RELAY_TARGET`.
