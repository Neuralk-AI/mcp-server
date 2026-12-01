from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class SeldonConfig(BaseSettings):
    """Configuration for the Seldon MCP server, loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    neuralk_api_key: str | None = None
    neuralk_prediction_url: str = "https://api.prediction.neuralk-ai.com"
    seldon_default_model: str = "seldon-small"
    # Retention tier (in days) for uploaded datasets, one of 1/7/30/90. None
    # leaves it to the Neuralk server default (90 days). Applied by upload_data.
    seldon_upload_ttl_days: int | None = None
    # Where full-prediction download files are written (defaults to a temp dir),
    # and how long they live before the sweeper deletes them.
    seldon_download_dir: str | None = None
    seldon_download_ttl_seconds: int = 300
    # Hosted mode. Every MCP request must carry the client's own key
    # (x-neuralk-api-key or Authorization: Bearer); the server's NEURALK_API_KEY,
    # if any, is never used on a client's behalf, and an MCP request without a
    # key is refused with 401 before it reaches a tool.
    require_client_api_key: bool = False
    # Public base URL of this server, e.g. https://mcp.neuralk.ai. Download
    # links are built from it; empty = derive from each request's own URL.
    seldon_public_url: str | None = None
    # Presigned uploads through this server's own address. The storage address
    # the prediction API presigns for, endpoint and bucket, e.g.
    # https://s3.fr-par.scw.cloud/neuralk-prod-client-uploads. Set when a relay
    # in front of this server passes PUT <SELDON_PUBLIC_URL>/<bucket>/... on to
    # that address (the chart's uploadRelay): create_upload then hands out URLs
    # on the public address, so a code-execution sandbox with a network
    # allowlist has one host to allow. Needs SELDON_PUBLIC_URL.
    seldon_upload_relay_target: str | None = None
    # API-key validation against the neuralk-saas auth API (GET /api/v1/auth/whoami).
    # base URL reuses neuralk_prediction_url (same host).
    skip_api_key_validation: bool = False
    api_key_validation_ttl_s: int = 300
    api_key_validation_timeout_s: float = 5.0
    # OAuth sign-in (seldon_mcp.oauth): set, it turns the hosted server into
    # its own authorization server, so a Claude user connects with a Connect
    # button instead of a header. Every token is sealed under this secret
    # (32+ characters); rotating it signs every user out. Needs
    # SELDON_PUBLIC_URL, which is the OAuth issuer.
    seldon_oauth_secret: str | None = None
    # "Continue with Neuralk" on the sign-in page: a confidential client of
    # the Neuralk Keycloak realm, whose redirect URI is
    # <SELDON_PUBLIC_URL>/oauth/callback. Unset, users paste an API key.
    neuralk_oidc_issuer: str = "https://auth.neuralk-ai.com/realms/Neuralk"
    neuralk_oidc_client_id: str | None = None
    neuralk_oidc_client_secret: str | None = None
    # "Continue with Neuralk" through the Neuralk dashboard instead, e.g.
    # https://prediction.neuralk.ai: the user signs in there however they
    # usually do (password or magic link) and approves on its /connect page,
    # which creates the key. Takes precedence over the Keycloak client.
    neuralk_dashboard_url: str | None = None

    @property
    def public_url(self) -> str | None:
        """The configured public base URL, or None."""
        return self.seldon_public_url or None
