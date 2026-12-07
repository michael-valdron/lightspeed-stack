"""Handlers for health REST API endpoints.

These endpoints are used to check if service is live and prepared to accept
requests. Note that these endpoints can be accessed using GET or HEAD HTTP
methods. For HEAD HTTP method, just the HTTP response code is used.
"""

from typing import Annotated, Literal, NamedTuple

import httpx
from fastapi import APIRouter, Depends, Response, status
from ogx_client import ApiException
from opentelemetry import trace

from authentication import get_auth_dependency
from authentication.interface import AuthTuple
from authorization.middleware import authorize
from client.ogx import AsyncOgxClientHolder
from configuration import configuration
from constants import (
    OKP_RAG_ID,
    OKP_READINESS_TIMEOUT_SECONDS,
    RH_SERVER_OKP_DEFAULT_URL,
    SOLR_DEFAULT_VECTOR_STORE_ID,
    SOLR_PROVIDER_ID,
)
from log import get_logger
from models.api.responses.constants import UNAUTHORIZED_OPENAPI_EXAMPLES
from models.api.responses.error import (
    ForbiddenResponse,
    ServiceUnavailableResponse,
    UnauthorizedResponse,
)
from models.api.responses.successful import (
    LivenessResponse,
    ReadinessResponse,
)
from models.common import (
    HealthStatus,
    ProviderHealthStatus,
)
from models.config import Action
from utils.degraded_mode import DegradedModeTracker
from utils.types import Responses

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)
router = APIRouter(tags=["health"])


class OkpReadinessFailure(NamedTuple):
    """State and detail for a configured OKP service that is not ready."""

    status: Literal["unavailable", "not_ready"]
    message: str


get_readiness_responses: Responses = {
    200: ReadinessResponse.openapi_response(),
    401: UnauthorizedResponse.openapi_response(examples=UNAUTHORIZED_OPENAPI_EXAMPLES),
    403: ForbiddenResponse.openapi_response(examples=["endpoint"]),
    503: ServiceUnavailableResponse.openapi_response(
        examples=["OGX", "kubernetes api"]
    ),
}

get_liveness_responses: Responses = {
    200: LivenessResponse.openapi_response(),
    401: UnauthorizedResponse.openapi_response(examples=UNAUTHORIZED_OPENAPI_EXAMPLES),
    403: ForbiddenResponse.openapi_response(examples=["endpoint"]),
    503: ServiceUnavailableResponse.openapi_response(examples=["kubernetes api"]),
}


async def get_providers_health_statuses() -> list[ProviderHealthStatus]:
    """
    Retrieve the health status of all configured providers.

    Returns:
        list[ProviderHealthStatus]: A list containing the health
        status of each provider. If provider health cannot be
        determined, returns a single entry indicating an error.
    """
    try:
        client = AsyncOgxClientHolder().get_client()

        providers = await client.providers.list()
        logger.debug("Found %d providers", len(providers))

        return [
            ProviderHealthStatus(
                provider_id=provider.provider_id,
                status=str(provider.health.get("status", "unknown")),
                message=str(provider.health.get("message", "")),
            )
            for provider in providers
        ]

    except ApiException as e:
        logger.error("Failed to check providers health: %s", e)
        return [
            ProviderHealthStatus(
                provider_id="unknown",
                status=HealthStatus.ERROR.value,
                message=f"Failed to initialize health check: {e!s}",
            )
        ]


async def check_default_model_available() -> tuple[bool, str]:
    """Check that the configured default model is registered in the model registry.

    Retrieves the default model and provider from configuration and delegates
    the availability check to the client holder.

    Returns:
        A tuple of (available, reason) where available is True if the default
        model was found or no default model is configured, and reason describes
        the outcome.
    """
    inference = configuration.inference
    if (
        inference is None
        or not inference.default_model
        or not inference.default_provider
    ):
        return True, "No default model configured"

    expected_model_id = f"{inference.default_provider}/{inference.default_model}"

    client_holder = AsyncOgxClientHolder()
    return await client_holder.check_model_available(expected_model_id)


def is_okp_rag_configured() -> bool:
    """Check whether either RAG retrieval strategy includes OKP."""
    retrieval = configuration.rag.retrieval
    return (
        OKP_RAG_ID in retrieval.inline.sources or OKP_RAG_ID in retrieval.tool.sources
    )


async def get_okp_readiness_failure() -> OkpReadinessFailure | None:
    """Distinguish an unreachable OKP service from a responding unready one."""
    if not is_okp_rag_configured():
        return None

    base_url = configuration.rag.okp.rhokp_url or RH_SERVER_OKP_DEFAULT_URL
    readiness_url = (
        f"{str(base_url).rstrip('/')}/solr/"
        f"{SOLR_DEFAULT_VECTOR_STORE_ID}/admin/ping"
    )
    try:
        async with httpx.AsyncClient(timeout=OKP_READINESS_TIMEOUT_SECONDS) as client:
            result = await client.get(readiness_url)
    except httpx.RequestError as exc:
        logger.warning("OKP readiness check failed: %s", exc)
        return OkpReadinessFailure(
            "unavailable", f"OKP RAG service is unreachable: {exc}"
        )

    if result.status_code != status.HTTP_200_OK:
        logger.warning("OKP readiness check returned HTTP %d", result.status_code)
        return OkpReadinessFailure(
            "not_ready", f"OKP RAG readiness check returned HTTP {result.status_code}"
        )
    return None


@router.get("/readiness", responses=get_readiness_responses)
@authorize(Action.INFO)
async def readiness_probe_get_method(
    auth: Annotated[AuthTuple, Depends(get_auth_dependency())],
    response: Response,
) -> ReadinessResponse:
    """
    Handle the readiness probe endpoint, returning service readiness and health status.

    Returns comprehensive health information including overall service status,
    provider health, and functional impacts. The service is considered "ready" even
    in degraded mode (returns 200), including while the optional OKP RAG starts.

    ### Parameters:
    - response: The outgoing HTTP response (used by middleware).
    - auth: Authentication tuple from the auth dependency (used by middleware).

    ### Raises:
    - HTTPException: with status 401 for unauthorized access.
    - HTTPException: with status 403 if permission is denied.
    - HTTPException: with status 503 when a required provider or default model
      is unavailable and degraded mode is not enabled.

    ### Returns:
    - ReadinessResponse: Object with comprehensive health status including:
      - ready: True if service can handle requests (even in degraded mode)
      - reason: Description of service state
      - overall_status: healthy, degraded, or unhealthy
      - impacts: Functional limitations when degraded/unhealthy
      - providers: List of unhealthy providers
    """
    # Used only for authorization
    _ = auth

    with tracer.start_as_current_span("readiness.handle_request") as span:
        logger.info("Response to /readiness endpoint")

        degraded_tracker = DegradedModeTracker()
        is_degraded = degraded_tracker.is_degraded()

        # Determine overall status
        if is_degraded:
            # Service is ready (can serve health checks, metrics, etc.) but degraded
            impacts = [
                "LLM inference unavailable",
                "RAG functionality unavailable",
                "Agent tools unavailable",
            ]
            span.set_attribute("http.status_code", 200)
            return ReadinessResponse(
                ready=True,
                reason="Service running in degraded mode",
                overall_status=HealthStatus.DEGRADED,
                impacts=impacts,
                providers=[],
            )

        # Not in degraded mode - check provider health
        provider_statuses = await get_providers_health_statuses()
        unhealthy_providers = [
            p for p in provider_statuses if p.status == HealthStatus.ERROR.value
        ]

        required_unhealthy_providers = [
            p
            for p in unhealthy_providers
            if not (is_okp_rag_configured() and p.provider_id == SOLR_PROVIDER_ID)
        ]

        if required_unhealthy_providers:
            # Check if this is a connection error (provider_id="unknown")
            is_connection_error = any(
                p.provider_id == "unknown" for p in required_unhealthy_providers
            )

            if is_connection_error:
                reason = "Cannot connect to backend service"
                impacts = [
                    "LLM inference unavailable",
                    "Provider health checks unavailable",
                ]
            else:
                reason = "Providers not healthy: " + ", ".join(
                    p.provider_id for p in required_unhealthy_providers
                )
                impacts = [
                    f"Provider {p.provider_id}: {p.message}"
                    for p in required_unhealthy_providers
                ]

            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            span.set_attribute("http.status_code", 503)
            return ReadinessResponse(
                ready=False,
                reason=reason,
                overall_status=HealthStatus.UNHEALTHY,
                impacts=impacts,
                providers=(
                    required_unhealthy_providers if not is_connection_error else []
                ),
            )

        # Check that the default model is registered in the model registry
        model_available, model_reason = await check_default_model_available()
        if not model_available:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            span.set_attribute("http.status_code", 503)
            return ReadinessResponse(
                ready=False,
                reason=model_reason,
                overall_status=HealthStatus.UNHEALTHY,
                impacts=["Default model not available in registry"],
                providers=[],
            )

        okp_failure = await get_okp_readiness_failure()
        okp_provider = next(
            (p for p in unhealthy_providers if p.provider_id == SOLR_PROVIDER_ID),
            None,
        )
        if okp_failure is None and okp_provider is not None:
            okp_failure = OkpReadinessFailure(
                "not_ready", okp_provider.message or "OKP RAG provider is not ready"
            )
        if is_okp_rag_configured() and okp_failure is not None:
            response.status_code = status.HTTP_200_OK
            span.set_attribute("http.status_code", 200)
            return ReadinessResponse(
                ready=True,
                reason=(
                    "Inference is ready; OKP RAG service is unavailable"
                    if okp_failure.status == "unavailable"
                    else "Inference is ready; OKP RAG service is not ready"
                ),
                overall_status=HealthStatus.DEGRADED,
                impacts=[
                    (
                        "OKP RAG service unavailable"
                        if okp_failure.status == "unavailable"
                        else "OKP RAG service not ready"
                    )
                ],
                providers=[
                    ProviderHealthStatus(
                        provider_id=SOLR_PROVIDER_ID,
                        status=okp_failure.status,
                        message=okp_failure.message,
                    )
                ],
            )

        # All healthy
        span.set_attribute("http.status_code", 200)
        return ReadinessResponse(
            ready=True,
            reason="All providers are healthy",
            overall_status=HealthStatus.HEALTHY,
            impacts=None,
            providers=[],
        )


@router.get("/liveness", responses=get_liveness_responses)
@authorize(Action.INFO)
async def liveness_probe_get_method(
    auth: Annotated[AuthTuple, Depends(get_auth_dependency())],
) -> LivenessResponse:
    """
    Return the liveness status of the service.

    ### Parameters:
    - auth: Authentication tuple from the auth dependency (used by middleware).

    ### Raises:
    - HTTPException: with status 401 for unauthorized access.
    - HTTPException: with status 403 if permission is denied.
    - HTTPException: with status 500 and a detail object containing `response`
      and `cause` when service configuration is wrong or incomplete.
    - HTTPException: with status 503 and a detail object containing `response`
      and `cause` when unable to connect to OGX.

    ### Returns:
    - LivenessResponse: Indicates that the service is alive.
    """
    # Used only for authorization
    _ = auth

    with tracer.start_as_current_span("liveness.handle_request") as span:
        logger.info("Response to /v1/liveness endpoint")
        span.set_attribute("http.status_code", 200)
        return LivenessResponse(alive=True)
