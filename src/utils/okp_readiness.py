"""Probe the optional OKP Solr collection without making LCORE startup depend on it."""

from typing import Literal, NamedTuple

import httpx
from fastapi import status

from constants import (
    OKP_RAG_ID,
    OKP_READINESS_TIMEOUT_SECONDS,
    RH_SERVER_OKP_DEFAULT_URL,
    SOLR_DEFAULT_VECTOR_STORE_ID,
)
from log import get_logger
from models.config import RagConfiguration

logger = get_logger(__name__)


class OkpReadinessFailure(NamedTuple):
    """State and detail for a configured OKP service that is not ready."""

    status: Literal["unavailable", "not_ready"]
    message: str


def is_okp_rag_configured(rag: RagConfiguration) -> bool:
    """Check whether either RAG retrieval strategy includes OKP."""
    retrieval = rag.retrieval
    return (
        OKP_RAG_ID in retrieval.inline.sources or OKP_RAG_ID in retrieval.tool.sources
    )


async def probe_okp_readiness(rag: RagConfiguration) -> OkpReadinessFailure | None:
    """Return an OKP failure when the collection is unreachable or not ready.

    Use the same collection query as the Solr provider's startup check, so a
    successful probe means the provider can register and query the collection.
    """
    if not is_okp_rag_configured(rag):
        return None

    base_url = rag.okp.rhokp_url or RH_SERVER_OKP_DEFAULT_URL
    readiness_url = (
        f"{str(base_url).rstrip('/')}/solr/" f"{SOLR_DEFAULT_VECTOR_STORE_ID}/select"
    )
    try:
        async with httpx.AsyncClient(
            timeout=OKP_READINESS_TIMEOUT_SECONDS,
            transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0"),
        ) as client:
            result = await client.get(readiness_url, params={"q": "*:*", "rows": 0})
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
