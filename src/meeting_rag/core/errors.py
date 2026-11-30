"""Errors shared across layers. GatewayError lives here (not in the connector) so the status vocabulary in
core/statuses.py can classify it without importing an adapter."""


class GatewayError(RuntimeError):
    """code: AUTH_TOKEN_FAILED, UNAUTHORIZED, FORBIDDEN, NOT_FOUND, MEDIA_UNAVAILABLE, RATE_LIMITED,
    UPSTREAM_ERROR, BAD_RESPONSE, RANGE_INVALID, MEDIA_ENCODING_REJECTED, MEDIA_TYPE_REJECTED,
    MEDIA_MP4_SIGNATURE_MISSING (the last three are never retryable). `retryable` follows pilot specification section 4.2."""

    def __init__(self, code, message, http_status=None, retry_after=None):
        super().__init__(f"{code}: {message}")
        self.code, self.http_status, self.retry_after = code, http_status, retry_after

    @property
    def retryable(self):
        return self.code in ("RATE_LIMITED", "UPSTREAM_ERROR")
