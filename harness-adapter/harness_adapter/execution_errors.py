class SandboxEndpointError(ValueError):
    code: str


class SandboxAuthorizationRequired(SandboxEndpointError):
    """Sandbox access requires a new authenticated request."""

    code = "sandbox_authorization_required"


class FixedActorUnavailable(SandboxEndpointError):
    code = "fixed_actor_unavailable"
