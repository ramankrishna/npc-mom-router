class MoMRouterError(Exception):
    """Base exception for npc-mom-router."""


class RoutingError(MoMRouterError):
    """Raised when the router fails to produce a valid decision."""


class BackendError(MoMRouterError):
    """Raised when a backend call fails."""
