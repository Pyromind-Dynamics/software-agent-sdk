from typing import Protocol

from pyromind_runtime.domain.dashboards import DashboardContext, DashboardTemplate


class DashboardStore(Protocol):
    def register(
        self, conversation_id: str, scope: DashboardContext, template: DashboardTemplate
    ) -> DashboardTemplate: ...

    def select(
        self, conversation_id: str, scope: DashboardContext, *, inherit: bool = False
    ) -> DashboardTemplate | None: ...
