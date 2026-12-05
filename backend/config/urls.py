"""Root URL configuration for CausalTwin backend."""

from django.contrib import admin
from django.http import JsonResponse
from django.urls import include, path


def health_check(_request):
    return JsonResponse({"status": "ok", "service": "causaltwin-backend"})


def api_index(_request):
    return JsonResponse(
        {
            "service": "causaltwin-backend",
            "status": "ok",
            "frontend_url": "http://localhost:5173",
            "endpoints": {
                "health": "/api/health/",
                "auth": "/api/auth/",
                "dashboard": "/api/dashboard/",
                "chat": "/api/chat/",
                "admin": "/admin/",
            },
        }
    )


urlpatterns = [
    path("", api_index, name="api-index"),
    path("admin/", admin.site.urls),
    path("api/health/", health_check, name="api-health"),
    path("api/auth/", include("accounts.urls")),
    path("api/dashboard/", include("dashboard.urls")),
    path("api/chat/", include("chat.urls")),
    path("api/causal/", include("causal_engine.urls")),
    path("api/forecasting/", include("forecasting.urls")),
    path("api/ranking/", include("ranking.urls")),
    path("api/explanation/", include("explanation.urls")),
]
