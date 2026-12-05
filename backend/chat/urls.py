from django.urls import path

from chat.views import (
    ChatHealthView,
    ChatQueryStubView,
    ChatSessionDetailView,
    ChatSessionListCreateView,
    TestCaseEvaluateView,
)

urlpatterns = [
    path("health/", ChatHealthView.as_view(), name="chat-health"),
    path("sessions/", ChatSessionListCreateView.as_view(), name="chat-sessions"),
    path("sessions/<int:session_id>/", ChatSessionDetailView.as_view(), name="chat-session-detail"),
    path("query/", ChatQueryStubView.as_view(), name="chat-query-stub"),
    path("evaluate/", TestCaseEvaluateView.as_view(), name="chat-evaluate-test-case"),
]
