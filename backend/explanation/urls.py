from django.urls import path

from explanation.views import ExplanationDetailView, GenerateExplanationView

urlpatterns = [
    path("", GenerateExplanationView.as_view(), name="explanation-generate"),
    path("<str:decision_id>/", ExplanationDetailView.as_view(), name="explanation-detail"),
]
