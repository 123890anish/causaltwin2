from django.urls import path

from forecasting.views import (
    ForecastFeedbackView,
    ForecastPredictView,
    ForecastRecordListView,
)

urlpatterns = [
    path("predict/", ForecastPredictView.as_view(), name="forecast-predict"),
    path("feedback/", ForecastFeedbackView.as_view(), name="forecast-feedback"),
    path("records/", ForecastRecordListView.as_view(), name="forecast-records"),
]
