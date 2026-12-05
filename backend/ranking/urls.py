from django.urls import path

from NNR.api import RankInterventionsView, RankingFeedbackView, RankingRecordListView

urlpatterns = [
    path("", RankInterventionsView.as_view(), name="ranking-rank"),
    path("feedback/", RankingFeedbackView.as_view(), name="ranking-feedback"),
    path("records/", RankingRecordListView.as_view(), name="ranking-records"),
]
