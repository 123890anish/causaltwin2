"""Re-export RankingRecord from the Django ranking app."""

from ranking.models import RankingRecord

__all__ = ["RankingRecord"]
