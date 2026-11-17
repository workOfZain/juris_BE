"""Per-user monthly token allowance, kept under the live API account cap.

The check runs before the model is called. The number charged afterwards is
the provider's reported total when the chat call returns one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.user import User


@dataclass(frozen=True, slots=True)
class UserTokenQuotaSnapshot:
    token_limit: int
    user_set_limit: int | None
    provider_limit: int
    tokens_used: int
    tokens_remaining: int
    period_start: date
    warning: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "token_limit": self.token_limit,
            "user_set_limit": self.user_set_limit,
            "provider_limit": self.provider_limit,
            "tokens_used": self.tokens_used,
            "tokens_remaining": self.tokens_remaining,
            "period_start": self.period_start.isoformat(),
            "warning": self.warning,
        }


def provider_limit() -> int:
    return max(int(settings.PROVIDER_MONTHLY_TOKEN_LIMIT), 1)


def default_user_limit() -> int:
    return min(max(int(settings.USER_DEFAULT_TOKEN_LIMIT), 1), provider_limit())


def effective_limit(user_set_limit: int | None) -> int:
    """The allowance this user can spend. Never above the provider account."""
    chosen = default_user_limit() if user_set_limit is None else int(user_set_limit)
    return min(max(chosen, 1), provider_limit())


def period_start(today: date | None = None) -> date:
    current = today or date.today()
    return current.replace(day=1)


def request_is_allowed(*, used: int, limit: int, estimate: int) -> bool:
    return int(used) + max(int(estimate), 0) <= int(limit)


class UserTokenQuota:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    def _roll(self, user: User, today: date | None = None) -> date:
        start = period_start(today)
        if user.token_period_start != start:
            user.token_period_start = start
            user.tokens_used = 0
        return start

    def snapshot(self, user: User, today: date | None = None) -> UserTokenQuotaSnapshot:
        start = self._roll(user, today)
        limit = effective_limit(user.token_limit)
        used = int(user.tokens_used or 0)
        remaining = max(0, limit - used)
        warning_at = float(settings.TOKEN_USAGE_WARNING_PERCENT)
        percent = (100.0 * used / limit) if limit else 0.0
        return UserTokenQuotaSnapshot(
            token_limit=limit,
            user_set_limit=user.token_limit,
            provider_limit=provider_limit(),
            tokens_used=used,
            tokens_remaining=remaining,
            period_start=start,
            warning=percent >= warning_at,
        )

    async def ensure(self, user: User, estimate: int) -> UserTokenQuotaSnapshot:
        """Refuse before the model call when this request would cross the user's limit."""
        snap = self.snapshot(user)
        if request_is_allowed(used=snap.tokens_used, limit=snap.token_limit, estimate=estimate):
            return snap
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Monthly token limit reached for this account. "
                f"Used {snap.tokens_used} of {snap.token_limit}. "
                f"This request needs about {int(estimate)} tokens before the model is called. "
                f"{snap.tokens_remaining} remain. "
                f"The live API account ceiling is {snap.provider_limit}. "
                f"The counter resets on the first day of next month."
            ),
        )

    async def add(self, user: User, tokens: int) -> UserTokenQuotaSnapshot:
        spent = max(int(tokens or 0), 0)
        self._roll(user)
        if spent:
            user.tokens_used = int(user.tokens_used or 0) + spent
            await self.db.flush()
        return self.snapshot(user)

    async def set_limit(self, user: User, token_limit: int) -> UserTokenQuotaSnapshot:
        requested = int(token_limit)
        ceiling = provider_limit()
        if requested < 1 or requested > ceiling:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Token limit must be between 1 and the live API account ceiling "
                    f"of {ceiling} tokens per month."
                ),
            )
        user.token_limit = requested
        self._roll(user)
        await self.db.flush()
        return self.snapshot(user)
