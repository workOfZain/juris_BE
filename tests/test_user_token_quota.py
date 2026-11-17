from datetime import date
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.services.user_token_quota import (
    UserTokenQuota,
    effective_limit,
    request_is_allowed,
)


def _user(**kwargs):
    base = dict(
        token_limit=1000,
        tokens_used=0,
        token_period_start=date.today().replace(day=1),
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_user_limit_cannot_rise_above_the_provider_ceiling(monkeypatch):
    monkeypatch.setattr(
        "app.services.user_token_quota.settings.PROVIDER_MONTHLY_TOKEN_LIMIT",
        1000,
    )
    monkeypatch.setattr(
        "app.services.user_token_quota.settings.USER_DEFAULT_TOKEN_LIMIT",
        5000,
    )
    assert effective_limit(None) == 1000
    assert effective_limit(250) == 250
    assert effective_limit(5000) == 1000


def test_request_stops_before_the_user_limit():
    assert request_is_allowed(used=800, limit=1000, estimate=200) is True
    assert request_is_allowed(used=800, limit=1000, estimate=201) is False


def test_new_month_resets_usage():
    user = _user(tokens_used=1000, token_period_start=date(2026, 10, 1))
    quota = UserTokenQuota(db=None)
    snap = quota.snapshot(user, today=date(2026, 11, 16))
    assert snap.tokens_used == 0
    assert snap.tokens_remaining == 1000
    assert snap.period_start == date(2026, 11, 1)


@pytest.mark.asyncio
async def test_ensure_refuses_without_calling_further(monkeypatch):
    monkeypatch.setattr(
        "app.services.user_token_quota.settings.PROVIDER_MONTHLY_TOKEN_LIMIT",
        1000,
    )
    monkeypatch.setattr(
        "app.services.user_token_quota.settings.USER_DEFAULT_TOKEN_LIMIT",
        1000,
    )
    user = _user(tokens_used=900)
    with pytest.raises(HTTPException) as exc:
        await UserTokenQuota(db=None).ensure(user, 200)
    assert exc.value.status_code == 429
    assert "200" in exc.value.detail
