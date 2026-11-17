from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_active_user
from app.api.dependencies.services import get_token_usage_service
from app.database.session import get_db
from app.models.user import User
from app.schemas.llm import (
    LLMModelOption,
    LLMModelsResponse,
    LLMStatusResponse,
    SetUserTokenLimitRequest,
    TokenCountRequest,
    TokenCountResponse,
    UserTokenQuotaResponse,
)
from app.services.user_token_quota import UserTokenQuota
from app.services.token_usage_service import TokenUsageService
from app.core.config import settings
from app.llm.provider_config import normalize_provider

router = APIRouter(
    prefix="/llm",
    tags=["LLM"],
)


@router.get("/models", response_model=LLMModelsResponse)
async def llm_models(
    current_user: User = Depends(get_current_active_user),
):
    del current_user
    provider = normalize_provider(settings.LLM_PROVIDER)
    default_model = settings.chat_model_for_provider(provider)
    models = []
    for model in settings.available_chat_models():
        if model == "deepseek-r1:32b":
            name = "DeepSeek R1 · 32B"
            description = "More capable for complex legal analysis; slower."
        elif model == "deepseek-r1:14b":
            name = "DeepSeek R1 · 14B"
            description = "Faster responses with a lighter local model."
        else:
            name = model
            description = "Configured chat model."
        models.append(
            LLMModelOption(
                id=model,
                name=name,
                description=description,
                provider=provider,
                is_default=model == default_model,
            )
        )
    return LLMModelsResponse(
        provider=provider,
        default_model=default_model,
        models=models,
    )


@router.get(
    "/status",
    response_model=LLMStatusResponse,
)
async def llm_status(
    current_user: User = Depends(get_current_active_user),
    service: TokenUsageService = Depends(get_token_usage_service),
):
    return service.status()


@router.post(
    "/count-tokens",
    response_model=TokenCountResponse,
)
async def count_tokens(
    payload: TokenCountRequest,
    current_user: User = Depends(get_current_active_user),
    service: TokenUsageService = Depends(get_token_usage_service),
):
    return service.count(
        payload.text,
        extra_texts=payload.extra_texts,
        include_system_prompt=payload.include_system_prompt,
    )


def _quota_response(snapshot) -> UserTokenQuotaResponse:
    return UserTokenQuotaResponse(**snapshot.as_dict())


@router.get(
    "/quota",
    response_model=UserTokenQuotaResponse,
)
async def token_quota(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Tokens this user has left this month, under the live API ceiling."""
    snapshot = UserTokenQuota(db).snapshot(current_user)
    await db.commit()
    return _quota_response(snapshot)


@router.put(
    "/quota",
    response_model=UserTokenQuotaResponse,
)
async def set_token_quota(
    payload: SetUserTokenLimitRequest,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Set this user's monthly limit. Values above the provider ceiling are refused."""
    snapshot = await UserTokenQuota(db).set_limit(current_user, payload.token_limit)
    await db.commit()
    return _quota_response(snapshot)
