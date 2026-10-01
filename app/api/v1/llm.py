from fastapi import APIRouter, Depends

from app.api.dependencies.auth import get_current_active_user
from app.api.dependencies.services import get_token_usage_service
from app.models.user import User
from app.schemas.llm import (
    LLMModelOption,
    LLMModelsResponse,
    LLMStatusResponse,
    TokenCountRequest,
    TokenCountResponse,
)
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
