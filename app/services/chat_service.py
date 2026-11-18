from __future__ import annotations

import inspect
import logging
from collections.abc import Callable

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID

from app.models.user import User
from app.core.config import settings
from app.llm.base import BaseLLM
from app.models.document import Document, DocumentScope

from app.rag.legal_query_planner import LegalQueryPlanner
from app.rag.rag_service import RAGService, DOCUMENT_NOT_READY_DETAIL

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation,
    RetrievalMetadataResponse,
)
from app.schemas.llm import UserTokenQuotaResponse
from app.services.token_usage_service import TokenUsageService, token_usage_from_budget
from app.services.user_token_quota import UserTokenQuota

from app.services.conversation_service import (
    ConversationService,
)

from app.services.memory_service import (
    MemoryService,
)

from app.services.prompt_context_service import (
    PromptContextService,
)

from app.repositories.document_repository import (
    DocumentRepository,
)
from app.models.activity_log import ActivityAction
from app.services.activity_log_service import ActivityLogService
from app.services.quick_actions import (
    CARD_OPENING_REPLIES,
    MISSING_DOCUMENT_REPLIES,
    is_card_click,
    resolve_from_message,
    resolve_quick_action,
    should_return_card_opening,
)
from app.services.query_router import (
    QueryRouter,
    Task,
)
from app.services.contract_analysis_service import ContractAnalysisService
from app.story.counsel import counsel_answer
from app.story.detect import looks_like_incident_story
from app.story.present import story_chat_text, story_citations
from app.story.service import StoryAnalysisService
from app.rag.legal_resources import resources_for_story


logger = logging.getLogger(__name__)


class ChatService:
    """
    Production Chat Orchestrator.
    """

    def __init__(
        self,
        *,
        rag_service: RAGService,
        llm_resolver: Callable[[str], BaseLLM] | None = None,
        conversation_service: ConversationService,
        memory_service: MemoryService,
        prompt_context_service: PromptContextService,
        query_router: QueryRouter,
        document_repository: DocumentRepository,
        activity_log_service: ActivityLogService,
        legal_query_planner: LegalQueryPlanner | None = None,
        contract_analysis: ContractAnalysisService | None = None,
    ) -> None:

        self._rag = rag_service
        self._llm_resolver = llm_resolver
        self._conversation = conversation_service
        self._memory = memory_service
        self._context = prompt_context_service
        self._router = query_router
        self._planner = legal_query_planner or LegalQueryPlanner(query_router)
        self._documents = document_repository
        self._activity_logs = activity_log_service
        self._contracts = contract_analysis

    def _user_quota(self) -> UserTokenQuota | None:
        db = getattr(self._conversation, "db", None)
        if not isinstance(db, AsyncSession):
            return None
        return UserTokenQuota(db)

    def _estimate_request_tokens(self, text: str) -> int:
        llm = getattr(self._rag, "_llm", None)
        counter = TokenUsageService(llm)
        counted = counter.count(text, include_system_prompt=True)
        return counted.tokens + counter.reserved_output_tokens

    async def _reserve_user_tokens(self, user: User, text: str) -> int:
        """Count this request and stop before the model if the user is over their limit."""
        estimate = self._estimate_request_tokens(text)
        quota = self._user_quota()
        if quota is not None:
            await quota.ensure(user, estimate)
        return estimate

    async def _record_user_tokens(
        self,
        user: User,
        tokens: int | None,
    ) -> UserTokenQuotaResponse | None:
        quota = self._user_quota()
        spent = int(tokens or 0)
        if quota is None or spent <= 0:
            return None
        snapshot = await quota.add(user, spent)
        return UserTokenQuotaResponse(**snapshot.as_dict())

    async def chat(
        self,
        *,
        user: User,
        payload: ChatRequest,
        token_callback=None,
        started_callback=None,
        thinking_callback=None,
    ) -> ChatResponse:

        logger.info(
            "Chat request user=%s conversation=%s matter=%s document_id=%s",
            user.id,
            payload.conversation_id,
            payload.matter_id,
            payload.document_id,
        )

        if payload.model and not settings.is_available_chat_model(payload.model):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The selected chat model is not available.",
            )
        selected_llm = None
        if payload.model and payload.model != self._rag.model_name:
            if self._llm_resolver is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model switching is not configured.",
                )
            selected_llm = self._llm_resolver(payload.model)
        rag = self._rag.with_llm(selected_llm) if selected_llm else self._rag
        contracts = self._contracts
        if selected_llm is not None and contracts is not None:
            contracts = contracts.with_llm(selected_llm)

        conversation = await self._conversation.get_or_create(
            user=user,
            conversation_id=payload.conversation_id,
            matter_id=payload.matter_id,
            first_message=payload.message,
        )

        created_new_conversation = payload.conversation_id is None

        # Attach matter when client uploads to a matter after chat started
        if conversation.matter_id is None and payload.matter_id is not None:
            await self._require_matter_access(user=user, matter_id=payload.matter_id)
            conversation.matter_id = payload.matter_id
            await self._conversation.db.commit()
            await self._conversation.db.refresh(conversation)

        if started_callback is not None:
            maybe = started_callback(conversation)
            if inspect.isawaitable(maybe):
                await maybe

        matter_id = (
            str(conversation.matter_id)
            if conversation.matter_id
            else (
                str(payload.matter_id)
                if payload.matter_id
                else None
            )
        )
        conversation_id = str(conversation.id)

        document_id: str | None = None
        if payload.document_id is not None:
            document = await self._verify_document_access(
                user=user,
                document_id=payload.document_id,
                conversation_id=conversation.id,
                matter_id=conversation.matter_id or payload.matter_id,
            )
            document_id = str(document.id)

        has_uploaded_documents = bool(document_id) or (
            await self._documents.has_for_scope(
                owner_id=user.id,
                conversation_id=conversation.id,
                matter_id=conversation.matter_id,
            )
        )

        action = resolve_quick_action(payload.quick_action) or resolve_from_message(
            payload.message
        )
        question = (
            action.prompt
            if action is not None and is_card_click(payload.message, action)
            else payload.message
        )
        quick_action = action.slug if action is not None else payload.quick_action

        if (
            action is not None
            and action.requires_document
            and not has_uploaded_documents
        ):
            return await self._finish_without_llm(
                user=user,
                conversation=conversation,
                payload=payload,
                answer=MISSING_DOCUMENT_REPLIES[action.slug],
                created_new_conversation=created_new_conversation,
            )

        if (
            action is not None
            and should_return_card_opening(
                payload.message,
                action,
                quick_action=payload.quick_action,
            )
        ):
            return await self._finish_without_llm(
                user=user,
                conversation=conversation,
                payload=payload,
                answer=CARD_OPENING_REPLIES[action.slug],
                created_new_conversation=created_new_conversation,
            )

        if not quick_action and looks_like_incident_story(question):
            await self._reserve_user_tokens(user, question)
            return await self._story_chat(
                user=user,
                rag=rag,
                conversation=conversation,
                payload=payload,
                question=question,
                created_new_conversation=created_new_conversation,
                thinking_callback=thinking_callback,
            )

        context = await self._context.build(
            user=user,
            conversation=conversation,
            query=question,
        )

        logger.info(
            "Chat request web_search=%s quick_action=%s user=%s",
            payload.web_search,
            payload.quick_action,
            user.id,
        )

        plan = await self._planner.plan(
            question=question,
            has_uploaded_documents=has_uploaded_documents,
            document_id=document_id,
            matter_id=matter_id,
            conversation_id=conversation_id,
            history=context.history,
            quick_action=quick_action,
            web_search=payload.web_search,
        )

        logger.info(
            "Query plan mode=%s strategy=%s task=%s complexity=%s "
            "requires_authority=%s document_primary=%s sections=%s",
            plan.answer_mode.value,
            plan.retrieval_strategy.value,
            plan.task.value,
            plan.complexity.value,
            plan.requires_legal_authority,
            plan.uploaded_document_primary,
            plan.sections,
        )

        if contracts is not None and plan.task == Task.REVIEW_TABLE:
            if not has_uploaded_documents:
                return await self._finish_without_llm(
                    user=user,
                    conversation=conversation,
                    payload=payload,
                    answer=MISSING_DOCUMENT_REPLIES["review_table"],
                    created_new_conversation=created_new_conversation,
                )
            await self._reserve_user_tokens(user, question)
            return await self._review_table_chat(
                user=user,
                conversation=conversation,
                payload=payload,
                created_new_conversation=created_new_conversation,
                contract_analysis=contracts,
            )

        if contracts is not None and plan.task == Task.PLAYBOOK_REVIEW:
            if not has_uploaded_documents:
                return await self._finish_without_llm(
                    user=user,
                    conversation=conversation,
                    payload=payload,
                    answer=MISSING_DOCUMENT_REPLIES["playbook_review"],
                    created_new_conversation=created_new_conversation,
                )
            await self._reserve_user_tokens(user, question)
            return await self._playbook_review_chat(
                user=user,
                conversation=conversation,
                payload=payload,
                document_id=document_id,
                created_new_conversation=created_new_conversation,
                contract_analysis=contracts,
            )

        if contracts is not None and plan.task == Task.REDLINE:
            if not has_uploaded_documents:
                return await self._finish_without_llm(
                    user=user,
                    conversation=conversation,
                    payload=payload,
                    answer=MISSING_DOCUMENT_REPLIES["redline"],
                    created_new_conversation=created_new_conversation,
                )
            await self._reserve_user_tokens(user, question)
            return await self._redline_chat(
                user=user,
                conversation=conversation,
                payload=payload,
                document_id=document_id,
                created_new_conversation=created_new_conversation,
                contract_analysis=contracts,
            )

        await self._reserve_user_tokens(user, question)
        result = await rag.execute(
            question=question,
            history=context.history,
            memories=context.memories,
            task=plan.task,
            user_id=str(user.id),
            matter_id=matter_id,
            conversation_id=conversation_id,
            document_id=document_id,
            query_plan=plan,
            web_search=payload.web_search,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )

        answer = result["answer"]
        clause_cards = None
        if (
            contracts is not None
            and plan.task == Task.CONTRACT_REVIEW
        ):
            clause_cards = await contracts.extract_for_chat(
                user_id=user.id,
                document_id=UUID(document_id) if document_id else None,
                conversation_id=conversation.id,
                matter_id=conversation.matter_id or payload.matter_id,
            )
            if clause_cards is not None:
                answer = (
                    f"{answer.rstrip()}\n\n"
                    f"{contracts.cards_markdown(clause_cards)}"
                )

        await self._conversation.save_exchange(
            conversation=conversation,
            question=payload.message,
            answer=answer,
            prompt_tokens=result.get("prompt_tokens"),
            completion_tokens=result.get("completion_tokens"),
            total_tokens=result.get("total_tokens"),
            save_user=not payload.regenerate,
        )

        try:
            await self._memory.process_chat(
                user_id=user.id,
                matter_id=conversation.matter_id,
                conversation_id=conversation.id,
                question=payload.message,
                answer=answer,
            )
        except Exception:
            logger.exception(
                "Memory update failed user=%s",
                user.id,
            )

        if created_new_conversation:
            await self._activity_logs.record(
                action=ActivityAction.CONVERSATION_CREATED,
                summary=f'Started conversation "{conversation.title}"',
                user_id=user.id,
                entity_type="conversation",
                entity_id=conversation.id,
                metadata={
                    "title": conversation.title,
                    "matter_id": str(conversation.matter_id)
                    if conversation.matter_id
                    else None,
                    "source": "chat",
                },
            )

        await self._activity_logs.record(
            action=ActivityAction.CHAT_MESSAGE_SENT,
            summary=f'Sent message in conversation "{conversation.title}"',
            user_id=user.id,
            entity_type="conversation",
            entity_id=conversation.id,
            metadata={
                "matter_id": str(conversation.matter_id)
                if conversation.matter_id
                else None,
                "message_preview": payload.message[:120],
            },
        )

        user_quota = await self._record_user_tokens(
            user,
            result.get("total_tokens"),
        )
        return ChatResponse(
            conversation_id=conversation.id,
            response=answer,
            citations=result.get("citations", []),
            sources=result.get("sources", []),
            resources=result.get("resources", []),
            retrieval_metadata=result.get("retrieval_metadata"),
            grounding_status=result.get("grounding_status"),
            user_token_quota=user_quota,
            token_usage=token_usage_from_budget(
                (
                    result.get("retrieval_metadata").token_budget
                    if result.get("retrieval_metadata") is not None
                    else None
                ),
            ),
            clause_cards=clause_cards,
        )

    async def _story_chat(
        self,
        *,
        user: User,
        rag: RAGService,
        conversation,
        payload: ChatRequest,
        question: str,
        created_new_conversation: bool,
        thinking_callback=None,
    ) -> ChatResponse:
        """Same conversation and chat response. One search per act, then stop."""
        if thinking_callback is not None:
            maybe = thinking_callback("Reading each act in the story.")
            if inspect.isawaitable(maybe):
                await maybe
        try:
            story = await StoryAnalysisService(
                llm=rag._llm,
                retriever=rag._retriever,
            ).analyze(question, user_id=str(user.id))
        except Exception:
            logger.exception("Story analysis failed user=%s", user.id)
            return await self._finish_without_llm(
                user=user,
                conversation=conversation,
                payload=payload,
                answer=(
                    "The story could not be analysed. No offence, section, "
                    "or punishment is stated. Send the narrative again in a "
                    "few short sentences."
                ),
                created_new_conversation=created_new_conversation,
                grounding_status="insufficient",
            )

        counsel_used = False
        try:
            answer = await counsel_answer(rag._llm, story)
            counsel_used = bool(answer)
        except Exception:
            logger.exception("Story counsel failed user=%s", user.id)
            answer = ""
        if not answer:
            answer = story_chat_text(story)
        sources = resources_for_story(story)
        if sources not in answer:
            answer = f"{answer.rstrip()}\n\n{sources}"
        story_quota = await self._record_user_tokens(
            user,
            self._estimate_request_tokens(question) // 4
            + TokenUsageService(getattr(self._rag, "_llm", None)).count(
                answer,
                include_system_prompt=False,
            ).tokens,
        )
        try:
            await self._memory.process_chat(
                user_id=user.id,
                matter_id=conversation.matter_id,
                conversation_id=conversation.id,
                question=payload.message,
                answer=answer,
            )
        except Exception:
            logger.exception("Memory update failed user=%s", user.id)

        response = await self._finish_without_llm(
            user=user,
            conversation=conversation,
            payload=payload,
            answer=answer,
            created_new_conversation=created_new_conversation,
            citations=story_citations(story),
            retrieval_metadata=RetrievalMetadataResponse(
                total_selected=sum(len(item.hits) for item in story.retrievals),
                legal_chunks=sum(len(item.hits) for item in story.retrievals),
                query_plan={
                    "mode": "story_analysis",
                    "llm_calls": story.llm_calls + (1 if counsel_used else 0),
                    "llm_latency_ms": round(story.llm_latency_ms),
                    "retrieval_latency_ms": round(story.retrieval_latency_ms),
                    "act_ids": [act.act_id for act in story.acts],
                },
            ),
            grounding_status="preliminary",
            story_graph=story.graph.model_dump(mode="json"),
        )
        response.user_token_quota = story_quota
        return response

    async def _finish_without_llm(
        self,
        *,
        user: User,
        conversation,
        payload: ChatRequest,
        answer: str,
        created_new_conversation: bool,
        clause_cards=None,
        review_table=None,
        playbook_review=None,
        redline=None,
        citations: list[Citation] | None = None,
        retrieval_metadata: RetrievalMetadataResponse | None = None,
        grounding_status: str | None = None,
        story_graph: dict | None = None,
    ) -> ChatResponse:
        await self._conversation.save_exchange(
            conversation=conversation,
            question=payload.message,
            answer=answer,
            save_user=not payload.regenerate,
        )
        if created_new_conversation:
            await self._activity_logs.record(
                action=ActivityAction.CONVERSATION_CREATED,
                summary=f'Started conversation "{conversation.title}"',
                user_id=user.id,
                entity_type="conversation",
                entity_id=conversation.id,
                metadata={
                    "title": conversation.title,
                    "matter_id": str(conversation.matter_id)
                    if conversation.matter_id
                    else None,
                    "source": "chat",
                },
            )
        await self._activity_logs.record(
            action=ActivityAction.CHAT_MESSAGE_SENT,
            summary=f'Sent message in conversation "{conversation.title}"',
            user_id=user.id,
            entity_type="conversation",
            entity_id=conversation.id,
            metadata={
                "matter_id": str(conversation.matter_id)
                if conversation.matter_id
                else None,
                "message_preview": payload.message[:120],
            },
        )
        return ChatResponse(
            conversation_id=conversation.id,
            response=answer,
            citations=citations or [],
            retrieval_metadata=retrieval_metadata,
            grounding_status=grounding_status,
            clause_cards=clause_cards,
            review_table=review_table,
            playbook_review=playbook_review,
            redline=redline,
            story_graph=story_graph,
        )

    async def _review_table_chat(
        self,
        *,
        user: User,
        conversation,
        payload: ChatRequest,
        created_new_conversation: bool,
        contract_analysis: ContractAnalysisService,
    ) -> ChatResponse:
        table = await contract_analysis.review_table(
            user_id=user.id,
            matter_id=conversation.matter_id or payload.matter_id,
            conversation_id=conversation.id,
        )
        if not table.rows:
            answer = MISSING_DOCUMENT_REPLIES["review_table"]
            spent = 0
        else:
            answer = contract_analysis.table_markdown(table)
            spent = self._estimate_request_tokens(payload.message)
        response = await self._finish_without_llm(
            user=user,
            conversation=conversation,
            payload=payload,
            answer=answer,
            created_new_conversation=created_new_conversation,
            review_table=table if table.rows else None,
        )
        response.user_token_quota = await self._record_user_tokens(user, spent)
        return response

    async def _playbook_review_chat(
        self,
        *,
        user: User,
        conversation,
        payload: ChatRequest,
        document_id: str | None,
        created_new_conversation: bool,
        contract_analysis: ContractAnalysisService,
    ) -> ChatResponse:
        review = await contract_analysis.playbook_review_for_chat(
            user_id=user.id,
            document_id=UUID(document_id) if document_id else None,
            conversation_id=conversation.id,
            matter_id=conversation.matter_id or payload.matter_id,
        )
        if review is None:
            answer = MISSING_DOCUMENT_REPLIES["playbook_review"]
            return await self._finish_without_llm(
                user=user,
                conversation=conversation,
                payload=payload,
                answer=answer,
                created_new_conversation=created_new_conversation,
            )
        answer = contract_analysis.playbook_markdown(review)
        response = await self._finish_without_llm(
            user=user,
            conversation=conversation,
            payload=payload,
            answer=answer,
            created_new_conversation=created_new_conversation,
            clause_cards=review.extraction,
            playbook_review=review,
        )
        response.user_token_quota = await self._record_user_tokens(
            user,
            self._estimate_request_tokens(payload.message),
        )
        return response

    async def _redline_chat(
        self,
        *,
        user: User,
        conversation,
        payload: ChatRequest,
        document_id: str | None,
        created_new_conversation: bool,
        contract_analysis: ContractAnalysisService,
    ) -> ChatResponse:
        redline = await contract_analysis.redline_for_chat(
            user_id=user.id,
            document_id=UUID(document_id) if document_id else None,
            conversation_id=conversation.id,
            matter_id=conversation.matter_id or payload.matter_id,
        )
        if redline is None:
            return await self._finish_without_llm(
                user=user,
                conversation=conversation,
                payload=payload,
                answer=MISSING_DOCUMENT_REPLIES["redline"],
                created_new_conversation=created_new_conversation,
            )
        answer = contract_analysis.redline_markdown(redline)
        response = await self._finish_without_llm(
            user=user,
            conversation=conversation,
            payload=payload,
            answer=answer,
            created_new_conversation=created_new_conversation,
            redline=redline,
        )
        response.user_token_quota = await self._record_user_tokens(
            user,
            self._estimate_request_tokens(payload.message),
        )
        return response

    async def chat_stream(
        self,
        *,
        user: User,
        payload: ChatRequest,
    ):
        """Yield SSE-ready dicts: started, status, thinking, token, complete, error."""
        import asyncio

        queue: asyncio.Queue = asyncio.Queue()

        async def on_started(conversation) -> None:
            await queue.put(
                {
                    "event": "started",
                    "conversation_id": str(conversation.id),
                }
            )
            await queue.put(
                {
                    "event": "status",
                    "phase": "retrieving",
                    "detail": (
                        "Reading the story and searching each act…"
                        if looks_like_incident_story(payload.message)
                        else (
                            "Searching the legal corpus and the internet…"
                            if payload.web_search
                            else "Searching the legal corpus…"
                        )
                    ),
                }
            )

        async def on_token(piece: str) -> None:
            await queue.put({"event": "token", "text": piece})

        async def on_thinking(piece: str) -> None:
            await queue.put({"event": "thinking", "text": piece})

        async def heartbeat() -> None:
            # Keep the SSE queue warm while retrieval/LLM runs with no tokens.
            while True:
                await asyncio.sleep(8)
                await queue.put(
                    {
                        "event": "status",
                        "phase": "thinking",
                        "detail": "Still generating — local model is working…",
                    }
                )

        async def run() -> None:
            pulse = asyncio.create_task(heartbeat())
            try:
                response = await self.chat(
                    user=user,
                    payload=payload,
                    token_callback=on_token,
                    thinking_callback=on_thinking,
                    started_callback=on_started,
                )
                await queue.put(
                    {
                        "event": "complete",
                        "conversation_id": str(response.conversation_id),
                        "response": response.response,
                        "citations": [
                            item.model_dump() for item in response.citations
                        ],
                        "sources": [
                            item.model_dump() for item in response.sources
                        ],
                        "resources": [
                            item.model_dump() for item in response.resources
                        ],
                        "grounding_status": response.grounding_status,
                        "token_usage": (
                            response.token_usage.model_dump()
                            if response.token_usage
                            else None
                        ),
                        "clause_cards": (
                            response.clause_cards.model_dump(by_alias=True)
                            if response.clause_cards
                            else None
                        ),
                        "review_table": (
                            response.review_table.model_dump(by_alias=True)
                            if response.review_table
                            else None
                        ),
                        "playbook_review": (
                            response.playbook_review.model_dump(by_alias=True)
                            if response.playbook_review
                            else None
                        ),
                        "redline": (
                            response.redline.model_dump(by_alias=True)
                            if response.redline
                            else None
                        ),
                        "story_graph": response.story_graph,
                    }
                )
            except HTTPException as exc:
                await queue.put(
                    {
                        "event": "error",
                        "status": exc.status_code,
                        "detail": exc.detail,
                    }
                )
            except Exception:
                logger.exception("Streaming chat failed")
                await queue.put(
                    {
                        "event": "error",
                        "status": 503,
                        "detail": "The assistant is temporarily unavailable.",
                    }
                )
            finally:
                pulse.cancel()
                try:
                    await pulse
                except asyncio.CancelledError:
                    pass
                await queue.put(None)

        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def _require_matter_access(self, *, user: User, matter_id) -> None:
        matter = await self._conversation.matters.get(matter_id)
        if matter is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Matter not found.",
            )
        if matter.owner_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You don't have permission to access this matter.",
            )

    async def _verify_document_access(
        self,
        *,
        user: User,
        document_id,
        conversation_id,
        matter_id,
    ) -> Document:
        document = await self._documents.get_by_id(document_id)

        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        if document.owner_id != user.id:
            # Do not leak existence of another user's document
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        accessible = False
        if (
            document.scope == DocumentScope.CONVERSATION
            and document.conversation_id == conversation_id
        ):
            accessible = True
        elif (
            document.scope == DocumentScope.MATTER
            and matter_id is not None
            and document.matter_id == matter_id
        ):
            accessible = True

        if not accessible:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "You don't have permission to access "
                    "this document in the current conversation."
                ),
            )

        if (
            not document.vectorized
            or not (document.extracted_text or "").strip()
        ):
            logger.warning(
                "Document not ready for RAG document_id=%s "
                "processed=%s vectorized=%s",
                document.id,
                document.processed,
                document.vectorized,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=DOCUMENT_NOT_READY_DETAIL,
            )

        return document
