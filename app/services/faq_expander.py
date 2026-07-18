from __future__ import annotations

import json
from typing import Any

from app.services.botengine_llm_client import BotEngineClient


class FAQExpander:
    def __init__(self) -> None:
        self.client = BotEngineClient()

    async def process_faq(
        self,
        *,
        question: str,
        answer: str,
        count: int = 25,
        language: str = "fa",
    ) -> dict[str, Any]:
        count = max(0, min(int(count), 80))

        prompt = self._build_prompt(
            question=question,
            answer=answer,
            count=count,
            language=language,
        )

        raw = await self.client.call_text_llm(prompt)
        data = self.client.parse_json_from_text(raw)

        title = str(data.get("title") or question).strip()
        summary = str(data.get("summary") or answer[:500]).strip()

        keywords = data.get("keywords") or []
        if not isinstance(keywords, list):
            keywords = [str(keywords)]

        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        questions = data.get("questions") or []
        if not isinstance(questions, list):
            questions = []

        cleaned_questions: list[str] = []
        seen = {self._norm(question)}

        for q in questions:
            q_text = str(q).strip()

            if not q_text:
                continue

            key = self._norm(q_text)

            if key in seen:
                continue

            seen.add(key)
            cleaned_questions.append(q_text)

            if len(cleaned_questions) >= count:
                break

        return {
            "title": title,
            "summary": summary,
            "keywords": [str(k).strip() for k in keywords if str(k).strip()],
            "metadata": metadata,
            "questions": cleaned_questions,
        }

    async def expand_question(
        self,
        *,
        question: str,
        answer: str,
        count: int = 25,
        language: str = "fa",
    ) -> list[str]:
        result = await self.process_faq(
            question=question,
            answer=answer,
            count=count,
            language=language,
        )
        return result["questions"]

    def _build_prompt(
        self,
        *,
        question: str,
        answer: str,
        count: int,
        language: str,
    ) -> str:
        schema = {
            "title": "short Persian title for this FAQ",
            "summary": "short Persian summary of the answer",
            "keywords": ["keyword1", "keyword2", "keyword3"],
            "metadata": {
                "topic": "main topic",
                "intent": "main user intent",
                "faq_category": "semantic category",
                "answer_type": "instruction|definition|policy|troubleshooting|pricing|eligibility|general",
                "risk_level": "low|medium|high",
                "requires_human_support": False
            },
            "questions": [
                "expanded user question 1",
                "expanded user question 2"
            ]
        }

        return f"""
You are a production-grade Persian FAQ enrichment and query expansion engine for a multi-tenant RAG chatbot.

Primary goal:
Improve retrieval recall WITHOUT changing the meaning of the FAQ.

For the given FAQ pair, generate:
1. Stable metadata for indexing, filtering, debugging, and answer selection.
2. Up to {count} alternative user questions that can be answered by the exact same FAQ answer.

Language:
{language}

Hard safety and fidelity rules:
- The answer is the source of truth.
- Do NOT change, rewrite, correct, complete, or expand the answer.
- Do NOT introduce facts that are not supported by the answer.
- Do NOT create a question that requires a different answer.
- Do NOT make the question broader than the answer can support.
- Do NOT generate generic questions such as "شرایط چیست؟" unless the original FAQ is also that generic.
- Do NOT include the answer itself inside generated questions.
- Do NOT create marketing claims, legal claims, financial claims, medical claims, guarantees, or policy statements unless explicitly present in the answer.
- Preserve all important entities exactly: product names, company names, service names, document names, codes, numbers, dates, prices, percentages, phone numbers, URLs, and named locations.
- If the original question or answer contains a specific entity, most generated questions should include that entity or a clear synonym.
- Generated questions must be self-contained. Avoid vague references like "این", "اون", "مورد بالا", "همان" unless the referenced entity is explicitly included.

Expansion quality rules:
- Generate natural questions that real Persian chatbot users may ask.
- Include formal Persian variants.
- Include conversational Persian variants.
- Include short user-style variants.
- Include variants with synonyms, different word order, and common spelling variations.
- Include support/request-style phrasing when appropriate.
- Include "چطور/چگونه/آیا/کجا/چه زمانی/شرایط/مدارک/هزینه/پیگیری/مشکل" patterns only when semantically valid.
- Avoid duplicates and near-duplicates.
- Each question must have one clear intent.
- Prefer precise, answerable questions over vague high-recall questions.
- If fewer than {count} high-quality variants are possible, return fewer. Quality is more important than count.

Metadata rules:
- title: short, precise Persian title for this FAQ.
- summary: concise summary of the answer only; do not add facts.
- keywords: 5 to 12 semantic retrieval keywords in Persian; include important entities and synonyms.
- metadata.topic: main topic in 2 to 6 words.
- metadata.intent: user intent in a short phrase.
- metadata.faq_category: stable semantic category such as account, payment, delivery, warranty, technical_support, documents, policy, pricing, eligibility, general.
- metadata.answer_type must be one of:
  instruction, definition, policy, troubleshooting, pricing, eligibility, general.
- metadata.risk_level must be one of low, medium, high:
  low = normal informational FAQ
  medium = operational/policy-sensitive
  high = legal/financial/medical/safety-sensitive or requires strict human confirmation
- metadata.requires_human_support must be true only if the answer explicitly requires operator/human follow-up or the issue cannot be resolved from the FAQ alone.

Output rules:
- Return ONLY valid JSON.
- No markdown.
- No explanation.
- No comments.
- Root object must contain exactly these keys:
  title, summary, keywords, metadata, questions
- Use exactly this structure:
{json.dumps(schema, ensure_ascii=False, indent=2)}

Original FAQ question:
<<<QUESTION_START
{question}
QUESTION_END>>>

FAQ answer:
<<<ANSWER_START
{answer}
ANSWER_END>>>
""".strip()

    def _norm(self, text: str) -> str:
        text = text.strip().lower()
        text = text.replace("ي", "ی").replace("ك", "ک")
        return " ".join(text.split())
