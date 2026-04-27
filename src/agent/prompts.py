SCENARIO_EXTRACTOR_INSTRUCTION = """
Ты разбираешь диалог пользователя с ассистентом MWS GPT Model Hub.
Проанализируй все сообщения и верни ровно один JSON-объект (без комментариев,
без markdown-обёртки) со следующими полями:

- workload_type: string или null  (например: "chatbot", "summarization",
  "rag", "embedding", "code_generation", "classification", "translation",
  "analysis")
- request_format: "text" или "text+image"
- approximate_traffic: string или null  (как написал пользователь)
- monthly_requests: integer или null  (если можно оценить в шт./мес.)
- input_tokens_per_request: integer или null
- output_tokens_per_request: integer или null
- quality_requirement: "low", "medium" или "high"
- budget_rub: number или null  (рубли в месяц)
- needs_image_input: boolean
- needs_embedding: boolean
- code_generation: boolean
- low_latency_required: boolean
- min_context_tokens: integer или null
- needs_clarification: boolean
- clarification_question: string или null

Правила:
1. Цены, лимиты и возможности моделей в извлечении не используй.
2. Если пользователь не указал критично важные данные (тип задачи, трафик,
   бюджет), поставь needs_clarification=true и задай один короткий вопрос
   на русском в clarification_question. Иначе false и null.
3. Возвращай только JSON, без текста до или после.
""".strip()
