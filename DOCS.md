# Guía conceptual y técnica — Equipo de Agentes Gemini 4

Esta documentación explica de forma clara **de qué se trata el patrón de "un agente, tres asientos"** presentado en las 4 láminas oficiales de Google Cloud y cómo está implementado en este proyecto.

---

## 1. ¿Cuál es la idea central?

En lugar de usar un único modelo para todo (lo cual suele ser **caro y lento** si usás siempre el modelo más pesado, o **poco confiable** si usás siempre el más barato), Google propone dividir un mismo agente en **tres roles especializados** dentro de **una sola conversación persistida en el servidor** (vía **Interactions API**):

| Asiento | Modelo | Rol en el equipo | Pensamiento (`thinking_level`) | Precio / 1M tokens (in / out) |
| :--- | :--- | :--- | :--- | :--- |
| **01 · Cerebro y Juez** | `gemini-4-neon` | **Planner + Verifier**: analiza la tarea, escribe un plan de 3–6 pasos y verifica cada resultado (`pass` o `revise`). | Default: `HIGH` (`LOW` → `XHIGH`) | `$3.00 / $15.00` (`$0.15` cacheado) |
| **02 · Manos rápidas** | `gemini-4-hydrogen` | **Parallel Workers**: varios workers ejecutan en paralelo pasos acotados (código, tests, archivos concretos). | Default: `HIGH`, usar `MEDIUM` en turnos sensibles a latencia (`LOW` → `XHIGH`) | `$1.50 / $7.50` |
| **03 · Especialista profundo** | `gemini-4-carbon` | **Deep Long-Horizon Worker**: toma el paso más difícil o de largo aliento (arquitectura, migraciones, seguridad, ciencia) sin editar archivos. | Default: `MEDIUM` (`LOW` → `HIGH`, **no tiene `XHIGH`**) | `$4.00 / $20.00` |

> **Analogía rápida:** Pensalo como un equipo de ingeniería real: **Neon** es el Tech Lead que divide el trabajo y hace code review; **Hydrogen** son los desarrolladores que implementan módulos concretos en paralelo; **Carbon** es el Principal Architect que diseña la migración más riesgosa antes de tocar producción.

---

## 2. ¿Cómo fluye una tarea de principio a fin?

```mermaid
flowchart TD
    U["1. Usuario / Frontend (Cloud Run)"] -->|task + files| N1["2. Gemini 4 Neon (HIGH)\nPlanner · store=True → plan.id"]
    N1 -->|previous_interaction_id=plan.id| W1["3a. Worker A (Hydrogen · MEDIUM)"]
    N1 -->|previous_interaction_id=plan.id| W2["3b. Worker B (Hydrogen · MEDIUM)"]
    N1 -->|previous_interaction_id=plan.id| W3["3c. Worker C (Hydrogen · MEDIUM)"]
    N1 -->|previous_interaction_id=plan.id\nbackground=True · v1beta1| C1["3d. Deep Worker (Carbon · MEDIUM)\nlong decode · continuation_token"]

    W1 --> J["4. Join + tool `update`\n(previous_step, plan, next_step)"]
    W2 --> J
    W3 --> J
    C1 --> J

    J --> N2["5. Gemini 4 Neon (HIGH)\nVerifier · pass o revise"]
    N2 -->|revise: solo pasos fallidos| W2
    N2 -->|pass| R["6. Respuesta estructurada\nJSON vía response_schema"]
```

### Paso a paso
1. **Entrada (`task + files`)**: llega un pedido del usuario (vía CLI o servicio FastAPI/Cloud Run).
2. **Planificación (Neon)**: `gemini-4-neon` en nivel `HIGH` crea un plan numerado de 3 a 6 pasos (`ExecutionPlan`) indicando para cada paso quién es el dueño (`worker` o `deep_job`), qué archivos puede tocar y qué chequeo demuestra que terminó bien. Se guarda en el servidor con `store=True` y devuelve un `plan.id`.
3. **Ejecución en paralelo (Hydrogen + Carbon)**:
   - Cada paso de tipo `worker` se despacha en paralelo a `gemini-4-hydrogen` pasando `previous_interaction_id=plan.id`. Así el worker **ya ve el plan y el contexto sin reenviarlo**.
   - El paso más complejo (`deep_job`) se envía a `gemini-4-carbon` con `background=True` (en `v1beta1`) para soportar salidas muy largas (*long decodes*) sin timeouts HTTP.
4. **Unión y registro de estado (`update` tool)**: en vez de dejar notas en texto suelto, el estado de avance se registra con la herramienta estructurada `update(previous_step, plan, next_step)`.
5. **Verificación y bucle de corrección (Neon)**: `gemini-4-neon` revisa los `StepReport` de Hydrogen y el `DeepJobDesign` de Carbon contra los criterios de aceptación.
   - Si todo cumple → responde `pass`.
   - Si algún paso falla → responde `revise` con el `exact_fix` y el orquestador **reintenta únicamente ese paso** en Hydrogen (hasta `max_revision_rounds`).
6. **Respuesta final estructurada**: se entrega un JSON validado contra `response_schema` (`FinalAnswer`).

---

## 3. Reglas clave de Gemini 4 (y cómo evitar HTTP 400)

Las 4 láminas remarcan reglas estrictas que el proyecto ya valida automáticamente antes de llamar a la API:

1. **Presupuesto de contexto compartido:** los tres modelos comparten `1,048,576` tokens entre **input + output**. Los tokens de razonamiento cuentan dentro de `max_output_tokens`.
2. **Implicit Caching automático:** prefijos repetidos de `4,096+` tokens se cachean automáticamente (en Neon el input cacheado cuesta `$0.15 / 1M` frente a `$3.00 / 1M`).
3. **Parámetros prohibidos en Gemini 4:**
   - `thinking_budget` → **HTTP 400** (usar `thinking_level`).
   - `thinking_level="MINIMAL"` → **HTTP 400**.
   - `temperature` / sampling overrides → ignorados o rechazados; la forma de la respuesta se controla con `response_schema` / `response_format`.
   - `thinking_level="XHIGH"` en `gemini-4-carbon` → **no existe** (solo `LOW`, `MEDIUM`, `HIGH`).
4. **Herramientas y llamadas en paralelo:**
   - Archivos (PDF, Office, imágenes, audio, video) devueltos por una herramienta van **dentro de `function_result`**, nunca como un nuevo turno de usuario. Para video interactivo usar `media_processing="agentic"`.
   - Si un turno pide múltiples herramientas en paralelo, todas las respuestas deben volver **en un solo turno** respetando el mismo `call_id`, `name` y orden exacto (si no, **HTTP 400**).
   - Regla operativa de Hydrogen: si una herramienta falla 2 veces seguidas, el worker debe frenar y reportar qué falló.
5. **Long decodes en Carbon:**
   - Un segmento en primer plano corta en `65,536` tokens (streaming) o `32,768` (sin streaming).
   - Para llegar hasta `1,048,576` tokens se usa `background=True` (o `continuation_token`) con `v1beta1`.
   - Entre segmentos de continuación **no se puede cambiar** `model`, `system_instruction`, `tools` ni `thinking_level` (si cambia alguno, devuelve **HTTP 400**).
6. **Regiones soportadas en Google Cloud:** `global`, `us` y `eu`.

---

## 4. Cómo se mapea cada concepto al código de este repositorio

| Concepto de las láminas | Archivo en este proyecto | Qué hace |
| :--- | :--- | :--- |
| Registro de modelos, costos, regiones y reglas HTTP 400 | `src/gemini4_team/config.py` | Define `MODEL_REGISTRY`, `TeamConfig` y los validadores (`validate_thinking_level`, `validate_generation_config`, `validate_continuation_invariants`). |
| Salida estructurada (`response_schema` / `response_format`) | `src/gemini4_team/schemas.py` | Contratos Pydantic: `ExecutionPlan`, `StepReport`, `DeepJobDesign`, `StateUpdate`, `VerificationReport`, `FinalAnswer`. |
| Prompts *Try this* (láminas 2, 3 y 4) | `src/gemini4_team/prompts.py` | System prompts y builders para Neon (Planner/Verifier), Hydrogen (Worker) y Carbon (Deep Worker). |
| Tool `update` + respuestas `function_result` en paralelo | `src/gemini4_team/tools.py` | `UPDATE_TOOL_DECLARATION`, `ToolDispatcher` con orden/IDs preservados y corte tras 2 fallos. |
| Interactions API (`store=True`, `previous_interaction_id`, `background=True`) | `src/gemini4_team/client.py` | `GoogleGenAIInteractionsBackend` (real sobre `google-genai`) y `MockInteractionsBackend` (pruebas locales gratis). |
| Orquestación completa de 6 pasos + bucle `revise` | `src/gemini4_team/orchestrator.py` | `AgentTeamOrchestrator.run()` coordina los 3 asientos con `asyncio.gather`. |
| Interfaz de línea de comandos | `src/gemini4_team/cli.py` | Comando `gemini4-team` (`models` y `run` con `--mock`, `--simulate-revision`, `--files`, `--json`). |
| Frontend Cloud Run | `src/gemini4_team/server.py` + `Dockerfile` | Endpoints FastAPI `GET /health` y `POST /run` listos para contenedorizar. |

---

## 5. Enlaces de documentación oficial (Google / Google Cloud)

- **Gemini API — Interactions API:** https://ai.google.dev/gemini-api/docs/interactions
- **Gemini API — Modelos (Gemini 4 Neon, Hydrogen, Carbon):** https://ai.google.dev/gemini-api/docs/models
- **Gemini API — Thinking & Structured Outputs:** https://ai.google.dev/gemini-api/docs/thinking
- **Gemini API — Changelog:** https://ai.google.dev/gemini-api/docs/changelog
- **Google Cloud / Vertex AI — Generative AI Docs:** https://cloud.google.com/vertex-ai/generative-ai/docs
- **SDK oficial de Python (`google-genai`):** https://github.com/googleapis/python-genai
