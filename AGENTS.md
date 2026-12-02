# AGENTS.md — Instrucciones para agentes sobre este blueprint (Gemini 4 Agent Team)

Este repositorio es una **plantilla (blueprint) reutilizable** para construir agentes con el patrón oficial de Google Cloud de **tres asientos sobre Gemini 4** (`gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`) y la **Interactions API**.

Cuando el usuario te pida adaptar este proyecto a un caso de uso concreto, seguí estas reglas.

---

## 1. Qué archivos adaptar vs. qué archivos mantener intactos

### Archivos de dominio (ADAPTAR al caso de uso del usuario)
1. **`src/gemini4_team/schemas.py`**
   - Reemplazá o extendé los contratos Pydantic según el dominio:
     - `StepReport` (salida estructurada de cada worker Hydrogen).
     - `DeepJobDesign` (salida estructurada del análisis profundo de Carbon).
     - `FinalAnswer` (respuesta final que consume el frontend o caller).
   - Mantené `ExecutionPlan` (3 a 6 pasos con `owner: "worker" | "deep_job"`), `StateUpdate` (`previous_step`, `plan`, `next_step`) y `VerificationReport` (`pass` | `revise` + `exact_fix`).
2. **`src/gemini4_team/prompts.py`**
   - Adaptá `NEON_PLANNER_SYSTEM_PROMPT`, `NEON_VERIFIER_SYSTEM_PROMPT`, `build_hydrogen_worker_prompt()` y `build_carbon_deep_job_prompt()` al dominio, criterios de aceptación y restricciones del negocio.
   - Conservá la regla operativa de Hydrogen: *"If a tool call fails twice, stop and report what failed"*.
3. **`src/gemini4_team/tools.py`**
   - Declarar e implementar las herramientas reales del caso de uso (escritura controlada de archivos, SQL/BigQuery, PDFs/Office, APIs externas o servidores MCP con `defer_loading`).
   - Registrarlas en `ToolDispatcher` y pasarlas a los workers correspondientes en `orchestrator.py`.
   - **No eliminar la herramienta `update`** (`previous_step`, `plan`, `next_step`).
4. **Mocks y tests (`src/gemini4_team/client.py` → `MockInteractionsBackend`, y `tests/test_orchestrator.py`)**
   - Cuando modifiques `schemas.py`, actualizá los payloads de ejemplo en `MockInteractionsBackend` y agregá tests para las nuevas herramientas y flujos del dominio.

### Motor de infraestructura (MANTENER la arquitectura y los invariantes)
- **`src/gemini4_team/config.py`**: registro de modelos y validadores HTTP 400. Solo cambies valores por defecto de `thinking_level` si el caso de uso lo justifica.
- **`src/gemini4_team/client.py`**: wrapper de `google-genai` (`store=True`, `previous_interaction_id`, `background=True` en `v1beta1`, polling y chequeo de invariantes).
- **`src/gemini4_team/orchestrator.py`**: flujo de 6 pasos (Neon planifica → fan-out paralelo Hydrogen + Carbon → Join + `update` → Neon verifica y reintenta solo los pasos marcados `revise` → `FinalAnswer`). Modificalo solo si necesitás cablear nuevas tools o cambiar la política de ruteo hacia Carbon.
- **`src/gemini4_team/server.py` y `Dockerfile`**: servicio FastAPI listo para Cloud Run.

---

## 2. Reglas no negociables de Gemini 4 (evitar HTTP 400)

Nunca rompas estas restricciones al adaptar el proyecto:

1. **Prohibido usar `thinking_budget` o `thinking_level="MINIMAL"`** (devuelven HTTP 400).
2. **Prohibido usar `temperature` o parámetros de sampling**; controlá el formato con `response_schema` / `response_format` + `response_mime_type="application/json"`.
3. **Prohibido usar `thinking_level="XHIGH"` en `gemini-4-carbon`** (Carbon solo soporta `LOW`, `MEDIUM`, `HIGH`).
4. **Encadenamiento de contexto:** pasá `store=True` en el plan de Neon y encadená los workers con `previous_interaction_id=plan.id`.
5. **Salida de herramientas (`function_result`):** archivos (PDF, Office, imágenes, audio, video) y resultados de queries deben volver dentro de `function_result`, nunca como un turno de usuario nuevo. Para video interactivo usar `media_processing="agentic"`.
6. **Llamadas en paralelo limpias:** todas las respuestas de un turno con múltiples `function_call` deben volver en un único turno respetando `call_id`, `name` y orden exacto.
7. **Long decodes de Carbon:** mantener `background=True` y `api_version="v1beta1"`, y **no cambiar** `model`, `system_instruction`, `tools` ni `thinking_level` entre segmentos de continuación.
8. **Regiones válidas en Vertex AI / Agent Platform:** `global`, `us`, `eu`.

---

## 3. Verificación obligatoria tras cada adaptación

Antes de dar por terminada una adaptación, ejecutá y verificá que pasen sin errores:

```powershell
uv run pytest -v
uv run gemini4-team run "<tarea de ejemplo del nuevo dominio>" --mock --simulate-revision
```

Consultá `DOCS.md` para la referencia completa de la arquitectura y enlaces oficiales de Google Cloud / Gemini API.
