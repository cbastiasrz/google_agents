# Gemini 4 Agent Team (Neon + Hydrogen + Carbon)

Proyecto base en Python que implementa la arquitectura de **tres asientos** de la guía oficial de Google Cloud para agentes con la familia **Gemini 4** sobre la **Interactions API**:

| Asiento | Modelo | Rol | Thinking por defecto | Niveles válidos | Costo / 1M (in / out) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | `gemini-4-neon` | Planner + Verifier | `HIGH` | `LOW` → `XHIGH` | `$3.00 / $15.00` (`$0.15` cached) |
| **02** | `gemini-4-hydrogen` | Parallel Worker | `HIGH` (`MEDIUM` en turnos sensibles a latencia) | `LOW` → `XHIGH` | `$1.50 / $7.50` |
| **03** | `gemini-4-carbon` | Deep Long-Horizon Worker | `MEDIUM` | `LOW` → `HIGH` *(sin `XHIGH`)* | `$4.00 / $20.00` |

## Arquitectura implementada

```text
Prompt + archivos
   │
   ▼
[1] Gemini 4 Neon (HIGH, store=True) ──► Plan estructurado de 3–6 pasos (plan.id)
   │
   ├──► [2a] Workers en paralelo (Gemini 4 Hydrogen, MEDIUM)  ──┐
   │         Encadenados con previous_interaction_id=plan.id    │
   │                                                            ├──► Join + tool `update`
   └──► [2b] Deep job (Gemini 4 Carbon, MEDIUM, background=True)┘    (previous_step, plan, next_step)
             Long decode administrado por servidor (v1beta1)
                                                                │
                                                                ▼
                                                [3] Gemini 4 Neon (HIGH) · Verifier
                                                    ├── pass   ──► FinalAnswer JSON (`response_schema`)
                                                    └── revise ──► Reintenta solo los pasos fallidos en Hydrogen
```

### Reglas de Gemini 4 validadas automáticamente en `config.py`
- Presupuesto compartido de `1,048,576` tokens (`in + out`) e *implicit cache* a partir de prefijos de `4,096+` tokens.
- Bloqueo preventivo de `MINIMAL`, `thinking_budget` y `temperature` (evita errores HTTP 400).
- Bloqueo de `XHIGH` en `gemini-4-carbon`.
- Regiones válidas para Vertex AI / Agent Platform: `global`, `us`, `eu`.
- Estado registrado mediante la herramienta `update` (`previous_step`, `plan`, `next_step`) y respuestas de herramientas devueltas estrictamente como `function_result` preservando orden, `call_id` y `name`.
- Validación de invariantes entre segmentos de continuación (`model`, `system_instruction`, `tools`, `thinking_level`).

## Estructura del proyecto

```text
gemini4-agent-team/
├── AGENTS.md           # Instrucciones automáticas para agentes al adaptar este blueprint
├── DOCS.md             # Guía conceptual, diagrama de flujo y enlaces oficiales
├── .agents/skills/adapt-blueprint/SKILL.md  # Procedimiento guiado de adaptación por dominio
├── .env.example
├── Dockerfile
├── pyproject.toml
├── src/gemini4_team/
│   ├── config.py        # Registro de modelos y validadores HTTP 400
│   ├── schemas.py       # Contratos Pydantic (ADAPTAR al dominio)
│   ├── prompts.py       # Prompts base de Neon, Hydrogen y Carbon (ADAPTAR al dominio)
│   ├── tools.py         # Tool `update`, herramientas de workspace y dispatcher paralelo (ADAPTAR al dominio)
│   ├── client.py        # Wrapper Interactions API (google-genai) + MockInteractionsBackend
│   ├── orchestrator.py  # Flujo completo Plan -> Fan-out -> Join -> Verify/Revise
│   ├── cli.py           # CLI con Rich (`gemini4-team`)
│   └── server.py        # API FastAPI lista para Cloud Run (`POST /run`, `GET /health`)
└── tests/
    └── test_orchestrator.py
```

## Inicio rápido (con `uv`)

### 1. Instalar dependencias
```powershell
uv sync --extra dev
```

### 2. Probar todo el flujo localmente sin API key (`--mock`)
```powershell
uv run gemini4-team models
uv run gemini4-team run "Agregar un endpoint de facturación y diseñar la migración de storage" --mock --simulate-revision
```

### 3. Ejecutar con la API real de Gemini 4
Copiá `.env.example` a `.env` y configurá tu clave:
```powershell
Copy-Item .env.example .env
# Editá .env con GEMINI_API_KEY=... (o GOOGLE_GENAI_USE_VERTEXAI=true + GOOGLE_CLOUD_PROJECT=...)
uv run gemini4-team run "Auditar la API actual y proponer migración de almacenamiento"
```

### 4. Levantar el servicio FastAPI (Cloud Run local)
```powershell
uv run uvicorn gemini4_team.server:app --reload --port 8080
```

### 5. Correr los tests
```powershell
uv run pytest
```
