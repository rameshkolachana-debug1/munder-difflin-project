# Reflection Report — Munder Difflin Multi-Agent Inventory System

## System Overview
A sequential 3-agent pipeline built with pydantic-ai to process 20 customer
quote requests for Beaver's Choice Paper Company (Munder Difflin). The system
checks inventory, generates quotes, records transactions, and produces
FULFILLED / PARTIAL / REJECTED statuses for each request.

## Agent Architecture

| Agent | Role | Model |
|-------|------|-------|
| Inventory Analyst | Summarizes stock availability for the customer | gpt-4o-mini |
| Pricing Specialist | Generates itemised price quote with bulk discounts | gpt-4o-mini |
| Response Formatter | Writes professional order confirmation letter | gpt-4o-mini |

Python (no LLM) handles: keyword-based item extraction from request text,
inventory stock checking against SQLite, status determination, and transaction
recording via create_transaction().

## Results Summary
- FULFILLED: 1  |  PARTIAL: 8  |  REJECTED: 11
- Transactions recorded in SQLite for all fulfilled/partial orders
- Financial report generated: Cash $45,470.65 | Inventory $3,932.25

## Key Challenges and Resolutions

**1. pydantic-ai API version breaking change**
The result of agent.run_sync() changed from .data to .output in newer releases.
All calls silently returned AttributeError caught by the outer try/except,
causing every request to show REJECTED. Resolution: diagnosed with a minimal
test_api.py script, then patched all .data calls to .output.

**2. Nested agent calls not allowed in synchronous tools**
pydantic-ai 2.x raises UserError if run_sync() is called inside a synchronous
tool (deadlock risk). Resolution: switched to a flat sequential pipeline where
Python coordinates the three agents rather than agents calling each other.

**3. SQLite date format mismatch**
The database stores dates as ISO-8601 (2025-01-01T00:00:00) but the CSV
uses MM/DD/YY format. Calling get_all_inventory("04/01/25") returned 0 rows
due to string comparison failure. Resolution: added to_db_date() to convert
MM/DD/YY to YYYY-MM-DD before every database query.

**4. LLM parser unreliability for structured output**
Asking the LLM to return JSON caused silent failures — the model added
explanatory text before the array, breaking json.loads(). This caused all
20 requests to be rejected. Resolution: replaced LLM-based parsing with a
Python keyword-to-inventory-item mapping (CATALOG list), making item
extraction fully deterministic and immune to model output variation.

## Design Decisions
- Python controls all business logic; LLMs handle only natural language tasks
- The Pricing Specialist has a get_historical_quotes tool for context-aware pricing
- A fallback response generator ensures the pipeline never crashes silently
- Bulk discount tiers (0 / 5 / 10 / 15%) applied automatically per quantity

## What I Would Improve With More Time
- Use embeddings for semantic similarity matching (e.g. "printer paper" -> A4)
- Add automatic inventory replenishment alerts when stock falls below threshold
- Implement a human-in-the-loop approval step for large orders
- Cache repeated agent calls to reduce API usage and latency
- Expand the catalog mapping to cover more paper product synonyms
