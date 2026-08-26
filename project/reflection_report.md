# Reflection Report — Munder Difflin Multi-Agent Inventory System

## System Overview
An orchestrator-worker multi-agent system built with **pydantic-ai** to process
20 customer quote requests for Beaver's Choice Paper Company (Munder Difflin).
A central Orchestrator Agent delegates inventory, pricing, and sales tasks to
three specialized worker agents, each backed by helper-function tools that read
and write to a SQLite inventory database. Final entry point: `project_solution.py`.

## Agent Architecture

| Agent | Role | Tools Used | Model |
|-------|------|-----------|-------|
| Orchestrator Agent | Plans workflow; delegates to workers via tool calls | delegate_inventory_check, delegate_quote_generation, delegate_order_finalization | gpt-4o-mini |
| Inventory Agent (inventory_agent) | Matches requested items to catalog; reports availability | check_all_inventory -> get_all_inventory(), check_item_stock -> get_stock_level(), check_delivery_timeline -> get_supplier_delivery_date() | gpt-4o-mini |
| Pricing Agent (quoting_agent) | Prices available items with bulk discounts | search_quote_history(), get_cash_balance() | gpt-4o-mini |
| Sales Agent (sales_agent) | Records approved sales; generates customer confirmation | create_transaction(), generate_financial_report() | gpt-4o-mini |

The Orchestrator calls each worker via named async tool functions
(delegate_inventory_check, delegate_quote_generation, delegate_order_finalization),
which use `await agent.run(prompt)` to avoid nested run_sync deadlocks.
Python injects real inventory data into each prompt so LLM decisions are
grounded in actual database values, not hallucinated stock levels.

## Results Summary
- **FULFILLED: 0  |  PARTIAL: 7  |  REJECTED: 13**
- Transactions recorded in SQLite for all partial orders via create_transaction()
- 17 catalog items available; most rejections due to US-grade catalog not carrying
  metric sizes (A4/A3) commonly requested by customers

## Key Challenges and Resolutions

**1. pydantic-ai API version breaking change**
agent.run_sync() result changed from .data to .output in newer releases.
Resolution: patched all .data calls to .output in project_solution.py.

**2. Nested agent calls deadlock in synchronous tools**
pydantic-ai 2.x raises UserError if run_sync() is called inside a synchronous tool.
Resolution: converted all three delegate tool functions to async def and
replaced run_sync with await agent.run(prompt).

**3. SQLite date format mismatch**
Database stores YYYY-MM-DD but CSV uses MM/DD/YY. get_all_inventory('04/01/25')
returned 0 rows. Resolution: added inline date conversion in check_all_inventory,
check_item_stock, and check_delivery_timeline tool functions.

**4. Inventory agent calling delivery tools for in-stock items**
Even with real inventory data injected, inventory_agent called check_delivery_timeline
for in-stock items and marked them unavailable. Resolution: rewrote the
delegate_inventory_check prompt with explicit: Do NOT call check_delivery_timeline;
items in stock ship immediately; use ONLY the inventory data provided.

**5. Status extraction false positives**
The word 'fulfilled' in context ('can be fulfilled by supplier') triggered FULFILLED
status incorrectly. Resolution: switched to regex STATUS: (FULFILLED|PARTIAL|REJECTED)
to match only the explicit status declaration line.

## Design Decisions
- Orchestrator delegates via pydantic-ai tool calls matching the required architecture
- Python injects real inventory data into agent prompts for reliable decisions
- All delegate tools are async def to allow await agent.run() without deadlock
- Single authoritative file: project_solution.py; run_agents_draft.py is a draft only

## What I Would Improve With More Time
- Use embeddings/fuzzy matching to map requests to catalog items
- Add cash_balance_before and cash_balance_after columns to test_results.csv
- Expand catalog to include A4/A3 metric paper sizes
- Add inventory replenishment alerts when stock falls below threshold
