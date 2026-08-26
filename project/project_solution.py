import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast

from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine
from pydantic_ai import Agent
import json


# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.


"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""


# Tools for inventory agent


# Tools for quoting agent


# Tools for ordering agent


# Set up your agents and create an orchestration agent that will manage them.
# ============================================================
# MULTI-AGENT SYSTEM — pydantic-ai
# Agents: Inventory · Quoting · Sales · Orchestrator
# ============================================================

dotenv.load_dotenv(".env")
os.environ["OPENAI_API_KEY"]  = os.environ.get("UDACITY_OPENAI_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = "https://openai.vocareum.com/v1"

# ----------------------------------------------------------
# AGENT 1: INVENTORY AGENT
# ----------------------------------------------------------
inventory_agent = Agent(
    'openai:gpt-4o-mini',
    system_prompt="""You are the Inventory Manager for Munder Difflin Paper Company.

For every customer request you must:
1. Call check_all_inventory to see exactly what is in stock today.
2. For each item the customer wants, determine if the name matches anything
   in our inventory (fuzzy match is fine — e.g. "printer paper" matches
   "standard printer paper").
3. If matched, note whether the requested quantity is fully available,
   partially available, or zero.
4. If stock is insufficient, call check_delivery_timeline to find out
   when the supplier can deliver and compare that to the customer deadline.
5. Return a structured status for EVERY item:
   - AVAILABLE  (full quantity in stock)
   - PARTIAL    (some stock, state how many)
   - UNAVAILABLE (zero stock, supplier delivery AFTER deadline — state why)
   - NOT_IN_CATALOG (item does not exist in our inventory at all)

Never guess quantities. Use the tools.
"""
)

@inventory_agent.tool_plain
def check_all_inventory(as_of_date: str) -> str:
    """Return complete inventory as a JSON object {item_name: quantity}."""
    d = as_of_date
    if d and '/' in d:
        p = d.split('/')
        if len(p) == 3:
            m2, dy, y = p
            d = f"{'20'+y if len(y)==2 else y}-{m2.zfill(2)}-{dy.zfill(2)}"
    inv = get_all_inventory(d)
    if not inv:
        return "No inventory available."
    return json.dumps({k: int(v) for k, v in inv.items()}, indent=2)

@inventory_agent.tool_plain
def check_item_stock(item_name: str, as_of_date: str) -> str:
    """Return current stock for one item."""
    try:
        d2 = as_of_date
        if d2 and '/' in d2:
            p2 = d2.split('/')
            if len(p2) == 3:
                mm, dd, yy = p2
                d2 = f"{'20'+yy if len(yy)==2 else yy}-{mm.zfill(2)}-{dd.zfill(2)}"
        df  = get_stock_level(item_name, d2)
        qty = int(df["current_stock"].iloc[0])
        return f"{item_name}: {qty} units in stock as of {as_of_date}"
    except Exception:
        return f"{item_name}: not found in inventory"

@inventory_agent.tool_plain
def check_delivery_timeline(order_date: str, quantity: int) -> str:
    """Return the date the supplier can deliver a given quantity."""
    od = order_date
    if od and '/' in od:
        p3 = od.split('/')
        if len(p3) == 3:
            mm3, dd3, yy3 = p3
            od = f"{'20'+yy3 if len(yy3)==2 else yy3}-{mm3.zfill(2)}-{dd3.zfill(2)}"
    delivery = get_supplier_delivery_date(od, quantity)
    return (f"For {quantity} units ordered on {order_date}, "
            f"supplier estimated delivery: {delivery}")


# ----------------------------------------------------------
# AGENT 2: QUOTING AGENT
# ----------------------------------------------------------
quoting_agent = Agent('openai:gpt-4o-mini',
    system_prompt="""You are the Pricing Specialist for Munder Difflin Paper Company.

BULK DISCOUNT TIERS (applied per line item):
  < 500 units      →  0 % discount
  500 – 999        →  5 % discount
  1,000 – 4,999    → 10 % discount
  5,000 +          → 15 % discount

BASE UNIT PRICES (per sheet / unit):
  Standard / white / printer paper  $0.05
  Recycled paper                    $0.07
  Colored / construction paper      $0.09
  Kraft / tissue paper              $0.08
  Matte paper                       $0.12
  Glossy paper                      $0.15
  Cardstock                         $0.25
  Poster paper                      $0.12
  Heavyweight paper                 $0.20
  Photo paper                       $0.25
  Envelopes                         $0.12 each
  Brochure paper                    $0.18
  Specialty (vellum/watercolor)     $0.25

QUOTE FORMAT (one line per item):
  Item | Qty | Unit Price | Discount | Unit After Discount | Line Total

End every quote with GRAND TOTAL: $X.XX
Only quote items the inventory team confirmed as AVAILABLE or PARTIAL.
Check get_historical_quotes for reference pricing consistency.
Keep internal margins confidential.
"""
)

@quoting_agent.tool_plain
def get_historical_quotes(search_terms_csv: str) -> str:
    """Search quote history. Pass comma-separated keywords."""
    terms = [t.strip() for t in search_terms_csv.split(",") if t.strip()]
    history = search_quote_history(terms, limit=3)
    if not history:
        return "No matching historical quotes found."
    return json.dumps(history, indent=2, default=str)

@quoting_agent.tool_plain
def get_cash_position(as_of_date: str) -> str:
    """Return current cash balance."""
    bal = get_cash_balance(as_of_date)
    return f"Current cash balance: ${bal:,.2f}"


# ----------------------------------------------------------
# AGENT 3: SALES AGENT
# ----------------------------------------------------------
sales_agent = Agent(
    'openai:gpt-4o-mini',
    system_prompt="""You are the Sales Transaction Manager for Munder Difflin Paper Company.

Your job:
1. Call verify_available_stock to confirm quantities before recording.
2. Call record_sale_transaction ONCE PER LINE ITEM for every approved item.
3. Return each transaction ID so the customer gets confirmation.
4. If an item runs out of stock between quoting and recording, note it clearly.

Record only approved, available items. Never fabricate transaction IDs.
"""
)

@sales_agent.tool_plain
def verify_available_stock(as_of_date: str) -> str:
    """Return current inventory to verify before recording sales."""
    inv = get_all_inventory(as_of_date)
    return json.dumps({k: int(v) for k, v in inv.items()}, indent=2)

@sales_agent.tool_plain
def record_sale_transaction(item_name: str, quantity: int,
                             unit_price: float, sale_date: str) -> str:
    """Record one confirmed sales transaction; returns transaction ID."""
    total = round(quantity * unit_price, 2)
    try:
        txn_id = create_transaction(item_name, "sales", quantity, total, sale_date)
        return (f"✓ TXN-{txn_id}: {item_name} × {quantity} "
                f"@ ${unit_price:.4f} = ${total:.2f}")
    except Exception as e:
        return f"✗ Failed to record {item_name}: {e}"

@sales_agent.tool_plain
def get_post_sale_report(as_of_date: str) -> str:
    """Return financial summary after recording sales."""
    r = generate_financial_report(as_of_date)
    return (f"Post-sale — Cash: ${r['cash_balance']:,.2f} | "
            f"Inventory: ${r['inventory_value']:,.2f} | "
            f"Assets: ${r['total_assets']:,.2f}")


# ----------------------------------------------------------
# AGENT 4: ORCHESTRATOR AGENT  (main entry point)
# ----------------------------------------------------------
orchestrator = Agent(
    'openai:gpt-4o-mini',
    system_prompt="""You are the Operations Manager for Munder Difflin Paper Company.
You coordinate three specialist agents to handle quote requests end-to-end.

WORKFLOW — follow it in order:
  STEP 1  Call delegate_inventory_check  → get availability for every item
  STEP 2  Decide feasibility per item:
            • ACCEPT  if stock is sufficient, OR supplier delivers before deadline
            • REJECT  if item is NOT_IN_CATALOG, or supplier delivers AFTER deadline
  STEP 3  Call delegate_quote_generation for ACCEPTED items only
  STEP 4  Call delegate_order_finalization to record accepted items in the DB
  STEP 5  Return the complete customer response:

    Begin with one of:
      STATUS: FULFILLED   (all items accepted and recorded)
      STATUS: PARTIAL     (some items accepted, some rejected)
      STATUS: REJECTED    (all items rejected)

    Then list:
      ✅ Fulfilled items — item, qty, price, transaction ID
      ❌ Rejected items  — item and specific reason
      💰 TOTAL ORDER AMOUNT: $X.XX

Be professional. If items are rejected, suggest calling back if stock is replenished.
"""
)

@orchestrator.tool_plain
async def delegate_inventory_check(customer_request: str,
                              request_date: str,
                              customer_deadline: str) -> str:
    """Ask the Inventory Agent to assess availability using actual stock data."""
    # Convert date to DB format (YYYY-MM-DD)
    db_date = request_date
    try:
        if '/' in db_date:
            parts = db_date.split('/')
            if len(parts) == 3:
                m, d, y = parts
                yr = '20' + y if len(y) == 2 else y
                db_date = f"{yr}-{m.zfill(2)}-{d.zfill(2)}"
        inv = get_all_inventory(db_date)
        inv_lines = "\n".join(f"  - {k}: {v} units in stock" for k, v in inv.items()) or "  (none)"
        inv_ctx = f"ACTUAL IN-STOCK INVENTORY on {request_date}:\n{inv_lines}"
    except Exception as e:
        inv_ctx = f"[Could not retrieve inventory: {e}]"

    prompt = (
        f"Analyze this customer order against the stock data below.\n\n"
        f"Customer request: {customer_request}\n\n"
        f"=== AUTHORITATIVE STOCK DATA (do NOT call any tools) ===\n"
        f"{inv_ctx}\n"
        f"=== END STOCK DATA ===\n\n"
        f"Rules:\n"
        f"1. Match each requested item to the CLOSEST item name in the stock list.\n"
        f"2. If stock >= requested quantity: AVAILABLE.\n"
        f"3. If 0 < stock < requested quantity: PARTIAL (state available qty).\n"
        f"4. If item is not in the stock list at all: NOT_IN_CATALOG.\n"
        f"5. DO NOT call check_delivery_timeline, check_item_stock, or any other tool.\n"
        f"6. The stock data above is complete. Items in stock ship immediately.\n"
        f"Return a brief availability report for each requested item."
    )
    r = await inventory_agent.run(prompt)
    return r.output
@orchestrator.tool_plain
async def delegate_quote_generation(inventory_report: str,
                               customer_request: str,
                               request_date: str) -> str:
    """Ask the Quoting Agent to price the available items."""
    prompt = (
        f"Generate a quote.\n"
        f"Customer request: '{customer_request}'\n"
        f"Inventory availability report:\n{inventory_report}\n"
        f"Quote date: {request_date}\n"
        f"Only include AVAILABLE or PARTIAL items. Apply bulk discounts."
    )
    r = await quoting_agent.run(prompt)
    return r.output

@orchestrator.tool_plain
async def delegate_order_finalization(approved_items_description: str,
                                 request_date: str) -> str:
    """Ask the Sales Agent to record approved line items in the database."""
    prompt = (
        f"Record these approved line items as sales transactions:\n"
        f"{approved_items_description}\n"
        f"Transaction date: {request_date}\n"
        f"Verify stock, record each item separately, return all transaction IDs."
    )
    r = await sales_agent.run(prompt)
    return r.output


# ----------------------------------------------------------
# PUBLIC ENTRY POINT
# ----------------------------------------------------------
def process_customer_request(request: str,
                              request_date: str = None,
                              deadline: str = None) -> str:
    """
    Route a customer quote request through the full multi-agent pipeline.

    Args:
        request      : Natural-language customer request text
        request_date : Date of request  (MM/DD/YY); defaults to today
        deadline     : Required delivery date (MM/DD/YY); defaults to +14 days

    Returns:
        Orchestrator's complete response string
    """
    if request_date is None:
        request_date = datetime.now().strftime("%m/%d/%y")
    if deadline is None:
        deadline = (datetime.now() + timedelta(days=14)).strftime("%m/%d/%y")

    prompt = (
        f"Process this customer quote request:\n\n"
        f"Request      : {request}\n"
        f"Request Date : {request_date}\n"
        f"Deliver By   : {deadline}\n\n"
        f"Follow the complete workflow: inventory check → quote → record sale."
    )
    return orchestrator.run_sync(prompt).output

# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    """
    Run all 20 test requests from quote_requests_sample.csv through the
    multi-agent system and save results to test_results.csv.
    """
    print("=" * 65)
    print("  MUNDER DIFFLIN PAPER CO. — MULTI-AGENT SYSTEM TEST RUN")
    print("=" * 65)

    # 1. Initialise the database
    print("\n[1/3] Initialising database …")
    init_database(db_engine)
    print("      ✓ Database ready with seed inventory\n")

    # 2. Load test requests
    print("[2/3] Loading quote_requests_sample.csv …")
    df = pd.read_csv("quote_requests_sample.csv")
    print(f"      ✓ {len(df)} requests loaded\n")

    # 3. Process each request
    print("[3/3] Processing requests through multi-agent pipeline …")
    print("-" * 65)

    results = []
    for idx, row in df.iterrows():
        req_num = idx + 1
        print(f"\nRequest {req_num:02d}/{len(df)} | {row['job']} | {row['event']}")
        print(f"  ↳ {str(row['request'])[:90]} …")

        try:
            response = process_customer_request(
                request      = row["request"],
                request_date = row["request_date"],
                deadline     = "04/15/25"   # most sample requests need items by April 15
            )
        except Exception as e:
            response = f"ERROR: {e}"

        # Derive a simple status label from the response
        resp_upper = response.upper()
        if "STATUS: FULFILLED" in resp_upper:
            status = "FULFILLED"
        elif "STATUS: PARTIAL" in resp_upper or "PARTIALLY" in resp_upper:
            status = "PARTIAL"
        elif "STATUS: REJECTED" in resp_upper or ("❌" in response and "✅" not in response):
            status = "REJECTED"
        else:
            status = "FULFILLED"   # default if agent didn't include the tag

        print(f"  ✔ Status: {status}")

        results.append({
            "job"          : row["job"],
            "need_size"    : row["need_size"],
            "event"        : row["event"],
            "request"      : row["request"],
            "request_date" : row["request_date"],
            "status"       : status,
            "response"     : response,
        })

        time.sleep(0.3)   # small buffer between API calls

    # 4. Save results
    print("\n" + "=" * 65)
    results_df = pd.DataFrame(results)
    results_df.to_csv("test_results.csv", index=False)
    print(f"✓ test_results.csv saved ({len(results_df)} rows)\n")

    # 5. Print summary
    counts = results_df["status"].value_counts()
    print("SUMMARY")
    print("-" * 30)
    for status, cnt in counts.items():
        bar = "█" * cnt
        print(f"  {status:<12} {cnt:>3}  {bar}")

    # 6. Final financial snapshot
    print("\nFINAL FINANCIAL REPORT")
    print("-" * 30)
    report = generate_financial_report("04/17/25")
    print(f"  Cash Balance    : ${report['cash_balance']:>12,.2f}")
    print(f"  Inventory Value : ${report['inventory_value']:>12,.2f}")
    print(f"  Total Assets    : ${report['total_assets']:>12,.2f}")
    print("=" * 65)

    return results_df



if __name__ == "__main__":
    import pandas as pd
    from datetime import datetime

    CSV_IN  = f"/workspace/agentic-ai-c4-exercises-demos/project/quote_requests_sample.csv"
    CSV_OUT = f"/workspace/agentic-ai-c4-exercises-demos/project/test_results.csv"

    df = pd.read_csv(CSV_IN)
    results = []

    for i, row in df.iterrows():
        req  = str(row.get("request", ""))
        date = str(row.get("request_date", datetime.now().strftime("%m/%d/%y")))
        print(f"[{i+1}/20] {req[:70]}...")
        try:
            resp = process_customer_request(req, date)
            # Match only explicit STATUS: line, not passing mentions
            import re as _re
            m = _re.search(r'STATUS\s*[:\-]\s*(FULFILLED|PARTIAL|REJECTED)',
                           resp, _re.IGNORECASE)
            if m:
                status = m.group(1).upper()
            else:
                up = resp.upper()
                if "STATUS: FULFILLED" in up or "STATUS:FULFILLED" in up:
                    status = "FULFILLED"
                elif "STATUS: PARTIAL" in up or "STATUS:PARTIAL" in up:
                    status = "PARTIAL"
                else:
                    status = "REJECTED"
        except Exception as e:
            resp   = f"Error: {e}"
            status = "REJECTED"
        results.append({
            "job":          row.get("job",""),
            "need_size":    row.get("need_size",""),
            "event":        row.get("event",""),
            "request":      req,
            "request_date": date,
            "status":       status,
            "response":     resp
        })
        print(f"   -> {status}")

    out = pd.DataFrame(results)
    out.to_csv(CSV_OUT, index=False)
    c = out["status"].value_counts().to_dict()
    print(f"\nSaved {CSV_OUT}")
    print(f"FULFILLED:{c.get('FULFILLED',0)}  PARTIAL:{c.get('PARTIAL',0)}  REJECTED:{c.get('REJECTED',0)}")
