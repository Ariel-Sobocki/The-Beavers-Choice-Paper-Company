import pandas as pd
import numpy as np
import os
import re
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine
from smolagents import LogLevel, OpenAIServerModel, ToolCallingAgent, tool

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

# ---------------------------------------------------------------------------
# MULTI-AGENT SYSTEM
#
# Customer -> orchestrator -> inventory agent -> quoting agent -> sales agent
#
# The LLM understands the request and writes the message.
# Python checks every tool call, does the calculations and writes the facts.
# ---------------------------------------------------------------------------

# --- Tools of the inventory agent (read only) ---

SHEETS_PER_REAM = 500
# Only products sold by the sheet can be ordered in reams
REAM_CATEGORIES = {"paper", "specialty"}
# The customer receives the goods one day after we have all the units
CUSTOMER_DELIVERY_DAYS = 1

def find_catalog_item(item_name: str) -> Union[Dict, None]:
    """
    Find a product in the catalog by its exact name, ignoring case and extra spaces.

    Partial matches are rejected on purpose: "A3 glossy paper" must not match
    "Glossy paper", because the customer would receive a different product.

    Args:
        item_name (str): The product name to look up.

    Returns:
        Dict or None: The catalog entry (item_name, category, unit_price),
                      or None if the company does not sell that product.
    """
    clean_name = " ".join(item_name.lower().split())
    for item in paper_supplies:
        if item["item_name"].lower() == clean_name:
            return item
    return None


def is_iso_date(date_str: str) -> bool:
    """Return True if the text is a real date written as YYYY-MM-DD."""
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").strftime("%Y-%m-%d") == date_str
    except (ValueError, TypeError):
        return False


def normalize_unit(unit: str) -> Union[str, None]:
    """Return "unit" or "ream", accepting words like "sheets" or "Reams". None if not valid."""
    clean_unit = str(unit).strip().lower().rstrip("s")
    if clean_unit in {"unit", "sheet"}:
        return "unit"
    return "ream" if clean_unit == "ream" else None


def find_sizes(text: str) -> List[str]:
    """Return the A sizes written in a text, for example ["A3"]."""
    return re.findall(r"\bA\d+\b", text.upper())


def find_board_words(text: str) -> List[str]:
    """Return the words for rigid boards in a text, for example ["boards"] or ["cardboard"]."""
    return re.findall(r"\b(?:card)?boards?\b", text.lower())


def find_expected_item(product_text: str) -> Union[str, None]:
    """
    Return the catalog product that the customer names directly, or None if it is not clear.

    The LLM must use it, so the same words always get the same product and the same price.
    """
    text = " ".join(product_text.lower().split())
    # The catalog has no "printer paper", so we always sell our standard A4 paper
    if re.search(r"\b(?:printer|printing) paper\b", text):
        return "A4 paper"
    if re.search(r"(?:^|\bof )a4 paper\b", text):
        return "A4 paper"
    # Without the size, "glossy A4 paper" and "A4 glossy paper" are both "glossy paper"
    text = " ".join(re.sub(r"\ba\d+\b", " ", text).split())
    # The name must end the product: "kraft paper envelopes" is not "Kraft paper"
    names = [
        item["item_name"] for item in paper_supplies
        if re.search(
            rf"\b{re.escape(item['item_name'].lower())}(?=$|\s*[(,;]|\s+(?:in|with)\b)", text
        )
    ]
    return max(names, key=len, default=None)


def find_unconfirmed_claims(text: str, item_name: str) -> List[str]:
    """Return the environmental claims in a text that the catalog name does not confirm."""
    claims = re.findall(
        r"\b(?:biodegradable|compostable|recyclable|recycled|eco-friendly)\b", text.lower()
    )
    return sorted({claim for claim in claims if claim not in item_name.lower()})


@tool
def list_inventory(request_date: str) -> dict:
    """
    List every product in the catalog with its units in stock on a date.
    Use it to find the exact catalog name of each product the customer asks for.
    A product with 0 units is still sold: it can be ordered from the supplier.

    Args:
        request_date: Date of the customer request, as YYYY-MM-DD.

    Returns:
        A dictionary with status "ok", the date and the stock of each product,
        or status "invalid_request" and the reason.
    """
    if not is_iso_date(request_date):
        return {
            "status": "invalid_request",
            "reason": "The request date must be a real date written as YYYY-MM-DD.",
        }

    # get_all_inventory leaves out products without stock, so we start from the catalog
    units_in_stock = get_all_inventory(request_date)
    stock = {
        item["item_name"]: int(units_in_stock.get(item["item_name"], 0))
        for item in paper_supplies
    }
    return {"status": "ok", "request_date": request_date, "stock": stock}


@tool
def check_item_stock(
    customer_words: str, item_name: str, quantity: int, unit: str, request_date: str
) -> dict:
    """
    Check how many units of one catalog product are in stock and how many are missing.
    This tool only reads data: it does not reserve, buy or sell anything.

    Args:
        customer_words: The product as the customer wrote it, with its size and without the
            quantity, for example "A3 glossy paper".
        item_name: Exact product name from the catalog, for example "Glossy paper".
        quantity: Amount requested by the customer, exactly as written in the request.
        unit: "ream" for reams of paper, or "unit" for sheets and any other product.
        request_date: Date of the customer request, as YYYY-MM-DD.

    Returns:
        A dictionary with a status: "in_stock", "needs_reorder", "not_sold" or
        "invalid_request". The first two include the units requested, available and missing.
    """
    item = find_catalog_item(item_name)
    if item is None:
        return {
            "status": "not_sold",
            "item_name": item_name,
            "reason": "We do not sell this product.",
        }

    # A4 is our standard size. Any other size is a different product.
    for size in find_sizes(customer_words):
        if size != "A4" and size not in find_sizes(item["item_name"]):
            return {
                "status": "not_sold",
                "item_name": item["item_name"],
                "reason": f"We do not sell this product in size {size}.",
            }

    # We sell paper. A rigid board is a different product, even in the same size.
    if find_board_words(customer_words) and not find_board_words(item["item_name"]):
        return {
            "status": "not_sold",
            "item_name": item["item_name"],
            "reason": "We do not sell rigid boards, only paper.",
        }

    # Reject bad data here, so that a wrong value never looks like a valid stock answer
    unit = normalize_unit(unit)
    reason = None
    if type(quantity) is not int or quantity <= 0:
        reason = "The quantity must be a whole number greater than zero."
    elif unit is None:
        reason = 'The unit must be "unit" or "ream".'
    elif unit == "ream" and item["category"] not in REAM_CATEGORIES:
        reason = "This product is not sold in reams."
    elif not is_iso_date(request_date):
        reason = "The request date must be a real date written as YYYY-MM-DD."
    if reason:
        return {"status": "invalid_request", "item_name": item["item_name"], "reason": reason}

    units_requested = quantity * SHEETS_PER_REAM if unit == "ream" else quantity
    stock = get_stock_level(item["item_name"], request_date)
    units_available = int(stock["current_stock"].iloc[0])
    units_missing = max(units_requested - units_available, 0)

    return {
        "status": "needs_reorder" if units_missing > 0 else "in_stock",
        "item_name": item["item_name"],
        "units_requested": units_requested,
        "units_available": units_available,
        "units_missing": units_missing,
    }


@tool
def check_supplier_delivery(
    item_name: str, units_missing: int, request_date: str, deadline: str
) -> dict:
    """
    Calculate when the customer would receive one product and whether it meets the deadline.
    This tool only calculates dates: it does not place any supplier order.

    Args:
        item_name: Exact product name from the catalog, for example "A4 paper".
        units_missing: The units_missing value returned by check_item_stock. Use 0 if nothing is missing.
        request_date: Date of the customer request, as YYYY-MM-DD.
        deadline: Date the customer needs the product, as YYYY-MM-DD, or "none" if not stated.

    Returns:
        A dictionary with a status: "on_time", "too_late", "no_deadline", "not_sold" or
        "invalid_request". The first three include the date the customer would receive the product.
    """
    item = find_catalog_item(item_name)
    if item is None:
        return {
            "status": "not_sold",
            "item_name": item_name,
            "reason": "This product is not in the catalog.",
        }

    reason = None
    if type(units_missing) is not int or units_missing < 0:
        reason = "The missing units must be a whole number, zero or greater."
    elif not is_iso_date(request_date):
        reason = "The request date must be a real date written as YYYY-MM-DD."
    elif deadline != "none" and not is_iso_date(deadline):
        reason = 'The deadline must be a real date written as YYYY-MM-DD, or "none".'
    if reason:
        return {"status": "invalid_request", "item_name": item["item_name"], "reason": reason}

    # With nothing to buy, all the units are already here on the request date
    ready_date = request_date
    if units_missing > 0:
        ready_date = get_supplier_delivery_date(request_date, units_missing)

    customer_date = datetime.fromisoformat(ready_date) + timedelta(days=CUSTOMER_DELIVERY_DAYS)
    customer_delivery_date = customer_date.strftime("%Y-%m-%d")

    if deadline == "none":
        status = "no_deadline"
    else:
        # ISO dates can be compared as text
        status = "on_time" if customer_delivery_date <= deadline else "too_late"

    return {
        "status": status,
        "item_name": item["item_name"],
        "units_missing": units_missing,
        "customer_delivery_date": customer_delivery_date,
        "deadline": deadline,
    }


# --- Tools of the quoting agent (read only) ---

DISCOUNT_THRESHOLD = 500.00
DISCOUNT_RATE = 0.10
MAX_SIMILAR_QUOTES = 3
# Search more quotes than we need, because some are discarded
QUOTE_SEARCH_LIMIT = 50
# Dollar amounts and percentages, for example "$1,250.50" or "10%"
PRICE_PATTERN = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%")


@tool
def calculate_quote(items: list[dict]) -> dict:
    """
    Calculate the price of an order at catalog prices, with the bulk discount if it applies.
    Include only the products that can be delivered to the customer.

    Args:
        items: Products to quote. Each one is a dictionary with "item_name" (exact catalog
            name) and "units" (the units_requested value returned by check_item_stock).

    Returns:
        A dictionary with status "ok", the price of each product, the subtotal, the discount
        and the total, or status "invalid_request" and the reason.
    """
    if not isinstance(items, list) or not items:
        return {"status": "invalid_request", "reason": "Send at least one product."}

    # Add up the units per product, in case the request repeats one
    units_by_item = {}
    for line in items:
        if not isinstance(line, dict) or set(line) != {"item_name", "units"}:
            return {
                "status": "invalid_request",
                "reason": 'Each product needs exactly "item_name" and "units".',
            }
        item = find_catalog_item(str(line["item_name"]))
        if item is None:
            return {
                "status": "invalid_request",
                "reason": f"{line['item_name']} is not in the catalog.",
            }
        if type(line["units"]) is not int or line["units"] <= 0:
            return {
                "status": "invalid_request",
                "reason": f"The units of {item['item_name']} must be a whole number greater than zero.",
            }
        name = item["item_name"]
        units_by_item[name] = units_by_item.get(name, 0) + line["units"]

    quote_lines = []
    for name, units in units_by_item.items():
        unit_price = find_catalog_item(name)["unit_price"]
        quote_lines.append({
            "item_name": name,
            "units": units,
            "unit_price": unit_price,
            "line_total": round(units * unit_price, 2),
        })

    # Round before comparing, so that a subtotal of exactly $500 gets the discount
    subtotal = round(sum(line["line_total"] for line in quote_lines), 2)
    discount_rate = DISCOUNT_RATE if subtotal >= DISCOUNT_THRESHOLD else 0.0
    discount_amount = round(subtotal * discount_rate, 2)

    return {
        "status": "ok",
        "items": quote_lines,
        "subtotal": subtotal,
        "discount_percent": round(discount_rate * 100),
        "discount_amount": discount_amount,
        "total": round(subtotal - discount_amount, 2),
    }


@tool
def find_similar_quotes(keywords: list[str]) -> dict:
    """
    Find explanations of past quotes, as a reference for tone and wording only.
    Prices are hidden: the only valid prices are the ones returned by calculate_quote.

    Args:
        keywords: Words that describe the order, most important first, one word each,
            for example ["cardstock", "ceremony"].

    Returns:
        A dictionary with status "ok", the keywords that matched and up to three explanations,
        or status "no_results", or status "invalid_request" and the reason.
    """
    if not isinstance(keywords, list) or not all(isinstance(word, str) for word in keywords):
        return {"status": "invalid_request", "reason": "The keywords must be a list of words."}

    # "%" and "_" are wildcards in the search, and an empty word would match every quote
    search_terms = [re.sub(r"[%_]", "", word).strip() for word in keywords]
    search_terms = [word for word in search_terms if word]
    if not search_terms:
        return {"status": "invalid_request", "reason": "Send at least one keyword."}

    # The search needs every word to match, so drop the last one until something is found
    while search_terms:
        # Failed quotes were saved with a negative total and an error as the explanation
        quotes = [
            quote
            for quote in search_quote_history(search_terms, limit=QUOTE_SEARCH_LIMIT)
            if quote["total_amount"] > 0
        ]
        if quotes:
            return {
                "status": "ok",
                "matched_keywords": search_terms,
                "explanations": [
                    PRICE_PATTERN.sub("[hidden]", quote["quote_explanation"])
                    for quote in quotes[:MAX_SIMILAR_QUOTES]
                ],
            }
        search_terms = search_terms[:-1]

    return {"status": "no_results", "reason": "No past quotes match these keywords."}



# --- Tools of the sales agent (the only one that writes to the database) ---

# Assumption: the starter has no purchase price, so we pay 80% of the catalog price
SUPPLIER_COST_RATE = 0.80


def plan_purchases(quote_lines: List[Dict], request_date: str) -> List[Dict]:
    """
    List the units that must be bought from the supplier to complete an order.

    Args:
        quote_lines (List[Dict]): The "items" returned by calculate_quote.
        request_date (str): Date of the customer request, as YYYY-MM-DD.

    Returns:
        List[Dict]: One entry per product with missing units: item_name, units and cost.
    """
    purchases = []
    for line in quote_lines:
        stock = check_item_stock(
            line["item_name"], line["item_name"], line["units"], "unit", request_date
        )
        if stock["units_missing"] > 0:
            cost = stock["units_missing"] * line["unit_price"] * SUPPLIER_COST_RATE
            purchases.append({
                "item_name": line["item_name"],
                "units": stock["units_missing"],
                "cost": round(cost, 2),
            })
    return purchases


def can_pay(purchases: List[Dict], request_date: str) -> bool:
    """Return True if the cash we have before the sale covers all the purchases."""
    total_cost = round(sum(purchase["cost"] for purchase in purchases), 2)
    return total_cost <= round(get_cash_balance(request_date), 2)


@tool
def check_cash(items: list[dict], request_date: str) -> dict:
    """
    Check if the company has enough cash to buy the missing units of an order.
    It does not return amounts, because they are internal information.

    Args:
        items: Products of the order. Each one is a dictionary with "item_name" and "units",
            the same list sent to calculate_quote.
        request_date: Date of the customer request, as YYYY-MM-DD.

    Returns:
        A dictionary with a status: "enough_cash", "not_enough_cash" or "invalid_request".
    """
    quote = calculate_quote(items)
    if quote["status"] != "ok":
        return quote
    if not is_iso_date(request_date):
        return {
            "status": "invalid_request",
            "reason": "The request date must be a real date written as YYYY-MM-DD.",
        }
    purchases = plan_purchases(quote["items"], request_date)
    return {"status": "enough_cash" if can_pay(purchases, request_date) else "not_enough_cash"}


@tool
def fulfill_order(
    items: list[dict], request_date: str, deadline: str, quoted_total: float
) -> dict:
    """
    Complete an order: buy the missing units from the supplier and record the sale.
    Call it only once per order. It checks stock, dates, price and cash again, and if
    anything fails it saves nothing.

    Args:
        items: Products of the order. Each one is a dictionary with "item_name" and "units",
            the same list sent to calculate_quote.
        request_date: Date of the customer request, as YYYY-MM-DD.
        deadline: Date the customer needs the products, as YYYY-MM-DD, or "none" if not stated.
        quoted_total: The "total" returned by calculate_quote for these items.

    Returns:
        A dictionary with status "fulfilled", the products, delivery dates, total and
        transaction ids, or status "cancelled" and the reason.
    """
    # 1. Check everything before writing. A "cancelled" result means nothing was saved.
    quote = calculate_quote(items)
    if quote["status"] != "ok":
        return {"status": "cancelled", "reason": quote["reason"]}
    if type(quoted_total) not in {int, float} or round(quoted_total, 2) != quote["total"]:
        return {"status": "cancelled", "reason": "The total does not match the quote."}
    if not is_iso_date(request_date):
        return {
            "status": "cancelled",
            "reason": "The request date must be a real date written as YYYY-MM-DD.",
        }

    purchases = plan_purchases(quote["items"], request_date)
    units_to_buy = {purchase["item_name"]: purchase["units"] for purchase in purchases}

    delivery_dates = {}
    for line in quote["items"]:
        name = line["item_name"]
        delivery = check_supplier_delivery(name, units_to_buy.get(name, 0), request_date, deadline)
        if delivery["status"] == "invalid_request":
            return {"status": "cancelled", "reason": delivery["reason"]}
        if delivery["status"] == "too_late":
            return {
                "status": "cancelled",
                "reason": f"{name} cannot arrive by {deadline}. "
                          f"The earliest delivery date is {delivery['customer_delivery_date']}.",
            }
        delivery_dates[name] = delivery["customer_delivery_date"]

    if not can_pay(purchases, request_date):
        # The customer may read this reason, so it does not mention our cash
        return {"status": "cancelled", "reason": "We cannot restock the missing units right now."}

    # 2. Write. Purchases go first, so the stock never goes below zero.
    transaction_ids = []
    for purchase in purchases:
        transaction_ids.append(create_transaction(
            purchase["item_name"], "stock_orders", purchase["units"], purchase["cost"], request_date
        ))

    # The last product takes the rounding difference, so the sales add up to the total
    remaining_total = quote["total"]
    sold_items = []
    for position, line in enumerate(quote["items"], start=1):
        if position == len(quote["items"]):
            sale_price = remaining_total
        else:
            sale_price = round(line["line_total"] * (1 - quote["discount_percent"] / 100), 2)
            remaining_total = round(remaining_total - sale_price, 2)
        transaction_ids.append(create_transaction(
            line["item_name"], "sales", line["units"], sale_price, request_date
        ))
        sold_items.append({
            "item_name": line["item_name"],
            "units": line["units"],
            "customer_delivery_date": delivery_dates[line["item_name"]],
        })

    return {
        "status": "fulfilled",
        "items": sold_items,
        "total": quote["total"],
        "transaction_ids": transaction_ids,
    }


@tool
def company_report(report_date: str) -> dict:
    """
    Get the financial situation of the company. Internal use only: never share it with a customer.

    Args:
        report_date: Date of the report, as YYYY-MM-DD.

    Returns:
        A dictionary with status "ok", cash, inventory value, total assets and best sellers,
        or status "invalid_request" and the reason.
    """
    if not is_iso_date(report_date):
        return {
            "status": "invalid_request",
            "reason": "The report date must be a real date written as YYYY-MM-DD.",
        }

    report = generate_financial_report(report_date)
    return {
        "status": "ok",
        "internal_only": True,
        "report_date": report_date,
        "cash_balance": round(float(report["cash_balance"]), 2),
        "inventory_value": round(float(report["inventory_value"]), 2),
        "total_assets": round(float(report["total_assets"]), 2),
        # The opening balance is stored as a sale without a product, so it is left out
        "best_sellers": [
            product["item_name"]
            for product in report["top_selling_products"]
            if isinstance(product["item_name"], str)
        ],
    }



# --- Agents and orchestration ---

MODEL_ID = "gpt-4o-mini"
API_BASE = "https://openai.vocareum.com/v1"

MONTHS = [
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]
MONTH_PATTERN = "|".join(MONTHS)
DATE_PATTERN = re.compile(
    rf"(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|(?P<month>{MONTH_PATTERN})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<year>\d{{4}}))?",
    re.IGNORECASE,
)
# A number followed by a word starts a new line of the order: "200 sheets of A4 paper".
# "250 gsm" and "100 lb" are paper weights and "$1" is a price, not quantities.
QUANTITY_PATTERN = re.compile(r"(?<![\w.,$])(\d[\d,]*)\s+(?!gsm\b|lbs?\b)([a-z]+)", re.IGNORECASE)
REAM_WORDS = {"ream", "reams"}
PACKAGE_PATTERN = re.compile(r"(packet|pack|box|case|bundle|carton)(e?s)?", re.IGNORECASE)

# The customer message is written by the LLM, so it must not contain facts or internal information.
# The only numbers allowed are paper sizes, such as A4.
FORBIDDEN_IN_MESSAGE = re.compile(
    r"(?<![Aa\d])\d+|[$%\[\]]|\b(cash|profit|margin|database|transaction|agent|tool|error)s?\b", re.IGNORECASE
)
SALE_CLAIM = re.compile(
    r"\b(is|are|been)\s+(now\s+|successfully\s+)?(confirmed|completed|processed|fulfilled|shipped|approved)\b",
    re.IGNORECASE,
)
# If nothing was sold, the message cannot offer a delivery ("cannot be delivered" is fine)
DELIVERY_CLAIM = re.compile(
    r"\b(can|will|able to)\s+(still\s+|only\s+)?(be\s+(delivered|provided|supplied)|deliver|provide|supply)\b"
    r"|\b(is|are)\s+available\b",
    re.IGNORECASE,
)
# Dates are calculated by Python, so the LLM must not compare them
TIME_COMPARISON = re.compile(r"\b(earlier|later|sooner|days?|weeks?|tomorrow)\b", re.IGNORECASE)
FULL_ORDER_CLAIM = re.compile(r"\b(all|every|entire|full)\b", re.IGNORECASE)


def find_dates(text: str, default_year: int) -> List[str]:
    """Return the dates written in a text, as YYYY-MM-DD. Impossible dates are ignored."""
    dates = []
    for match in DATE_PATTERN.finditer(text):
        if match["iso"]:
            date_str = match["iso"]
        else:
            month = MONTHS.index(match["month"].lower()) + 1
            date_str = f"{match['year'] or default_year}-{month:02d}-{int(match['day']):02d}"
        if is_iso_date(date_str):
            dates.append(date_str)
    return dates


def split_order_lines(text: str) -> List[Dict]:
    """
    Split a customer request into lines, one per quantity.

    Python uses them to check that the LLM did not skip a product or change a quantity.

    Args:
        text (str): The customer request.

    Returns:
        List[Dict]: One entry per line: text, quantity and measure (the word after the number).
    """
    # Remove the dates first, so that "April 15, 2025 to" is not read as a quantity
    clean_text = DATE_PATTERN.sub(" ", text)
    matches = list(QUANTITY_PATTERN.finditer(clean_text))
    lines = []
    for position, match in enumerate(matches):
        is_last = position == len(matches) - 1
        end = len(clean_text) if is_last else matches[position + 1].start()
        # A line also ends at a line break or at the end of a sentence
        line_text = re.split(r"\n|\.\s", clean_text[match.start():end])[0]
        lines.append({
            "text": re.sub(r"(?:[\s,;.-]|\b(?:and|by|before|on)\b)+$", "", line_text),
            "quantity": int(match[1].replace(",", "")),
            "measure": match[2].lower(),
        })
    return lines


def get_asked_words(lines: List[Dict]) -> List[str]:
    """
    Return what the customer asked for, to show it next to the catalog name.

    The quantities are included when the units we sell are not the number the customer wrote.
    """
    has_reams = any(line["measure"] in REAM_WORDS for line in lines)
    if len(lines) == 1 and not has_reams:
        return [lines[0]["words"]]
    words = [line["text"].split(" for ")[0] for line in lines]
    if has_reams:
        words.append(f"1 ream = {SHEETS_PER_REAM} sheets")
    return words


def describe_item(item_name: str, customer_words: List[str]) -> str:
    """Return the catalog name and, if they are different, the words used by the customer."""
    different = [words for words in customer_words if words.lower() != item_name.lower()]
    if not different:
        return item_name
    return f"{item_name} (you asked for: {'; '.join(different)})"


class CustomerOrder:
    """
    The real state of one customer request.

    The agents decide what to do, but every fact used in the reply is stored here by Python,
    from the results of the tools.
    """

    def __init__(self, text: str, request_date: str):
        """Read the products and dates of the request. The other fields are filled by the agents."""
        self.text = text
        self.request_date = request_date
        self.lines = split_order_lines(text)
        self.dates = find_dates(text, int(request_date[:4]))
        self.deadline = None
        self.deliverable = []
        self.rejected = []
        self.inventory_done = False
        self.quote = None
        self.sale = None
        self.cancel_reason = None
        for line in self.lines:
            line["words"] = None
            line["result"] = None
            if PACKAGE_PATTERN.fullmatch(line["measure"]):
                line["result"] = {
                    "status": "not_sold",
                    "reason": "We sell by the unit and not by the package. "
                              "Please tell us how many units you need.",
                }

    # --- Checks before a tool runs ---

    def find_call_error(self, tool_name: str, arguments: Dict) -> Union[str, None]:
        """Return why a tool call does not match the customer request, or None if it is correct."""
        for date_name in ("request_date", "report_date"):
            if date_name in arguments and arguments[date_name] != self.request_date:
                return f"The {date_name} must be {self.request_date}."

        if "deadline" in arguments:
            error = self._find_deadline_error(arguments["deadline"])
            if error:
                return error

        if tool_name == "check_item_stock":
            return self._find_stock_call_error(arguments)
        if tool_name in {"calculate_quote", "check_cash", "fulfill_order"}:
            if self._as_units(arguments["items"]) != self._as_units(self.deliverable):
                return f"The items must be exactly these: {self.items_to_sell()}"
        if tool_name == "company_report":
            if not self.sale or not self.quote["discount_percent"]:
                return "The report is only needed after a sale with a discount."
        if tool_name == "fulfill_order":
            if self.sale:
                return "This order is already fulfilled. Do not sell it again."
            if self.quote is None or arguments["quoted_total"] != self.quote["total"]:
                return "The quoted_total must be the total of the quote."
        return None

    def _find_deadline_error(self, deadline: str) -> Union[str, None]:
        """Return why a deadline is not the one the customer wrote, or None if it is correct."""
        if self.deadline and deadline != self.deadline:
            return f"The deadline must be {self.deadline} for every product."
        if self.dates and deadline not in self.dates:
            return f"The deadline must be a date written by the customer: {', '.join(self.dates)}."
        return None

    def _find_stock_call_error(self, arguments: Dict) -> Union[str, None]:
        """Return why a check_item_stock call does not match the request, or None if it is correct."""
        line = self._find_line(arguments["customer_words"], arguments["quantity"])
        if line is None:
            return (
                "The customer_words and the quantity must be copied from the same product of the "
                f"request. These are the products: {[line['text'] for line in self.lines]}"
            )
        if PACKAGE_PATTERN.fullmatch(line["measure"]):
            return "This product is already rejected, because we do not sell by the package."
        if line["result"] and line["result"]["status"] in {"in_stock", "needs_reorder"}:
            return (
                f"This product is already checked as {line['result']['item_name']}. "
                "Continue with the next one."
            )
        expected_unit = "ream" if line["measure"] in REAM_WORDS else "unit"
        if normalize_unit(arguments["unit"]) != expected_unit:
            return f'The unit of this product must be "{expected_unit}".'
        # The tool rejects some sizes and boards, so the LLM cannot leave those words out.
        # The text after "for" is the purpose of the order: "for our board meeting".
        product_text = line["text"].split(" for ")[0]
        expected_item = find_expected_item(product_text)
        if expected_item and find_catalog_item(arguments["item_name"]) != find_catalog_item(expected_item):
            return f'The item_name of this product must be "{expected_item}".'
        key_words = set(find_sizes(product_text) + find_board_words(product_text))
        sent_words = arguments["customer_words"]
        missing_words = key_words - set(find_sizes(sent_words) + find_board_words(sent_words))
        if missing_words:
            return f"The customer_words must include: {', '.join(sorted(missing_words))}."
        return None

    def _find_line(self, words: str, quantity: int) -> Union[Dict, None]:
        """Find the line with that quantity and those words. Prefer one not checked yet."""
        clean_words = " ".join(str(words).lower().split())
        matches = [
            line for line in self.lines
            if line["quantity"] == quantity
            and clean_words
            and clean_words in " ".join(line["text"].lower().split())
        ]
        pending = [line for line in matches if line["result"] is None]
        return (pending or matches or [None])[0]

    @staticmethod
    def _as_units(items: List[Dict]) -> Union[Dict, None]:
        """Turn a list of items into {name: units}, to compare two lists in any order."""
        try:
            units = {}
            for item in items:
                name = find_catalog_item(item["item_name"])["item_name"]
                units[name] = units.get(name, 0) + item["units"]
            return units
        except (TypeError, KeyError, AttributeError):
            return None

    # --- Results of the tools ---

    def record_result(self, tool_name: str, arguments: Dict, result: Dict) -> None:
        """Save the result of a tool that succeeded."""
        if tool_name == "check_item_stock":
            line = self._find_line(arguments["customer_words"], arguments["quantity"])
            line["words"] = arguments["customer_words"]
            line["result"] = result
        elif tool_name == "check_supplier_delivery" and "deadline" in result:
            self.deadline = result["deadline"]
        elif tool_name == "calculate_quote" and result["status"] == "ok":
            self.quote = result
        elif tool_name == "fulfill_order":
            if result["status"] == "fulfilled":
                self.sale = result
                self.cancel_reason = None
            else:
                self.cancel_reason = result["reason"]

    def pending_lines(self) -> List[str]:
        """Return the products that the inventory agent has not checked yet."""
        return [line["text"] for line in self.lines if line["result"] is None]

    def close_inventory(self) -> None:
        """Split the products into deliverable and rejected, using the real stock and dates."""
        if self.deadline is None:
            self.deadline = self.dates[0] if self.dates else "none"

        units_by_item = {}
        lines_by_item = {}
        claims_by_item = {}
        for line in self.lines:
            result = line["result"]
            if result and result["status"] in {"in_stock", "needs_reorder"}:
                name = result["item_name"]
                units_by_item[name] = units_by_item.get(name, 0) + result["units_requested"]
                lines_by_item.setdefault(name, []).append(line)
                claims_by_item.setdefault(name, set()).update(
                    find_unconfirmed_claims(line["text"], name)
                )
            else:
                reason = (
                    result["reason"] if result and result["status"] == "not_sold"
                    else "We could not identify this product. Please send us its name and quantity."
                )
                self.rejected.append({"requested": line["text"], "reason": reason})

        # Two lines can be the same product, so stock and dates are calculated for the sum
        for name, units in units_by_item.items():
            lines = lines_by_item[name]
            stock = check_item_stock(name, name, units, "unit", self.request_date)
            delivery = check_supplier_delivery(
                name, stock["units_missing"], self.request_date, self.deadline
            )
            if delivery["status"] == "too_late":
                self.rejected.append({
                    "requested": f"{units:,} x {describe_item(name, get_asked_words(lines))}",
                    "reason": f"We cannot deliver it by {self.deadline}. The earliest "
                              f"delivery date is {delivery['customer_delivery_date']}.",
                })
            else:
                self.deliverable.append({
                    "item_name": name,
                    "units": units,
                    "customer_words": get_asked_words(lines),
                    "unconfirmed_claims": sorted(claims_by_item[name]),
                    "customer_delivery_date": delivery["customer_delivery_date"],
                })
        self.inventory_done = True

    def items_to_sell(self) -> List[Dict]:
        """Return the deliverable products in the format that the tools need."""
        return [
            {"item_name": item["item_name"], "units": item["units"]} for item in self.deliverable
        ]

    def next_step(self) -> Union[str, None]:
        """Return the tool that the orchestrator must call next, or None if the order is finished."""
        if not self.inventory_done:
            return "ask_inventory_agent"
        if self.deliverable and self.quote is None:
            return "ask_quoting_agent"
        if self.deliverable and self.sale is None and self.cancel_reason is None:
            return "ask_sales_agent"
        return None


class CheckedAgent(ToolCallingAgent):
    """A worker whose tool calls are checked against the customer order before they run."""

    order = None

    def execute_tool_call(self, tool_name: str, arguments: Dict) -> Union[Dict, str]:
        """Run a tool only if its arguments match the order, and save its result."""
        if tool_name == "final_answer" or not isinstance(arguments, dict):
            return super().execute_tool_call(tool_name, arguments)
        try:
            error = self.order.find_call_error(tool_name, arguments)
        except KeyError as missing:
            error = f"The argument {missing} is required."
        if error:
            return {"status": "rejected_call", "reason": error}
        result = super().execute_tool_call(tool_name, arguments)
        self.order.record_result(tool_name, arguments, result)
        return result


INVENTORY_INSTRUCTIONS = """
You are the inventory agent of a paper company. You check products, you never sell them.
1. Call list_inventory once to see the exact catalog names.
2. For EVERY product of the request call check_item_stock. Copy customer_words and quantity from
   the request. Never convert reams into sheets: use unit "ream".
3. For every product with status "in_stock" or "needs_reorder" call check_supplier_delivery.
How to choose item_name:
- Choose the catalog product that is the same thing. Colors, "high-quality" and the A4 size do not
  matter: "A4 glossy paper" is "Glossy paper", any "printer paper" is "A4 paper".
- Choose the most specific name: "construction paper" is "Construction paper", not "Colored paper".
- Never choose a different kind of product. Balloons, tickets, cardboard and rigid boards are not
  paper. If no catalog product is the same thing, use the customer's own words as item_name, so
  that the tool answers "not_sold".
When all the products are checked, call final_answer exactly once with a short summary.
"""

QUOTING_INSTRUCTIONS = """
You are the quoting agent of a paper company. You calculate prices, you never sell.
1. Call find_similar_quotes once, with one or two words about the products.
2. Call calculate_quote once with exactly the items you receive.
3. Call final_answer exactly once with one or two friendly sentences for the customer that explain
   the price. Say that it uses our standard catalog prices, and mention the bulk discount only if
   discount_percent is greater than zero. Do not write any number, price, percentage or date.
"""

SALES_INSTRUCTIONS = """
You are the sales agent of a paper company. You are the only one who records sales.
1. Call check_cash with the items you receive.
2. If the status is "enough_cash", call fulfill_order exactly once. If the status is
   "not_enough_cash", call it too: it will cancel the order and give the reason for the customer.
3. If the order was fulfilled and had a discount, call company_report as an internal check.
4. Call final_answer exactly once with "fulfilled" or "cancelled". Never include cash, stock value
   or any other amount.
"""

ORCHESTRATOR_INSTRUCTIONS = """
You are the orchestrator of a paper company. You delegate the work and write to the customer.
1. Call ask_inventory_agent.
2. If there are deliverable items, call ask_quoting_agent. If there are none, go to step 4.
3. Call ask_sales_agent. The customer has already asked to buy, so do not ask for confirmation.
Call only one of these tools in each turn, and read its result before the next one.
4. Call final_answer exactly once with the message for the customer: a greeting and two or three
   friendly sentences in English. Explain the result using what the tools returned: what was sold,
   why something could not be sold, and the discount if there is one.
Do not write any number (except a paper size, such as A4), price, percentage or date, and do not sign the message: the list of
products, prices, dates and reasons is added below your message automatically.
Do not say how soon or how late a product can arrive, only if it can meet the requested date.
Never say that the order is confirmed if the sale status is not "fulfilled".
"""


class PaperCompanySystem:
    """Multi-agent system: one orchestrator that delegates to inventory, quoting and sales."""

    def __init__(self, verbose: bool = False):
        """Create the four agents. Use verbose=True to see every step in the terminal."""
        self.verbosity = LogLevel.INFO if verbose else LogLevel.OFF
        self.model = self._create_model()
        self.order = None
        self.inventory_agent = self._create_worker(
            "inventory_agent", "Checks stock and delivery dates.", INVENTORY_INSTRUCTIONS,
            [list_inventory, check_item_stock, check_supplier_delivery], max_steps=10,
        )
        self.quoting_agent = self._create_worker(
            "quoting_agent", "Calculates prices and discounts.", QUOTING_INSTRUCTIONS,
            [find_similar_quotes, calculate_quote], max_steps=6,
        )
        self.sales_agent = self._create_worker(
            "sales_agent", "Records purchases and sales.", SALES_INSTRUCTIONS,
            [check_cash, fulfill_order, company_report], max_steps=6,
        )
        self.orchestrator = ToolCallingAgent(
            tools=self._create_delegation_tools(),
            model=self.model,
            name="orchestrator",
            instructions=ORCHESTRATOR_INSTRUCTIONS,
            max_steps=8,
            max_tool_threads=1,
            verbosity_level=self.verbosity,
            final_answer_checks=[self._check_final_message],
        )

    @staticmethod
    def _create_model() -> OpenAIServerModel:
        """Create the LLM client with the key of the .env file."""
        dotenv.load_dotenv()
        api_key = os.getenv("UDACITY_OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("UDACITY_OPENAI_API_KEY is missing. Add it to the .env file.")
        return OpenAIServerModel(
            model_id=MODEL_ID, api_base=API_BASE, api_key=api_key, temperature=0
        )

    def _create_worker(
        self, name: str, description: str, instructions: str, tools: List, max_steps: int
    ) -> CheckedAgent:
        """Create a worker agent with its own instructions and tools."""
        # One thread: parallel calls would change the same order at the same time
        return CheckedAgent(
            tools=tools,
            model=self.model,
            name=name,
            description=description,
            instructions=instructions,
            max_steps=max_steps,
            max_tool_threads=1,
            verbosity_level=self.verbosity,
        )

    # --- Delegation ---

    def _create_delegation_tools(self) -> List:
        """
        Create the tools that the orchestrator uses to delegate.

        They have no arguments on purpose: Python passes the order to each worker, so the
        orchestrator cannot change a product, a quantity or a price on the way.
        """

        @tool
        def ask_inventory_agent() -> dict:
            """Ask the inventory agent which products of this request can be delivered on time."""
            return self._run_inventory()

        @tool
        def ask_quoting_agent() -> dict:
            """Ask the quoting agent for the price of the deliverable products."""
            return self._run_quoting()

        @tool
        def ask_sales_agent() -> dict:
            """Ask the sales agent to complete the quoted order."""
            return self._run_sales()

        return [ask_inventory_agent, ask_quoting_agent, ask_sales_agent]

    def _run_inventory(self) -> Dict:
        """Run the inventory agent and return the deliverable and the rejected products."""
        order = self.order
        if not order.inventory_done:
            task = f"Request date: {order.request_date}\nCustomer request:\n{order.text}"
            self.inventory_agent.run(task)
            if order.pending_lines():
                # The LLM skipped a product: ask once more, only for what is missing
                self.inventory_agent.run(
                    f"{task}\n\nCheck only these products, they are still pending: "
                    f"{order.pending_lines()}"
                )
            order.close_inventory()
        return {"deliverable": order.deliverable, "rejected": order.rejected}

    def _run_quoting(self) -> Dict:
        """Run the quoting agent for the deliverable products."""
        order = self.order
        if order.next_step() != "ask_quoting_agent":
            return {"status": "not_needed", "next_step": order.next_step() or "final_answer"}
        # It does not get the full request, so that it cannot quote a rejected product
        explanation = self.quoting_agent.run(f"Items to quote: {order.items_to_sell()}")
        if order.quote is None:
            return {"status": "failed", "reason": "There is no quote yet. Try once more."}
        return {
            "status": "ok",
            "has_discount": order.quote["discount_percent"] > 0,
            "explanation": str(explanation),
        }

    def _run_sales(self) -> Dict:
        """Run the sales agent and return only the status of the sale."""
        order = self.order
        if order.next_step() != "ask_sales_agent":
            return {"status": "not_needed", "next_step": order.next_step() or "final_answer"}
        # The answer of the sales agent is not used, because it has seen internal information
        self.sales_agent.run(
            f"Items: {order.items_to_sell()}\nRequest date: {order.request_date}\n"
            f"Deadline: {order.deadline}\nQuoted total: {order.quote['total']}\n"
            f"Discount percent: {order.quote['discount_percent']}"
        )
        if order.sale:
            return {"status": "fulfilled"}
        if order.cancel_reason:
            return {"status": "cancelled", "reason": order.cancel_reason}
        return {"status": "failed", "reason": "The sale was not recorded. Try once more."}

    # --- Customer reply ---

    def _find_message_problem(self, message: str) -> Union[str, None]:
        """Return why the LLM message cannot be sent to the customer, or None if it is fine."""
        order = self.order
        if not isinstance(message, str) or not message.strip():
            return "The message is empty."
        forbidden = FORBIDDEN_IN_MESSAGE.search(message)
        if forbidden:
            return f'Remove "{forbidden[0]}": no numbers, placeholders or internal information.'
        comparison = TIME_COMPARISON.search(message)
        if comparison:
            return f'Remove "{comparison[0]}": do not compare dates, they are added automatically.'
        for item in order.deliverable:
            for claim in item["unconfirmed_claims"]:
                if claim in message.lower():
                    return f'Do not say "{claim}": our catalog does not confirm it.'
        if not order.sale and SALE_CLAIM.search(message):
            return "The sale was not completed, so do not say that it was."
        delivery_claim = None if order.sale else DELIVERY_CLAIM.search(message)
        if delivery_claim:
            return (
                f'Remove "{delivery_claim[0]}": nothing was sold. Say only which products '
                "we cannot deliver by the requested date or do not sell."
            )
        if order.rejected and FULL_ORDER_CLAIM.search(message):
            return 'Some products were rejected, so do not say "all", "every", "entire" or "full".'
        return None

    def _check_final_message(self, message: str, memory, agent=None) -> bool:
        """Accept the final answer only when the order is finished and the message is correct."""
        next_step = self.order.next_step()
        if next_step:
            raise ValueError(f"The order is not finished. Call {next_step} first.")
        problem = self._find_message_problem(message)
        if problem:
            raise ValueError(problem)
        return True

    def _default_message(self) -> str:
        """Return a fixed message, used when the LLM one is missing or not valid."""
        if self.order.sale:
            return "Hello, and thank you for your order. Here are the details."
        return "Hello, and thank you for contacting us. We are sorry, we could not complete this order."

    def _build_reply(self, message: str) -> str:
        """Join the LLM message with the real result of the order."""
        order = self.order
        parts = [message.strip()]

        if order.sale:
            delivery_dates = {
                item["item_name"]: item["customer_delivery_date"] for item in order.sale["items"]
            }
            customer_words = {
                item["item_name"]: item["customer_words"] for item in order.deliverable
            }
            unconfirmed_claims = {
                item["item_name"]: item["unconfirmed_claims"] for item in order.deliverable
            }
            parts.append("ORDER CONFIRMED")
            for line in order.quote["items"]:
                name = describe_item(line["item_name"], customer_words[line["item_name"]])
                parts.append(
                    f"- {line['units']:,} x {name} at ${line['unit_price']:.2f} each: "
                    f"${line['line_total']:,.2f}. Delivery: {delivery_dates[line['item_name']]}."
                )
                claims = unconfirmed_claims[line["item_name"]]
                if claims:
                    parts.append(
                        f"  Please note: our catalog does not confirm that this product is "
                        f"{' or '.join(claims)}."
                    )
            parts.append(f"Subtotal: ${order.quote['subtotal']:,.2f}")
            if order.quote["discount_percent"]:
                parts.append(
                    f"Bulk discount: {order.quote['discount_percent']}% "
                    f"(-${order.quote['discount_amount']:,.2f}), because the order reaches "
                    f"${DISCOUNT_THRESHOLD:,.0f}."
                )
            parts.append(f"Total: ${order.sale['total']:,.2f}")
        else:
            parts.append("ORDER NOT COMPLETED: nothing was sold or charged.")
            if order.cancel_reason:
                parts.append(f"Reason: {order.cancel_reason}")
            elif order.deliverable or not order.inventory_done:
                parts.append("Reason: we could not process the order. Please contact us again.")

        if order.rejected:
            parts.append("PRODUCTS NOT INCLUDED")
            for item in order.rejected:
                parts.append(f"- {item['requested']}: {item['reason']}")
        return "\n".join(parts)

    def handle_request(self, request_text: str, request_date: str) -> str:
        """
        Process one customer request from start to end.

        Args:
            request_text (str): The message of the customer.
            request_date (str): Date of the request, as YYYY-MM-DD.

        Returns:
            str: The reply for the customer.
        """
        self.order = CustomerOrder(request_text, request_date)
        if not self.order.lines:
            # Without quantities there is nothing to check, and the LLM would invent a reason
            products = ", ".join(item["item_name"] for item in paper_supplies)
            return (
                "Hello, and thank you for contacting us. To prepare your order, please tell us "
                "each product and its quantity in numbers, for example: 200 sheets of A4 paper.\n"
                f"These are our products: {products}."
            )

        for worker in (self.inventory_agent, self.quoting_agent, self.sales_agent):
            worker.order = self.order

        message = None
        try:
            message = self.orchestrator.run(
                f"Request date: {request_date}\nCustomer request:\n{request_text}"
            )
        except Exception as error:
            # The details are for us. The customer gets the real state of the order.
            print(f"Error in the agents: {type(error).__name__}: {error}")

        if self._find_message_problem(message):
            message = self._default_message()
        return self._build_reply(message)




# --- Evaluation ---

def run_test_scenarios():
    """Process every request of quote_requests_sample.csv and save the replies in test_results.csv."""
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    paper_company = PaperCompanySystem()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        response = paper_company.handle_request(row["request"], request_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
