# The Beaver's Choice Paper Company

Multi-agent system for a paper company: it checks inventory, prepares quotes and fulfills orders.
Final project of the Udacity "Multi-Agent Systems" course. The original brief is in [UDACITY_README.md](UDACITY_README.md).

**Status: in progress.** The environment works and the design is a draft. The agents are not implemented yet, so there are no evaluation results.

## How to run

Use Python 3.11 or later, and run the script from this folder because it reads the CSV files with relative paths.

```bash
pip install -r requirements.txt
python project_starter.py
```

The script creates `munder_difflin.db`, goes through the 20 sample requests and writes `test_results.csv`. For now every response is a placeholder.

Changes made to the starter so that it runs:

- `init_database()` was called without its required `db_engine` argument.
- `response` was used without being defined. It now has a temporary placeholder.
- `requirements.txt` has the versions I tested on Python 3.14, adds `numpy` and `smolagents`, and drops `typing`, which is part of Python.

---

# Reflection report

## 1. Architecture (draft)

I chose `smolagents` and four agents: one orchestrator and three workers.

| Agent | Responsibility | What it does not do |
|---|---|---|
| Orchestrator | Reads the request, delegates to the workers and answers the customer | Calculate prices or touch the database |
| Inventory | Matches the request to catalog items, checks stock and supplier dates, and says what must be reordered | Buy or sell |
| Quoting | Looks up past quotes and calculates the price and discount | Check stock or confirm orders |
| Sales | Checks cash and records supplier purchases and customer sales | Decide prices |

```mermaid
flowchart TD
    C([Customer]) -->|request and date| O[Orchestrator agent]
    O -->|final answer with reasons| C

    O -->|requested items and deadline| I[Inventory agent]
    I -->|available items, missing units, delivery dates| O
    O -->|items that can be delivered| Q[Quoting agent]
    Q -->|prices, discount, total| O
    O -->|accepted quote and units to buy| S[Sales agent]
    S -->|confirmation or rejection reason| O

    I <-->|date / stock of all items| I1["list_inventory<br/>Purpose: see what is in stock<br/>Helper: get_all_inventory"]
    I <-->|item, date / units| I2["check_item_stock<br/>Purpose: units available and missing<br/>Helper: get_stock_level"]
    I <-->|units, date / arrival date| I3["check_supplier_delivery<br/>Purpose: can a reorder arrive on time<br/>Helper: get_supplier_delivery_date"]

    Q <-->|keywords / past quotes| Q1["find_similar_quotes<br/>Purpose: context from past quotes<br/>Helper: search_quote_history"]
    Q <-->|items, units / total| Q2["calculate_quote<br/>Purpose: price and bulk discount<br/>Helper: none, uses the catalog"]

    S <-->|date / cash| S1["check_cash<br/>Purpose: can we pay the supplier<br/>Helper: get_cash_balance"]
    S <-->|quote / transaction ids| S2["fulfill_order<br/>Purpose: record purchases and sales<br/>Helpers: create_transaction, get_stock_level"]
    S <-->|date / report| S3["company_report<br/>Purpose: internal check after large orders<br/>Helper: generate_financial_report"]

    S2 -->|only writer| DB[(SQLite database)]
```

### Decisions

1. **Only the Sales agent writes to the database.** It is simpler, and two agents cannot make conflicting changes.
2. **If stock is short, we buy the missing units.** We check when the supplier can deliver and then arrange the delivery to the customer.
3. **We only sell what is in our catalog.** If a request includes a product we do not sell, we tell the customer and continue with the rest.
4. **There is a 10% discount for large-volume purchases only.**
5. **Four agents are enough.** The limit is five, and a fifth would not have a clear responsibility of its own.

### Still to decide

- The quantity that counts as large volume.
- What to do when the supplier would deliver after the customer's deadline.
- The purchase cost. The starter uses one `unit_price` both for the initial stock purchase and as the catalog price, so a discount on reordered units would be a loss.
- The date recorded for each purchase and sale.

## 2. Starter helper functions

| Function | What it does | What to watch for |
|---|---|---|
| `create_transaction` | Saves a purchase (`stock_orders`) or a sale (`sales`) and returns its id | It does not check stock, cash or the item name. `price` is the total, not the unit price |
| `get_all_inventory` | Returns the items with positive stock on a date | Items without stock are left out |
| `get_stock_level` | Returns the stock of one item on a date | An unknown name returns 0 instead of an error |
| `get_supplier_delivery_date` | Estimates arrival: same day up to 10 units, 1 day up to 100, 4 days up to 1,000, 7 days above that | With an invalid date it uses today's date |
| `get_cash_balance` | Returns sales minus purchases up to a date | If there is an error it returns 0.0 |
| `generate_financial_report` | Returns cash, inventory value and best sellers | It only values the 18 items stocked at the start. It is internal and must not reach the customer |
| `search_quote_history` | Finds past quotes by keyword | Every keyword must match, so many keywords can return nothing |

## 3. Evaluation results

_Pending. To be written from the real `test_results.csv`._

## 4. Suggested improvements

_Pending. To be based on the problems found in the evaluation._

---

# Rubric status

An item is ticked only when it is finished and checked.

**A. Workflow diagram**
- [ ] All agents, with responsibilities that do not overlap (draft above)
- [ ] Every tool with its purpose, helper function, inputs and outputs (draft above)

**B. Implementation**
- [ ] The code matches the diagram
- [ ] Orchestrator plus inventory, quoting and sales workers
- [ ] Built with `smolagents`
- [ ] All seven helper functions used in tools

**C. Evaluation and reflection**
- [ ] The 20 sample requests evaluated in `test_results.csv`
- [ ] At least three requests change the cash balance
- [ ] At least three quotes fulfilled
- [ ] At least one request not fulfilled, with the reason
- [ ] Report: architecture and decisions (draft above)
- [ ] Report: analysis of results and strengths
- [ ] Report: at least two improvements

**D. Good practices**
- [ ] Customer answers are complete and justified
- [ ] Customer answers have no internal or personal information
- [ ] Code is readable, commented and modular
