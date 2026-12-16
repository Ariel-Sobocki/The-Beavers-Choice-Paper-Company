# The Beaver's Choice Paper Company

Multi-agent system for a paper company: it checks inventory, prepares quotes and fulfills orders.
Final project of the Udacity "Multi-Agent Systems" course. The original brief is in [UDACITY_README.md](UDACITY_README.md).

**Status: in progress.** The tools, the workers and the orchestrator are written. The 20 sample requests were evaluated and the results are in [test_results.csv](test_results.csv). The analysis of the results is pending.

## How to run

Use Python 3.11 or later, and run the script from this folder because it reads the CSV files with relative paths.

```bash
pip install -r requirements.txt
python project_starter.py
```

The script creates `munder_difflin.db`, goes through the 20 sample requests and writes `test_results.csv`. It needs a `.env` file in this folder or in a parent folder, with the key `UDACITY_OPENAI_API_KEY`. The `.env` file must never be uploaded.

Changes made to the starter so that it runs:

- `init_database()` was called without its required `db_engine` argument.
- `response` was used without being defined. It is now the reply of the multi-agent system.
- `requirements.txt` has the versions I tested on Python 3.14, adds `numpy` and `smolagents`, and drops `typing`, which is part of Python.

---

# Reflection report

## 1. Architecture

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

    O -->|requested items, request date, deadline| I[Inventory agent]
    I -->|deliverable items, units to buy, delivery dates,<br/>rejected items with reasons| O
    O -->|deliverable items only| Q[Quoting agent]
    Q -->|prices, discount, total| O
    O -->|accepted quote and units to buy| S[Sales agent]
    S -->|confirmation or rejection reason| O

    I <-->|date / stock of all items| I1["list_inventory<br/>Purpose: see what is in stock<br/>Helper: get_all_inventory"]
    I <-->|customer words, item, quantity, date /<br/>units available and missing| I2["check_item_stock<br/>Purpose: units available and missing<br/>Helper: get_stock_level"]
    I <-->|missing units, request date, deadline /<br/>customer delivery date, on time or not| I3["check_supplier_delivery<br/>Purpose: can a reorder arrive on time<br/>Helper: get_supplier_delivery_date"]

    Q <-->|keywords / past quotes| Q1["find_similar_quotes<br/>Purpose: context from past quotes<br/>Helper: search_quote_history"]
    Q <-->|items, units / total| Q2["calculate_quote<br/>Purpose: catalog price, 10% off from $500<br/>Helper: none, uses the catalog"]

    S <-->|items, units, date /<br/>enough cash or not| S1["check_cash<br/>Purpose: can we pay the supplier<br/>Helpers: get_cash_balance, get_stock_level"]
    S <-->|items, units, dates, quoted total /<br/>transaction ids or cancellation reason| S2["fulfill_order<br/>Purpose: check everything again, then<br/>record purchases and sales<br/>Helpers: create_transaction, get_stock_level,<br/>get_supplier_delivery_date, get_cash_balance"]
    S <-->|date / report| S3["company_report<br/>Purpose: internal check after large orders<br/>Helper: generate_financial_report"]

    S2 -->|only writer| DB[(SQLite database)]
```

### Decisions

1. **Only the Sales agent writes to the database.** It is simpler, and two agents cannot make conflicting changes.
2. **If stock is short, we buy the missing units.** We check when the supplier can deliver and then arrange the delivery to the customer.
3. **We only sell what is in our catalog.** If a request includes a product we do not sell, we tell the customer and continue with the rest.
4. **Sales of $500 or more get a 10% discount.** I use the amount and not the number of units because 1,000 sheets of A4 paper cost $50, while 1,000 large posters cost $1,000. The total counts only the items we will really deliver, at catalog price. Past quotes only help to word the explanation and never change the price, because their totals were rounded by hand and some are not reliable.
5. **An item that cannot arrive on time is not sold.** We do not buy it either. The customer gets the reason and the earliest possible date, and we continue with the other items.
6. **The customer receives each item the day after we have all its units.** That is the day after the request if it is in stock, or the day after the supplier delivers if we have to buy. This date is the one compared with the customer's deadline.
7. **Purchases and sales are recorded on the request date.** Stock is calculated from the transactions up to a given date, so a sale recorded on a later delivery date would leave those units visible and we could promise them twice. We buy exactly the missing units, so the stock ends at zero and never goes negative. The delivery date is calculated separately and given to the customer.
8. **An order is saved complete or not at all.** Before writing, `fulfill_order` calculates stock, dates, price and cash again. If anything changed, it cancels the sale and gives the reason, because the quoted total would no longer be valid.
9. **Supplier purchases are paid with the cash we have before the sale.** We do not count the money the customer is going to pay.
10. **The LLM understands and Python decides.** The agents match the customer's words to the catalog, choose the steps and write the message. Python checks every tool call against the request before it runs: quantities, sizes, dates, items and total. It also blocks a second sale of the same order.
11. **The facts of the reply are written by Python.** Products, prices, dates and rejections come from the real result of the tools. The message of the LLM is replaced by a fixed one if it has numbers, internal information or claims a sale that did not happen.
12. **Four agents are enough.** The limit is five, and a fifth would not have a clear responsibility of its own.

### Assumptions and limits

- **The supplier charges 80% of the catalog price.** This is my assumption, because the starter has no purchase price. On reordered units we keep 20% of the catalog price, or 10% when the discount applies.
- **The initial stock leaves no profit.** The starter records it as bought at 100% of the catalog price, so selling it at a discount is a small loss.
- **A4 is our standard size.** The catalog does not give the size of most papers, so we accept A4 and reject other A sizes, such as A3 or A5.
- **Rigid boards are not paper.** Poster boards and cardboard are rejected, because the catalog has no boards.
- **We do not promise what the catalog does not say.** If a customer asks for "biodegradable" plates, we sell "Paper plates" and the reply says that the catalog does not confirm it.
- **Quantities must be written in numbers.** A product without one is not processed, and the customer is asked for it.
- **The sale is not atomic.** `create_transaction` saves each movement separately, so a database failure in the middle of an order could leave it incomplete.
- **There are no shipping costs** in the starter, so they are not included.
- **Cash moves on the request date**, even if the delivery is later.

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

_Pending. The analysis will be written from [test_results.csv](test_results.csv)._

## 4. Suggested improvements

_In progress. The rest will be based on the problems found in the evaluation._

1. **Discount coupon for items we cannot deliver on time.** It would give the customer a reason to come back. It needs customer identification and a table of issued coupons, which the current database does not have.

---

# Rubric status

An item is ticked only when it is finished and checked.

**A. Workflow diagram**
- [ ] All agents, with responsibilities that do not overlap (designed, to be checked against the code)
- [ ] Every tool with its purpose, helper function, inputs and outputs (designed, to be checked against the code)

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
- [ ] Report: architecture and decisions (written, to be reviewed at the end)
- [ ] Report: analysis of results and strengths
- [ ] Report: at least two improvements

**D. Good practices**
- [ ] Customer answers are complete and justified
- [ ] Customer answers have no internal or personal information
- [ ] Code is readable, commented and modular
