# The Beaver's Choice Paper Company

Multi-agent system for a paper company: it checks inventory, prepares quotes and fulfills orders.
Final project of the Udacity "Multi-Agent Systems" course. The original brief is in [UDACITY_README.md](UDACITY_README.md).

| File | Content |
|---|---|
| [project_starter.py](project_starter.py) | Starter functions and the multi-agent system |
| [workflow_diagram.png](workflow_diagram.png) | Workflow diagram, also included below |
| [test_results.csv](test_results.csv) | Replies to the 20 sample requests |
| This README | Reflection report |

## How to run

Use Python 3.11 or later, and run the script from this folder because it reads the CSV files with relative paths.

```bash
pip install -r requirements.txt
python project_starter.py
```

The script creates `munder_difflin.db`, goes through the 20 sample requests and writes `test_results.csv`. It takes about 12 minutes. It needs a `.env` file in this folder or in a parent folder, with the key `UDACITY_OPENAI_API_KEY`. The `.env` file must never be uploaded.

Changes made to the starter so that it runs:

- `init_database()` was called without its required `db_engine` argument.
- `response` was used without being defined. It is now the reply of the multi-agent system.
- `requirements.txt` has the versions I tested on Python 3.14, adds `numpy` and `smolagents`, and drops `typing`, which is part of Python.

---

# Reflection report

## 1. Architecture

I chose `smolagents` and four agents: one orchestrator and three workers. All of them use the model `gpt-4o-mini`, through the OpenAI-compatible API of Vocareum that the course provides.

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

    O -->|customer request and date| I[Inventory agent]
    I -->|deliverable items, delivery dates,<br/>rejected items with reasons| O
    O -->|deliverable items only| Q[Quoting agent]
    Q -->|prices, discount, total| O
    O -->|items, dates and quoted total| S[Sales agent]
    S -->|fulfilled or cancellation reason| O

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

### How a request moves through the system

1. The **orchestrator** receives the request and calls the inventory agent.
2. The **inventory agent** finds the catalog product for each item, checks the stock and checks if the missing units can arrive on time. It returns two lists: what we can deliver, and what we cannot with the reason.
3. If something can be delivered, the **quoting agent** calculates the price. If not, the orchestrator goes to the last step.
4. The **sales agent** checks the cash, buys the missing units and records the sale.
5. The **orchestrator** writes the message for the customer, and Python adds the products, prices, dates and reasons.

The orchestrator decides which agent to call, but its tools have no arguments. Python passes the order to each worker, so no product, quantity or price can change on the way.

I divided the work this way because each step needs different information and has a different risk. Only one worker can write to the database, and it only runs after the other two have finished.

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
12. **The same words always get the same product.** When the customer writes a catalog name, Python requires that product. "Printer paper" and "printing paper" are always sold as "A4 paper". Before this rule, the LLM sold them at two different prices.
13. **Four agents are enough.** The limit is five, and a fifth would not have a clear responsibility of its own.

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

I ran the 20 requests of `quote_requests_sample.csv`. The replies are in [test_results.csv](test_results.csv).

| Result | Requests |
|---|---|
| Fulfilled completely | 6 (1, 4, 5, 6, 10, 12) |
| Fulfilled in part, with the reason for the rest | 9 (2, 3, 7, 8, 11, 14, 17, 19, 20) |
| Not fulfilled, with the reason | 5 (9, 13, 15, 16, 18) |
| With the 10% discount | 3 (3, 8, 20) |

| | Start | End | Change |
|---|---|---|---|
| Cash | $45,059.70 | $47,743.80 | +$2,684.10 |
| Inventory | $4,940.30 | $3,911.05 | -$1,029.25 |
| **Total** | **$50,000.00** | **$51,654.85** | **+$1,654.85** |

The 15 fulfilled requests changed the cash balance. The customers asked for 60 products: 31 were sold and 29 were rejected. Of those 29, 15 could not arrive on time and 14 are products, sizes or packages that we do not sell.

### Tests of the Python checks

Before the full evaluation, the Python checks were tested separately with 28 cases that do not call the LLM. All of them pass with the final code. They cover:

- **Wrong tool calls:** a changed quantity, date or deadline, reams counted as sheets, and a product the customer did not ask for.
- **Sales:** no sale without a quote or with a wrong total, and no second sale of the same order.
- **Messages:** text with prices, cash, or a sale that did not happen is blocked.
- **Failures:** if the API fails, nothing is sold and the customer does not see the technical error.

The test scripts were temporary and are not in this repository.

### Strengths

- **The LLM understands and Python decides.** This is the main strength. The LLM knows that "A4 glossy paper" is our "Glossy paper", but prices, dates and sales are calculated and checked by Python. I ran the 20 requests three times: the messages changed, but the sold units, the totals and the cash were the same.
- **The records agree with the replies.** The sales in the database add up to $15,811.50, the same as the totals given to the customers. The stock never went below zero.
- **Partial orders are not lost.** In request 17 only the paper plates could arrive on time. We sold them and explained the other four products.
- **Every rejection has a reason**, and when the problem is the date, the reply gives the earliest possible one.
- **The replies do not show internal information.** I checked that they do not mention cash, margins or supplier costs.

### Weaknesses

- **The system does not offer alternatives.** This is the main weakness. If a product cannot arrive on time, the customer gets a date, but not a similar product or a smaller quantity. In request 18, 1,000 sheets of A4 paper were rejected without offering anything else.
- **Stock is only bought when a customer asks for it.** Requests 1 and 4 used up the cardstock. Three days later, request 13 needed 200 sheets in two days and we lost the sale.
- **One order hides the rest.** Request 3 is 74% of the sales ($11,700), because it includes 500 reams. Without it, the result would look much smaller.
- **The rules were adjusted with these same 20 requests.** Requests written in another way, for example with quantities in words, may work worse. I would need new requests to measure it.
- **The messages of the LLM need control.** It often writes numbers or dates when it must not, and has to correct itself. This makes each request slower, about 30 seconds.

### What I learned from reading the replies

The totals were correct from the first run, but reading the 20 replies showed problems that the numbers did not:

- In request 14 the LLM changed "poster paper" to "Colored paper".
- In request 18 the message said that a product could be delivered when nothing had been sold.
- In request 3 the customer saw 260,000 sheets without knowing where the number came from.

I corrected them with rules in Python, because asking the LLM in the instructions was not enough.

## 4. Suggested improvements

1. **Automatic restocking.** The `inventory` table already has a `min_stock_level` for each product, but the system does not use it. After each sale, the sales agent could buy more units when the stock goes below that level. If we had ordered 200 sheets of cardstock when it ran out on April 5, they would have arrived on April 9, in time for request 13. The cost is that more cash stays in the warehouse.
2. **Discount coupon for items that cannot arrive on time.** It would give the customer a reason to come back. It needs customer identification and a table of issued coupons with an expiry date, which the current database does not have.
3. **Offer alternatives.** Before rejecting a product, the inventory agent could suggest a similar one in stock or the quantity that can arrive on time. The customer would have to accept it, so the system would need a conversation with more than one message.

---

# Rubric status

I checked each item against the code and the results.

**A. Workflow diagram**
- [x] All agents (four of a maximum of five), with responsibilities that do not overlap
- [x] Every tool with its purpose, helper function, inputs and outputs

**B. Implementation**
- [x] The code matches the diagram
- [x] Orchestrator plus inventory, quoting and sales workers
- [x] Built with `smolagents`
- [x] All seven helper functions used in tools

**C. Evaluation and reflection**
- [x] The 20 sample requests evaluated in `test_results.csv`
- [x] At least three requests change the cash balance (15)
- [x] At least three quotes fulfilled (15, of which 6 are complete)
- [x] At least one request not fulfilled, with the reason (5)
- [x] Report: architecture and decisions
- [x] Report: analysis of results and strengths
- [x] Report: at least two improvements (3)

**D. Good practices**
- [x] Customer answers are complete and justified
- [x] Customer answers have no internal or personal information
- [x] Code is readable, commented and modular
