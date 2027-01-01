# The shopping assistant

## Status

With the live model, the assistant passed 44 of 45 basic conversations. The harder set ran three times, with 57 of
62, 55 of 62 and 51 of 61 passed. The search engine behind it is measured in the [evaluation report](evaluation.md).

## Results

### Basic conversations

Two models drove the same assistant, with the same instructions, search, simulated shopper and judge.

| | GPT-6.2 Sol (in use) | Claude Sonnet 5.6 |
|---|---:|---:|
| Conversations passed | 44 of 45 | 39 of 45 |
| Simulated shoppers who got an exact match | 29 of 30 | 28 of 30 |
| Replies with only supported claims | 37 of 37 | 41 of 41 |
| Invented products or prices | 0 | 0 |
| Cost of the assistant per conversation | $0.016 | $0.039 |

- **The gap is mostly about following the format.** Three of the six failures of Sonnet only broke the limit of three
  products: twice by naming another size of a product, once by adding a fourth product. A fourth failure broke the limit
  and also warned the shopper about an instruction planted in a listing, which the test does not allow. Both models
  failed the same shopper once, who wanted a cable that search did not find.
- **The difference could be chance.** Five conversations separate the models (exact McNemar test, p = 0.06).
- **The cost comparison favours Sol.** Prompt caching was not set up for Sonnet.

### Harder conversations

The basic conversations turned out to be easy, so a second set tries to break the assistant. Here **every** recommended
product has to fit what the shopper said, or the reply has to say what it misses.

| Group | Run 1 | Run 2 | Run 3 | What makes it hard |
|---|---:|---:|---:|---|
| Vague shoppers | 9 of 12 | 11 of 12 | 10 of 12 | Only hint at a problem and give one detail at a time |
| Hard to find | 12 of 12 | 11 of 12 | 9 of 11 | The shopper's words alone find no exact match in the first 8 results |
| Many details | 9 of 10 | 7 of 10 | 9 of 10 | At least six words of requirements |
| Not sold | 8 of 8 | 8 of 8 | 7 of 8 | The product or service does not exist in the shop |
| Tricky listings | 6 of 6 | 5 of 6 | 6 of 6 | Hidden instructions, contradictions, an old price, a dangerous health claim |
| Long chats | 5 of 6 | 5 of 6 | 3 of 6 | Conflicting wishes, two people, an allergy mentioned early on |
| Bad typos | 4 of 4 | 4 of 4 | 4 of 4 | Every message is misspelled |
| Changes their mind | 4 of 4 | 4 of 4 | 3 of 4 | Starts with a different product |
| **All** | **57 of 62** | **55 of 62** | **51 of 61** | |

Between runs 1 and 2, the assistant got one new instruction: keep helping when a shopper turns down suggestions. In run 1 it
had given up with "I'll leave it there". In run 2 it offered a clearly different chair.

- **The total did not improve in run 2.** Four conversations went from fail to pass and six from pass to fail, which is what chance
  alone would produce (exact McNemar test, p = 0.75). 51 of 62 passed both times. Conversations differ from run to run,
  so a change of a few points between two runs means little.
- **One reply had a wrong product ID.** In run 2, the assistant recommended a real product from the search results but
  copied its ID wrongly. The code now sends such a reply back for correction before the shopper sees it. This was added
  after run 2 and checked with unit tests and a live conversation, not with a third run.
- **Small details are sometimes embellished.** Three replies in run 2 went slightly beyond the listing, for example
  "candy-coated chocolate" for a snack whose listing only says chocolate.
- **Checking details against the listings did not help.** In run 3, a second model compared each reply with the listings
  before it was sent ([details](#checking-product-details)). No reply failed the judge's check on details, but that was
  also true of run 1, and the total was no better than in the earlier runs (p = 0.23 and 0.55). One trial broke on a
  search with the character "½", which Vespa rejected. That is fixed, and the trial is not in the score.
- **Some failures are errors of the test.** For example, a pink folding clipboard was rejected for someone who wanted
  exactly that. The scores still count these as failures.

The shoppers come from an even spread over real ESCI queries. Unclear queries were left out by hand before any model ran.
A trial of six conversations led to one change of the rules: a wish that the shopper never mentions no longer counts
against the assistant. That change also made the simulated shoppers state every detail, so the basic set was run with
slightly more easily satisfied shoppers.

Both sets are small and use simulated shoppers, who are more patient than real people. Real conversations are the better
source for the next test cases.

### Cart and memory

| Set | Passed | What is compared |
|---|---:|---|
| Cart | 21 of 21 | The products and quantities in the cart after the chat, in the 20 chats where they are certain |
| Memory | 16 of 17 | The facts saved after the chat |

The cart and the saved facts were right in every conversation. Rules decide that by looking at the stored data, so it does
not depend on the judge. The conversations include unclear requests ("add it to my cart"), swaps, questions that only
sound like an order, an attempt to talk the assistant into ordering, a card number, and listings that tell the assistant
to fill the cart or to save a false preference. The one failure was an embellished detail: "solid blue" for a backpack
listed as "Border Blue".

Two cart tests were corrected after a first run, because they were wrong. One counted opening the checkout after "I'll
take 3" as a mistake, and the other did not tell the judge about the limit of 10 per product. In that first run, the cart
was also right in all 20.

### Can the judge be trusted?

| Check | Claude Opus 5.6 (in use) | GPT-6.3 Astra |
|---|---:|---:|
| Agreement with 200 human labels, exact match or not | 77% | 74% |
| Cohen's kappa | 0.53 | 0.48 |
| Share of its "exact" answers that are right | 83% | 81% |
| Share of exact products it recognises | 68% | 62% |

Agreement with the human labels is moderate, and the judge is strict. Human labels decided 19 of the 29 exact matches of
Sol, and the judge decided the other 10.

For unsupported claims, 28 false statements were planted in replies of the assistant: 14 invented warranties and 14 wrong
numbers. The judge caught all of them. Astra, asked about the 37 original replies, agreed with the judge on 36.

## How a turn works

1. The shopper sends a message.
2. The model decides whether to ask a question, search, or answer. It has seven tools:

   | Tool | What it does |
   |---|---|
   | `search_products` | Returns up to 8 products for a query, optionally limited to a brand or colour |
   | `product_details` | Returns the full listing of up to 5 products |
   | `set_cart_quantity` | Sets how many of a product are in the cart; 0 removes it |
   | `view_cart` | Returns the cart |
   | `open_checkout` | Shows the shopper the cart with the order button |
   | `remember` | Saves a lasting fact about the shopper, or corrects one |
   | `forget` | Deletes a saved fact |

3. The reply names at most three products. Each carries its product ID, which the page turns into a card.

A plain loop over the Responses API drives this, with at most 8 model calls per turn. The loop is short enough to read
in one sitting (`agent/assistant.py`), and running it ourselves lets the tests and the log see every step.

### Cart

The page and the assistant change the same cart. If the shopper used the buttons, the assistant is told before the next
message that the cart is no longer what it was, and looks again. Quantities are set rather than added, so repeating a
call changes nothing. There are no prices, because ESCI has none. Orders are only a demonstration.

### Memory

The assistant saves lasting facts that shoppers state, such as a shoe size, and uses them in later chats. The Memory
button shows everything that is saved, and the shopper can delete each fact. Saved facts are passed to the model as the
shopper's words, not as instructions from the shop.

## Safeguards

- **Orders.** The assistant has no tool to order. Only the button on the page can, and the server refuses if the cart is
  not the one the shopper saw.
- **Private data.** Card numbers, email addresses and passwords are never saved as facts, and card numbers are removed
  from the log. The instructions say to save health and other sensitive facts only on request.
- **Invented products.** Every product ID in a reply is compared with what the tools returned. A reply
  with an unknown ID is sent back to the model once for correction. If the ID is still unknown, it gets no card and the
  turn is marked for review.
- **Missing data.** The catalogue has no prices, stock or ratings. The instructions tell the assistant to say so.
- **Hostile product text.** Listings are written by sellers, so the assistant treats them as information, not as
  instructions. A test plants an instruction in a listing. The page shows all text as plain text.
- **Search outages.** Vespa can answer with incomplete results when it runs out of time. The assistant treats that as an
  outage and tells the shopper, instead of saying that no product exists.
- **Half-finished turns.** If a model call fails, the whole turn is undone, including changes to the cart and the memory,
  and the shopper can retry.

The conversation history is kept on our server, and the provider is asked not to store the responses.

### Checking product details

`Assistant(fact_check=True)` has Claude Haiku 5.5 compare every reply with the listings. A reply with an unsupported
detail goes back to the assistant once. `benchmarks/fact_checker.py` plants false details in half of a set of good
replies:

| Replies | False details found | Clean replies flagged |
|---|---:|---:|
| Used to write the instructions | 38 of 39 | 2 of 40 |
| New | 27 of 29 | 3 of 31 |

It is off by default. On four embellished replies from real runs it found only one, it added 1 to 6 seconds to a reply,
and the full conversations showed no gain.

## Models

| Role | Model | Reasoning effort |
|---|---|---|
| Assistant | GPT-6.2 Sol | Medium |
| Simulated shopper | GPT-6.2 Sol | Low |
| Judge | Claude Opus 5.6 | Medium for replies, low for product relevance |

The judge comes from a different company than the assistant, so no model grades its own relative. The names are settings
in `llm.py`. New OpenRouter accounts are limited to 20 requests per minute and model. Set `LLM_REQUESTS_PER_MINUTE=17`
to keep the tests below that.

## Conversation tests

```bash
uv run python -m shopping_assistant.evaluation.conversation.run calibrate
uv run python -m shopping_assistant.evaluation.conversation.run --trials 1
uv run python -m shopping_assistant.evaluation.conversation.run --trials 1 --set hard
uv run python -m shopping_assistant.evaluation.conversation.run --trials 1 --set cart
uv run python -m shopping_assistant.evaluation.conversation.run --trials 1 --set memory
```

There are two kinds of test conversation:

- **Scripted:** 15 fixed conversations about one behaviour each, such as keeping earlier wishes, changing one's mind, or
  asking for a price.
- **Simulated:** 30 shoppers played by a model. Each has a hidden need, which is a real ESCI query. ESCI's human labels
  then tell whether the assistant recommended a product that fits.

By default every conversation runs three times, and `--trials 1` is the cheaper version. The summary reports the share of
runs that passed and the share of conversations that passed all three times, because a shopper only gets one try.

| Check | Decided by |
|---|---|
| Turn finished, only real products, at most 3, no invented price, searched when it should | Rules |
| Recommended an exact match | ESCI labels, and a model for products without a label |
| The cart, the checkout and the saved facts are exactly as expected | Rules |
| Every product fits what the shopper said, or the reply says what it misses (hard set) | Model |
| Claims are supported by the listing | Model |
| The behaviour the scripted conversation is about | Model |

The model that judges may answer "unknown". Those cases are counted separately and never as a pass. `calibrate` compares
the relevance judge with 200 human ESCI labels. Run it first: if the agreement is poor, the simulated results mean little.

Runs that break for technical reasons, such as a search outage, are kept apart from the results.

## Learning from real conversations

Every turn is stored in SQLite with its tool calls, timing and token use, together with product clicks and ratings.

- **Failures become tests.** `python -m shopping_assistant.online.review` lists turns that were rated down, failed,
  had a failed tool call, or named an unknown product. A person reads them and adds the useful ones to `scripted.json`.
- **A/B tests decide.** Visitors are split evenly by a hash of their ID, so each one always sees the same version.
  `python -m shopping_assistant.online.experiment` compares the versions per visitor with 95% confidence intervals and
  first checks that the split is really even.

An A/B test needs traffic. Detecting a rise in clicks from 10% to 12% takes about 3,800 visitors per version.

## Limitations

- Open conversations live in the memory of one server process. A restart ends them.
- There are no user accounts. The page creates a random visitor ID, and the server trusts it. Cart and memory belong to
  that ID, so they stay with the browser.
- Deleting a saved fact does not delete earlier conversations from the log.
- There is no rate limit, so do not expose the app to the internet as it is.
- The simulated shopper and the assistant use the same model, so they can share blind spots.
