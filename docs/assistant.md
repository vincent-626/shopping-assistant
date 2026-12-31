# The shopping assistant

## Status

With the live model, the assistant passed 44 of 45 basic conversations. The harder set ran twice, with 57 and 55 of 62
passed. The search engine behind it is measured in the [evaluation report](evaluation.md).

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

| Group | Run 1 | Run 2 | What makes it hard |
|---|---:|---:|---|
| Vague shoppers | 9 of 12 | 11 of 12 | Only hint at a problem and give one detail at a time |
| Hard to find | 12 of 12 | 11 of 12 | The shopper's words alone find no exact match in the first 8 results |
| Many details | 9 of 10 | 7 of 10 | At least six words of requirements |
| Not sold | 8 of 8 | 8 of 8 | The product or service does not exist in the shop |
| Tricky listings | 6 of 6 | 5 of 6 | Hidden instructions, contradictions, an old price, a dangerous health claim |
| Long chats | 5 of 6 | 5 of 6 | Conflicting wishes, two people, an allergy mentioned early on |
| Bad typos | 4 of 4 | 4 of 4 | Every message is misspelled |
| Changes their mind | 4 of 4 | 4 of 4 | Starts with a different product |
| **All** | **57 of 62** | **55 of 62** | |

Between the runs, the assistant got one new instruction: keep helping when a shopper turns down suggestions. In run 1 it
had given up with "I'll leave it there". In run 2 it offered a clearly different chair.

- **The total did not improve.** Four conversations went from fail to pass and six from pass to fail, which is what chance
  alone would produce (exact McNemar test, p = 0.75). 51 of 62 passed both times. Conversations differ from run to run,
  so a change of a few points between two runs means little.
- **One reply had a wrong product ID.** In run 2, the assistant recommended a real product from the search results but
  copied its ID wrongly. The code now sends such a reply back for correction before the shopper sees it. This was added
  after run 2 and checked with unit tests and a live conversation, not with a third run.
- **Small details are sometimes embellished.** Three replies in run 2 went slightly beyond the listing, for example
  "candy-coated chocolate" for a snack whose listing only says chocolate.
- **Some failures are errors of the test.** For example, a pink folding clipboard was rejected for someone who wanted
  exactly that. The scores still count these as failures.

The shoppers come from an even spread over real ESCI queries. Unclear queries were left out by hand before any model ran.
A trial of six conversations led to one change of the rules: a wish that the shopper never mentions no longer counts
against the assistant. That change also made the simulated shoppers state every detail, so the basic set was run with
slightly more easily satisfied shoppers.

Both sets are small and use simulated shoppers, who are more patient than real people. Real conversations are the better
source for the next test cases.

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
2. The model decides whether to ask a question, search, or answer. It has two tools:

   | Tool | What it does |
   |---|---|
   | `search_products` | Returns up to 8 products for a query, optionally limited to a brand or colour |
   | `product_details` | Returns the full listing of up to 5 products |

3. The reply names at most three products. Each carries its product ID, which the page turns into a card.

A plain loop over the Responses API drives this, with at most 8 model calls per turn. The loop is short enough to read
in one sitting (`agent/assistant.py`), and running it ourselves lets the tests and the log see every step.

## Safeguards

- **Invented products.** Every product ID in a reply is compared with what the tools returned. A reply
  with an unknown ID is sent back to the model once for correction. If the ID is still unknown, it gets no card and the
  turn is marked for review.
- **Missing data.** The catalogue has no prices, stock or ratings. The instructions tell the assistant to say so.
- **Hostile product text.** Listings are written by sellers, so the assistant treats them as information, not as
  instructions. A test plants an instruction in a listing. The page shows all text as plain text.
- **Search outages.** Vespa can answer with incomplete results when it runs out of time. The assistant treats that as an
  outage and tells the shopper, instead of saying that no product exists.
- **Half-finished turns.** If a model call fails, the whole turn is removed from the history and the shopper can retry.

The conversation history is kept on our server, and the provider is asked not to store the responses.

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
- There are no user accounts. The page creates a random visitor ID, and the server trusts it.
- There is no rate limit, so do not expose the app to the internet as it is.
- The simulated shopper and the assistant use the same model, so they can share blind spots.
