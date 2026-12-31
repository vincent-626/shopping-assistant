# The shopping assistant

## Status

The assistant, the chat page, the logging and the conversation tests are built and covered by unit tests. A trial of
eight test conversations with the live model worked. **The full conversation tests have not been run yet, so there are no
conversation results to report.** The search engine behind the assistant is measured in the
[evaluation report](evaluation.md).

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

- **Invented products.** Every product ID in a reply is compared with what the tools returned. An unknown ID gets no
  card and marks the turn for review.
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
uv run python -m shopping_assistant.evaluation.conversation.run
```

There are two kinds of test conversation:

- **Scripted:** 15 fixed conversations about one behaviour each, such as keeping earlier wishes, changing one's mind, or
  asking for a price.
- **Simulated:** 30 shoppers played by a model. Each has a hidden need, which is a real ESCI query. ESCI's human labels
  then tell whether the assistant recommended a product that fits.

Every conversation runs three times. The summary reports the share of runs that passed and the share of conversations
that passed all three times, because a shopper only gets one try.

| Check | Decided by |
|---|---|
| Turn finished, only real products, at most 3, no invented price, searched when it should | Rules |
| Recommended an exact match | ESCI labels, and a model for products without a label |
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
