# Knowledge base

Place the documents the agent should ground its answers in here.

Accepted formats (once the RAG ingestion pipeline is implemented):

- `.md`, `.txt` — product overviews, FAQs, scripts, objection handling
- `.pdf` — pricing sheets, brochures, one-pagers
- `.docx` — proposals and case studies

Suggested layout:

```
knowledge/
├── company.md          # who you are, what you sell
├── products.md         # offerings, differentiators
├── pricing.md          # plans, discounts, policies
├── faq.md              # common questions and answers
└── objections.md       # approved responses to pushback
```

Keep files focused and factually current — the agent will quote them.
