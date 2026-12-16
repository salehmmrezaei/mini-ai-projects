# CRM Assistant — Project Overview

A prototype that helps sales, support and account teams find useful information across company records by asking questions in everyday language.

## The problem

Customer information is often spread across CRM files, sales notes, support tickets, emails and policy documents. Finding it manually takes time and makes meeting preparation and customer replies harder.

## What the assistant does

- Prepares a customer brief before a meeting.
- Answers product, policy and support questions.
- Finds records that match a condition, such as customers with unresolved critical tickets.
- Drafts customer replies and highlights missing information.
- Shows the records and documents used to support its answers.

When a customer name is ambiguous or information is unavailable, the assistant can ask for clarification or explain the gap. Email drafts are for human review; the assistant does not send them.

## How it works

**Ask a question → Find relevant company information → Prepare an answer → Check the evidence → Show the answer and sources.**

The current version runs locally through a command-line interface. It combines exact searches of customer records with document search and a local language model. Cloud integration is planned but has not been implemented.

### Architecture

![CRM Assistant architecture](arcitecture.png)

### Execution workflow

![CRM Assistant execution workflow](execution%20workflow.png)

## Example questions

> “Which customers have unresolved critical tickets?”
>
> “What is the first-response target for critical support issues?”
>
> “Prepare an account brief for CUST-006.”
>
> “Draft a reply to THREAD-008.”

## What this project demonstrates

The work covers understanding business requirements, exploring mixed company data, building a modular Python application, connecting a local AI model, tracing answers to sources, and testing both useful behavior and failure cases.

The emphasis is on readable implementation, evidence-based answers and clear communication when the data is incomplete.

## Current stage and limits

The local prototype includes data loading, search, task routing, answer generation, citations and evaluation. It uses a historical dataset rather than a live CRM connection.

Human review is still needed. The assistant can miss relevant details, particularly when comparing different timeline estimates. It cannot establish actual prices or SLA breaches when the required information is absent. This is a working prototype, not a production-ready service.

## Short demo

With the project environment and Ollama already set up:

```sh
source .venv-retrieval/bin/activate
python -m app.main "Which customers have unresolved critical tickets?"
python -m app.main "Draft a reply to THREAD-008"
```

Show the answer, its sources and any missing information. Local responses may take time, so rehearse the demo beforehand.

For installation, architecture, technical decisions and evaluation details, see [the technical README](docs/README.md).
