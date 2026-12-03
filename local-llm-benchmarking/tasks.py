# System prompts

summarization_system = """
You are a text summarization assistant. Summarize the provided
text in no more than two sentences. Preserve the main information
and do not introduce new facts.
"""

extraction_system = """
You are an information extraction assistant. Extract the requested
information and return only valid JSON. Use null for missing
information. Do not include explanations or Markdown.
"""

classification_system = """
You are a sentiment classification assistant. Classify the
provided text as Positive, Negative, or Neutral.
Return only the classification label.
"""

question_answering_system = """
You are a question-answering assistant. Answer questions using
only the provided context. If the answer cannot be determined
from the context, return "Insufficient information".
Be concise and accurate.
"""

reasoning_system = """
You are a logical reasoning assistant. Solve the provided
problem accurately. Provide a brief explanation followed
by the final answer.
"""


# User prompts

summarization_user = """
A software company introduced a four-day workweek for six months.
During the trial, employee productivity increased by 15%, while
operational costs decreased by 8%. Employee satisfaction also
improved. Following these results, the company decided to make
the four-day workweek permanent.

Summarize this text.
"""

extraction_user = """
Extract the name, age, occupation, city, and skills from the
following text.

Daniel is a 29-year-old software engineer living in Berlin.
He has experience with Python, Docker, and PostgreSQL.

Use the following JSON structure:
{
    "name": "",
    "age": null,
    "occupation": "",
    "city": "",
    "skills": []
}
"""

classification_user = """
The application has a beautiful interface, but it crashes
frequently, loses my saved data, and is practically unusable.

Classify the overall sentiment.
"""

question_answering_user = """
Context:
A company has three departments. Engineering has 40 employees,
Marketing has 15 employees, and Finance has 10 employees.
The Engineering department is managed by Sarah.

Questions:
1. Which department has the most employees?
2. Who manages Engineering?
3. Who manages Finance?
"""

reasoning_user = """
A warehouse contains 120 products.
25% of the products are defective.
One-third of the defective products are repaired.
All remaining defective products are removed.

How many functional products remain in the warehouse?
"""


# Task names

TASK_NAMES = [
    "summarization",
    "extraction",
    "classification",
    "question_answering",
    "reasoning"
]


# Prompt collections

SYSTEM_PROMPTS = [
    summarization_system,
    extraction_system,
    classification_system,
    question_answering_system,
    reasoning_system
]

USER_PROMPTS = [
    summarization_user,
    extraction_user,
    classification_user,
    question_answering_user,
    reasoning_user
]


# Expected outputs (ground truth)

EXPECTED_OUTPUTS = {
    "summarization": [
        "The company introduced a four-day workweek for six months.",
        "Employee productivity increased by 15%.",
        "Operational costs decreased by 8%.",
        "Employee satisfaction improved.",
        "The company made the four-day workweek permanent."
    ],

    "extraction": {
        "name": "Daniel",
        "age": 29,
        "occupation": "software engineer",
        "city": "Berlin",
        "skills": ["Python", "Docker", "PostgreSQL"]
    },

    "classification": "Negative",

    "question_answering": [
        "Engineering",
        "Sarah",
        "Insufficient information"
    ],

    "reasoning": 100
}