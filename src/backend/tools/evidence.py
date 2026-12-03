"""Search reviewed project notes and scorecard explanations."""


def search_project(question, model=None):
    """Reuse the bounded, local evidence index; do not send project files to Groq."""
    from ..analyst import search_documents

    return search_documents(question, model)
