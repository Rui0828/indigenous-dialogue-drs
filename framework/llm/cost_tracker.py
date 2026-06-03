import contextvars

# Define a global context variable to store the cost
llm_cost = contextvars.ContextVar("llm_cost", default=0)

def add_cost(cost: float):
    """Accumulate cost into the global llm_cost variable"""
    current = llm_cost.get()
    llm_cost.set(current + cost)

def get_cost() -> float:
    """Get the currently accumulated cost"""
    return llm_cost.get()

def reset_cost():
    """Reset cost to 0"""
    llm_cost.set(0)
