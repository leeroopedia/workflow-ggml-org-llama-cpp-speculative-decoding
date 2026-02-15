"""
Speculative Decoding workflow for llama.cpp.

Accelerate LLM inference by using a fast draft model (or n-gram pattern matching)
to propose candidate tokens, then verifying them in parallel with the target model.
"""

__version__ = "0.1.0"
