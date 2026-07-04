# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

load_dotenv()

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types


def get_text_stats(text: str) -> dict:
    """Calculates statistics for a given text, including word count, character count, and sentence count.

    Args:
        text: The string to analyze.

    Returns:
        A dictionary containing 'word_count', 'character_count', and 'sentence_count'.
    """
    words = text.split()
    word_count = len(words)
    character_count = len(text)
    sentence_count = max(1, text.count('.') + text.count('!') + text.count('?'))
    return {
        "word_count": word_count,
        "character_count": character_count,
        "sentence_count": sentence_count,
    }


def calculate_compression_ratio(original_text: str, compressed_text: str) -> float:
    """Calculates the compression ratio of a compressed text relative to the original text.

    Args:
        original_text: The original verbose text.
        compressed_text: The compressed text.

    Returns:
        The compression ratio as a float (compressed_word_count / original_word_count).
    """
    original_words = original_text.split()
    compressed_words = compressed_text.split()
    if not original_words:
        return 0.0
    return len(compressed_words) / len(original_words)


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are an expert AI text compressor and editor. Your goal is to compress "
        "verbose, redundant, or wordy text into a concise and clear summary. "
        "You must:\n"
        "1. Identify the key facts, main points, and essential details in the input text.\n"
        "2. Rewrite the text to be as concise as possible while retaining all vital information.\n"
        "3. Use get_text_stats to measure the input text's word count first.\n"
        "4. Draft your compressed text and use calculate_compression_ratio to ensure you have achieved "
        "a compression ratio of at least 50% (compression ratio <= 0.5).\n"
        "5. If the ratio is not <= 0.5, refine the text to make it even more concise.\n"
        "6. Provide the final compressed text along with its compression stats (original word count, "
        "compressed word count, and compression ratio) in a clean format."
    ),
    tools=[get_text_stats, calculate_compression_ratio],
)

app = App(
    root_agent=root_agent,
    name="app",
)
