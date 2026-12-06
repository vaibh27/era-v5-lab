"""The messages adapter renders problem + assistant turns and refuses everything else."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapters  # noqa: E402

MAPPING = {'adapter': 'messages', 'fields': ['problem', 'messages']}


def row(**changes):
    base = {'problem': 'What is 1+1?',
            'messages': [{'role': 'user', 'content': 'What is 1+1? Put the answer in a box.',
                          'reasoning_content': None, 'tool_calls': None},
                         {'role': 'assistant', 'content': 'It is 2.',
                          'reasoning_content': 'Add one and one.', 'tool_calls': []}],
            'username': 'author-name', 'user_url': 'https://example.net/u/1', 'url': 'https://example.net/q/1'}
    base.update(changes)
    return base


def test_renders_problem_then_reasoning_then_answer():
    assert adapters.render_record(row(), MAPPING) == ('What is 1+1?\n\nUser:\nWhat is 1+1? Put the answer in a box.'
                                                     '\n\nAdd one and one.\n\nIt is 2.')


def test_author_and_url_columns_never_reach_the_text():
    text = adapters.render_record(row(), MAPPING)
    for leaked in ('author-name', 'example.net'):
        assert leaked not in text


def test_initial_user_instructions_are_preserved():
    text = adapters.render_record(row(), MAPPING)
    assert 'Put the answer in a box' in text and text.startswith('What is 1+1?')


def test_missing_reasoning_is_allowed():
    messages = [{'role': 'assistant', 'content': 'It is 2.', 'reasoning_content': None, 'tool_calls': None}]
    assert adapters.render_record(row(messages=messages), MAPPING) == 'What is 1+1?\n\nIt is 2.'


@pytest.mark.parametrize('messages', [
    [{'role': 'system', 'content': 'x'}, {'role': 'assistant', 'content': 'y'}],
    [{'role': 'developer', 'content': 'y'}, {'role': 'assistant', 'content': 'y'}],
    [{'role': 'tool', 'content': 'y'}],
    [{'role': 'assistant', 'content': 3}],
    [{'role': 'assistant', 'content': '  ', 'reasoning_content': None}],
    [],
    None,
])
def test_unsupported_shapes_are_refused(messages):
    with pytest.raises(adapters.AdapterError):
        adapters.render_record(row(messages=messages), MAPPING)


@pytest.mark.parametrize('problem', [None, '', '   ', 5])
def test_blank_or_missing_problem_is_refused(problem):
    with pytest.raises(adapters.AdapterError):
        adapters.render_record(row(problem=problem), MAPPING)


def test_other_field_lists_are_refused():
    with pytest.raises(adapters.AdapterError):
        adapters.render_record(row(), {'adapter': 'messages', 'fields': ['messages']})


def test_text_adapter_is_unchanged():
    assert adapters.render_record({'text': 'abc'}, {'adapter': 'text', 'fields': ['text']}) == 'abc'


def test_tool_turns_and_tool_calls_are_preserved_without_execution():
    messages = [{'role': 'user', 'content': 'q'},
                {'role': 'assistant', 'content': '', 'reasoning_content': 'Check by running code.',
                 'tool_calls': [{'id': 'c1', 'function': {'name': 'python', 'arguments': 'print(SECRET_CODE)'}}]},
                {'role': 'tool', 'content': 'TOOL_OUTPUT_42', 'tool_call_id': 'c1'},
                {'role': 'assistant', 'content': 'It is 2.', 'reasoning_content': 'The result agrees.'}]
    text = adapters.render_record(row(messages=messages), MAPPING)
    assert 'Check by running code.' in text and 'The result agrees.' in text
    assert 'Assistant tool calls:' in text and 'print(SECRET_CODE)' in text
    assert 'Tool output [c1]:\nTOOL_OUTPUT_42' in text
    assert text.index('print(SECRET_CODE)') < text.index('TOOL_OUTPUT_42') < text.index('The result agrees.')


def test_follow_up_user_questions_are_preserved_in_order():
    messages = [{'role': 'user', 'content': 'What is 1+1?'},
                {'role': 'assistant', 'content': 'It is 2.'},
                {'role': 'user', 'content': 'And what is 2+2?'},
                {'role': 'assistant', 'content': 'It is 4.'}]
    assert adapters.render_record(row(messages=messages), MAPPING) == (
        'What is 1+1?\n\nIt is 2.\n\nUser:\nAnd what is 2+2?\n\nIt is 4.')


def test_tool_only_trajectory_without_assistant_text_is_refused():
    messages = [{'role': 'assistant', 'content': '', 'reasoning_content': None, 'tool_calls': [{'id': 'c1'}]},
                {'role': 'tool', 'content': 'out'}]
    with pytest.raises(adapters.AdapterError):
        adapters.render_record(row(messages=messages), MAPPING)
