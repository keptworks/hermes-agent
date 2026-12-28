"""The compaction summary request is sized to the summary model's window, and one refused as too long is resent smaller."""

import pytest

from agent.auxiliary_error_policy import stream_negotiation_reraises
from agent.context_compressor import ContextCompressor
from agent.error_classifier import classify_api_error
from agent.model_metadata import estimate_messages_tokens_rough

_ZH = "这是一个很长的中文对话内容用来测试压缩"


class _TooLong(Exception):
    status_code = 400


def _compressor(accepts, **attrs):
    """A 128K compressor whose summary model answers only requests ``accepts`` says yes to; and its request sizes."""
    c = ContextCompressor(model="main", config_context_length=128_000, quiet_mode=True)
    for name, value in attrs.items():
        setattr(c, name, value)
    sent = []

    def call(messages, *_args, **_kwargs):
        sent.append(estimate_messages_tokens_rough(messages))
        if not accepts(sent[-1]):
            raise _TooLong("Your input exceeds the context window of this model.")
        return "## Goal\nkept"

    c._call_summary_llm = call
    return c, sent


def _turns(unit):
    return [{"role": role, "content": f"{i} " + (unit * 200)[:700]} for i in range(200) for role in ("user", "assistant")]


@pytest.mark.parametrize("attrs,smallest,largest", [
    ({}, 90_000, 128_000),  # the main model summarizes
    ({"summary_model": "aux", "_aux_context_window": 80_000}, 50_000, 80_000),
    ({"summary_model": "aux", "_aux_context_window": 1_000_000}, 150_000, 1_000_000),  # room for all of it: not cut
])
def test_chinese_request_fits_the_summary_models_window(attrs, smallest, largest):
    c, sent = _compressor(lambda size: size <= largest, **attrs)
    assert "kept" in c._generate_summary(_turns(_ZH))
    assert len(sent) == 1 and smallest < sent[0] <= largest


def test_request_refused_as_too_long_is_resent_once_smaller():
    c, sent = _compressor(lambda size: size <= 30_000)
    assert "kept" in c._generate_summary(_turns("some long english conversation text here "))
    assert len(sent) == 2 and sent[1] <= 30_000 < sent[0]
    c, sent = _compressor(lambda size: False)
    assert c._generate_summary(_turns(_ZH)) is None
    assert len(sent) == 2  # one smaller retry, then the usual failure path
    assert stream_negotiation_reraises(classify_api_error(_TooLong("Your input exceeds the context window of this model.")))
