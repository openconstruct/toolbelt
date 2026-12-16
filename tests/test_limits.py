import pytest

import limits


def test_defaults_scale_with_model():
    small = limits.Limits({}, 8192)
    large = limits.Limits({}, 65536)
    assert small.result_tokens("Grep") < small.result_tokens("Read") < large.result_tokens("Read")
    assert large.apply_api({}, 4096, "high") == {"max_tokens": 4096}


@pytest.mark.parametrize("raw", [
    {"api_total": "messages.foo"}, {"api_thinking": "max_tokens"},
    {"total": 100000}, {"thinking": 600, "response": 500}, {"batch": 128, "calls": 2},
    {"api_total": "options", "api_response": "options.max"}, {"cpt": "nan"},
])
def test_invalid_limits(raw):
    with pytest.raises(ValueError):
        limits.Limits(limits.parse(raw), 32768).validate()
