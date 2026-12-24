import pytest

from evalkit import pricing

M = 1_000_000


def test_prices_are_the_ones_read_from_the_pricing_page():
    # input, five-minute cache write, cache read, output, one-hour cache write, per million tokens
    expected = {
        "claude-fable-5-2": (8, 10, 0.20, 40, 16),
        "claude-opus-5-6": (4, 5, 0.20, 20, 8),
        "claude-sonnet-5-6": (2, 2.5, 0.10, 10, 4),
        "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50, 0.20),
    }
    assert pricing.models() == sorted(expected)
    for model, (inp, write, read, out, write_1h) in expected.items():
        assert pricing.cost_usd(model, {"input": M}) == pytest.approx(inp)
        assert pricing.cost_usd(model, {"cache_write": M}) == pytest.approx(write)
        assert pricing.cost_usd(model, {"cache_read": M}) == pytest.approx(read)
        assert pricing.cost_usd(model, {"output": M}) == pytest.approx(out)
        assert pricing.cost_usd(model, {"cache_write": M, "cache_write_1h": M}) == pytest.approx(write_1h)
        assert pricing.price(model).since == "2026-12-24"


def test_the_plan_arithmetic_for_a_single_module_task():
    tokens = {"cache_read": 600_000, "cache_write": 60_000, "output": 10_000}
    assert pricing.cost_usd("claude-opus-5-6", tokens) == pytest.approx(0.62)
    assert pricing.cost_usd("claude-fable-5-2", tokens) == pytest.approx(1.12)
    assert pricing.cost_usd("claude-sonnet-5-6", tokens) == pytest.approx(0.31)
    assert pricing.cost_usd("claude-haiku-5-5", tokens) == pytest.approx(0.0185)


def test_one_hour_cache_writes_are_part_of_cache_writes():
    tokens = {"cache_write": 100_000, "cache_write_1h": 40_000}
    assert pricing.cost_usd("claude-sonnet-5-6", tokens) == pytest.approx((60_000 * 2.5 + 40_000 * 4) / M)


def test_haiku_long_prompts_cost_five_times_as_much():
    tokens = {"input": 1000, "cache_read": 150_000, "cache_write": 2000, "output": 500}
    base = pricing.cost_usd("claude-haiku-5-5", tokens)
    assert pricing.cost_usd("claude-haiku-5-5", tokens, 100_000) == pytest.approx(base)  # not over the limit
    assert pricing.cost_usd("claude-haiku-5-5", tokens, 153_000) == pytest.approx(5 * base)
    # other models have one price for the whole context window
    assert pricing.cost_usd("claude-opus-5-6", tokens, 900_000) == pytest.approx(pricing.cost_usd("claude-opus-5-6", tokens))


def test_cost_per_request_prices_each_request_on_its_own():
    small = {"input": 10, "cache_read": 50_000, "output": 100}
    large = {"input": 10, "cache_read": 120_000, "output": 100}
    exact = pricing.cost_usd_requests("claude-haiku-5-5", [small, large])
    assert exact == pytest.approx(pricing.cost_usd("claude-haiku-5-5", small) + 5 * pricing.cost_usd("claude-haiku-5-5", large))
    assert pricing.prompt_tokens(large) == 120_010


@pytest.mark.parametrize("name, expected", [
    ("claude-opus-5-6", "claude-opus-5-6"),
    ("anthropic/claude-sonnet-5-6", "claude-sonnet-5-6"),
    ("us.anthropic.claude-sonnet-5-6-v1:0", "claude-sonnet-5-6"),
    ("global.anthropic.claude-fable-5-2", "claude-fable-5-2"),
    ("claude-haiku-5-5-20261001", "claude-haiku-5-5"),
    ("Opus[1m]", "claude-opus-5-6"),
    ("haiku", "claude-haiku-5-5"),
    ("fable", "claude-fable-5-2"),
    ("stub-strong", "stub"),
])
def test_model_names_in_other_spellings(name, expected):
    assert pricing.canonical(name) == expected


def test_unknown_models_are_an_error_not_a_zero():
    with pytest.raises(pricing.UnknownModel, match="gpt-9"):
        pricing.cost_usd("gpt-9", {"input": 1})
    with pytest.raises(pricing.UnknownModel):
        pricing.canonical("")
    with pytest.raises(ValueError):
        pricing.cost_usd("claude-opus-5-6", {"input": -5})


def test_the_stub_costs_nothing():
    assert pricing.cost_usd("stub", {"input": M, "output": M}) == 0.0


def test_a_new_price_is_a_new_row(monkeypatch):
    newer = pricing.Price("claude-opus-5-6", 3.0, 3.75, 0.15, 15.0, "2027-03-01", "test")
    monkeypatch.setattr(pricing, "PRICES", pricing.PRICES + (newer,))
    assert pricing.cost_usd("claude-opus-5-6", {"input": M}, on="2027-02-28") == pytest.approx(4.0)
    assert pricing.cost_usd("claude-opus-5-6", {"input": M}, on="2027-03-01T00:00:05Z") == pytest.approx(3.0)
    assert pricing.cost_usd("claude-opus-5-6", {"input": M}, on="2026-01-01") == pytest.approx(4.0)  # before any row


def test_table_lists_every_model_with_its_source():
    text = pricing.table()
    for model in pricing.models():
        assert model in text
    assert "2026-12-24" in text and "100,000" in text
