"""Tests for benchmark output parsing."""

from scripts.benchmark import parse_stats_from_output


class TestParseStats:
    def test_parse_tokens_per_second(self):
        output = "decoded  256 tokens in   12.345 seconds, speed:   20.736 t/s"
        stats = parse_stats_from_output(output)
        assert stats["n_tokens"] == 256
        assert abs(stats["decode_time_s"] - 12.345) < 0.001
        assert abs(stats["tokens_per_second"] - 20.736) < 0.001

    def test_parse_acceptance_rate(self):
        output = "accept    = 73.456%"
        stats = parse_stats_from_output(output)
        assert abs(stats["acceptance_rate"] - 73.456) < 0.001

    def test_parse_drafted_and_accepted(self):
        output = "n_drafted = 200\nn_accept  = 150"
        stats = parse_stats_from_output(output)
        assert stats["n_drafted"] == 200
        assert stats["n_accepted"] == 150

    def test_parse_empty_output(self):
        stats = parse_stats_from_output("")
        assert len(stats) == 0
