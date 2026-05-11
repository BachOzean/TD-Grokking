#!/usr/bin/env python3
import argparse
import functools
import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class EvalResult:
    score: float
    acc: bool
    pred: Any


class FallbackRewardLogic:
    _FINAL_ANSWER_RE = re.compile(r"(?is)\bfinal\s+answer\s*[:：]\s*(.+?)(?:$|\n)")
    _BOOLEAN_RE = re.compile(r"^(yes|no|true|false)$", re.IGNORECASE)
    _SCALAR_RE = re.compile(r"^[+-]?(?:\d[\d,]*(?:\.\d+)?|\d[\d,]*/\d[\d,]*)$")
    _BASE_NOTATION_RE = re.compile(r"^\(?\s*([0-9A-Za-z]+)\s*_\{?\s*([0-9]{1,2})\s*\}?\s*\)?$")
    _BOXED_CANDIDATE_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    _LATEX_FRAC_RE = re.compile(r"^\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
    _PLAIN_FRAC_RE = re.compile(r"^([+-]?\d+)/([+-]?\d+)$")
    _PI_TERM_RE = re.compile(r"^(.*)\\pi$")
    _BINOM_TEX_RE = re.compile(r"^\\(?:d?binom)\{([^{}]+)\}\{([^{}]+)\}$")
    _BINOM_CALL_RE = re.compile(r"^C\((.+),(.+)\)$")
    _OPEN_INTERVAL_RE = re.compile(r"^\((.+),(.+)\)$")
    _INEQ_INTERVAL_RE = re.compile(r"^(.+)<x<(.+)$")
    _MATRIX_ENV_RE = re.compile(r"^\\begin\{([pb]?matrix)\}(.*)\\end\{\1\}$", re.S)
    _MATRIX_ROW_SPLIT_RE = re.compile(r"\\\\+")
    _ROW_VECTOR_SPLIT_RE = re.compile(r"\s+\\+\s+")
    _SIMPLE_TRIG_PAREN_RE = re.compile(r"^(.*?)(sin|cos|tan)\((\d+)(?:\+(\d+))?\)$")
    _SIMPLE_TRIG_BARE_RE = re.compile(r"^(.*?)(sin|cos|tan)(\d+)$")
    _BOOLEAN_EQUIVS = {"yes": "yes", "true": "yes", "no": "no", "false": "no"}
    _SUBSTITUTIONS = [
        ("an ", ""),
        ("a ", ""),
        (".$", "$"),
        ("\\$", ""),
        (r"\ ", ""),
        (" ", ""),
        ("mbox", "text"),
        (",\\text{and}", ","),
        ("\\text{and}", ","),
        ("\\text{m}", "\\text{}"),
    ]
    _REMOVED_EXPRESSIONS = [
        "square",
        "ways",
        "integers",
        "dollars",
        "mph",
        "inches",
        "hours",
        "km",
        "units",
        "\\ldots",
        "sue",
        "points",
        "feet",
        "minutes",
        "digits",
        "cents",
        "degrees",
        "cm",
        "gm",
        "pounds",
        "meters",
        "meals",
        "edges",
        "students",
        "childrentickets",
        "multiples",
        "\\text{s}",
        "\\text{.}",
        "\\text{\ns}",
        "\\text{}^2",
        "\\text{}^3",
        "\\text{\n}",
        "\\text{}",
        r"\mathrm{th}",
        r"^\circ",
        r"^{\circ}",
        r"\;",
        r",\!",
        "{,}",
        '"',
        "\\dots",
    ]

    @staticmethod
    def last_boxed_only_string(string: str) -> str | None:
        idx = string.rfind("\\boxed{")
        if idx < 0:
            return None

        i = idx
        right_brace_idx = None
        num_left_braces_open = 0
        while i < len(string):
            if string[i] == "{":
                num_left_braces_open += 1
            if string[i] == "}":
                num_left_braces_open -= 1
                if num_left_braces_open == 0:
                    right_brace_idx = i
                    break
            i += 1
        return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None

    @staticmethod
    def remove_boxed(s: str) -> str:
        left = "\\boxed{"
        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]

    @classmethod
    def normalize_final_answer(cls, final_answer: str) -> str:
        final_answer = final_answer.split("=")[-1]
        for before, after in cls._SUBSTITUTIONS:
            final_answer = final_answer.replace(before, after)
        for expr in cls._REMOVED_EXPRESSIONS:
            final_answer = final_answer.replace(expr, "")

        final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
        final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
        final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
        final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
        final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)
        final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
        final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
        final_answer = final_answer.replace("$", "")
        if final_answer.replace(",", "").isdigit():
            final_answer = final_answer.replace(",", "")
        return final_answer.strip()

    @staticmethod
    def _fix_fracs(string: str) -> str:
        substrs = string.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            substrs = substrs[1:]
            for substr in substrs:
                new_str += "\\frac"
                if substr[0] == "{":
                    new_str += substr
                else:
                    try:
                        assert len(substr) >= 2
                    except Exception:
                        return string
                    a = substr[0]
                    b = substr[1]
                    if b != "{":
                        post_substr = substr[2:] if len(substr) > 2 else ""
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        post_substr = substr[2:] if len(substr) > 2 else ""
                        new_str += "{" + a + "}" + b + post_substr
        return new_str

    @staticmethod
    def _fix_a_slash_b(string: str) -> str:
        if len(string.split("/")) != 2:
            return string
        a = string.split("/")[0]
        b = string.split("/")[1]
        try:
            a = int(a)
            b = int(b)
            assert string == f"{a}/{b}"
            return f"\\frac{{{a}}}{{{b}}}"
        except Exception:
            return string

    @staticmethod
    def _remove_right_units(string: str) -> str:
        if "\\text{ " in string:
            splits = string.split("\\text{ ")
            assert len(splits) == 2
            return splits[0]
        return string

    @staticmethod
    def _fix_sqrt(string: str) -> str:
        if "\\sqrt" not in string:
            return string
        splits = string.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                a = split[0]
                new_substr = "\\sqrt{" + a + "}" + split[1:]
            else:
                new_substr = "\\sqrt" + split
            new_string += new_substr
        return new_string

    @classmethod
    def strip_string(cls, string: str) -> str:
        string = string.replace("\n", "")
        string = string.replace("\\!", "")
        string = string.replace("\\\\", "\\")
        string = string.replace("tfrac", "frac")
        string = string.replace("dfrac", "frac")
        string = string.replace("\\left", "")
        string = string.replace("\\right", "")
        string = string.replace("^{\\circ}", "")
        string = string.replace("^\\circ", "")
        string = string.replace("\\$", "")
        string = cls._remove_right_units(string)
        string = string.replace("\\\\%", "")
        string = string.replace("\\%", "")
        string = string.replace(" .", " 0.")
        string = string.replace("{.", "{0.")
        if len(string) == 0:
            return string
        if string[0] == ".":
            string = "0" + string
        if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
        string = cls._fix_sqrt(string)
        string = string.replace(" ", "")
        string = cls._fix_fracs(string)
        if string == "0.5":
            string = "\\frac{1}{2}"
        string = cls._fix_a_slash_b(string)
        return string

    @classmethod
    def is_equiv(cls, str1: str | None, str2: str | None) -> bool:
        if str1 is None and str2 is None:
            return True
        if str1 is None or str2 is None:
            return False
        try:
            return cls.strip_string(str1) == cls.strip_string(str2)
        except Exception:
            return str1 == str2

    @functools.lru_cache(maxsize=16384)
    def _strip_trailing_punctuation(self, value: str) -> str:
        value = value.strip()
        while value and value[-1] in {".", "。", ",", "，", ";", "；", ":"}:
            value = value[:-1].rstrip()
        return value

    @functools.lru_cache(maxsize=16384)
    def _strip_math_wrappers(self, value: str) -> str:
        value = value.strip()
        wrappers = [("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")]
        changed = True
        while changed:
            changed = False
            for left, right in wrappers:
                if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
                    value = value[len(left) : -len(right)].strip()
                    changed = True
                    break
        return value

    @functools.lru_cache(maxsize=16384)
    def _unwrap_boxed(self, value: str) -> str:
        boxed = self.last_boxed_only_string(value)
        if boxed:
            try:
                return self.remove_boxed(boxed).strip()
            except Exception:
                pass
        return value

    @functools.lru_cache(maxsize=16384)
    def _basic_clean_input(self, value: str) -> str:
        value = (value or "").strip()
        if not value:
            return ""
        value = self._unwrap_boxed(value)
        value = self._strip_math_wrappers(value)
        value = self._strip_trailing_punctuation(value)
        if value.startswith("$") and value.endswith("$") and len(value) >= 2:
            value = value[1:-1].strip()
        if value.replace(",", "").isdigit():
            value = value.replace(",", "")
        return value

    @functools.lru_cache(maxsize=16384)
    def _canonicalize_equiv_input(self, value: str) -> str:
        cleaned = self._basic_clean_input(value)
        if not cleaned:
            return ""
        return self._strip_trailing_punctuation(self.normalize_final_answer(cleaned))

    @functools.lru_cache(maxsize=16384)
    def _parse_boolean_text(self, value: str) -> str | None:
        cleaned = self._strip_trailing_punctuation(self._basic_clean_input(value)).lower()
        if not cleaned:
            return None
        if self._BOOLEAN_RE.fullmatch(cleaned):
            return self._BOOLEAN_EQUIVS[cleaned]
        return None

    @functools.lru_cache(maxsize=16384)
    def _parse_base_notation(self, value: str) -> str | None:
        cleaned = self._strip_trailing_punctuation(self._basic_clean_input(value))
        match = self._BASE_NOTATION_RE.fullmatch(cleaned)
        if not match:
            return None
        digits, base_text = match.groups()
        try:
            base = int(base_text)
        except Exception:
            return None
        if not 2 <= base <= 36:
            return None
        try:
            return str(int(digits, base))
        except Exception:
            return None

    @functools.lru_cache(maxsize=16384)
    def _parse_scalar_key(self, value: str) -> tuple[str, str] | None:
        boolean_value = self._parse_boolean_text(value)
        if boolean_value is not None:
            return ("bool", boolean_value)
        base_value = self._parse_base_notation(value)
        cleaned = base_value if base_value is not None else self._basic_clean_input(value)
        scalar_text = cleaned.replace(",", "")
        if self._SCALAR_RE.fullmatch(scalar_text):
            return ("scalar", scalar_text)
        return None

    @staticmethod
    def _split_top_level_commas(value: str) -> list[str]:
        parts = []
        start = 0
        depth = 0
        matching = {"(": ")", "[": "]", "{": "}"}
        closing = set(matching.values())
        for idx, char in enumerate(value):
            if char in matching:
                depth += 1
            elif char in closing:
                depth = max(depth - 1, 0)
            elif char == "," and depth == 0:
                parts.append(value[start:idx].strip())
                start = idx + 1
        parts.append(value[start:].strip())
        return parts

    @staticmethod
    def _is_single_balanced_wrapper(value: str) -> bool:
        if len(value) < 2:
            return False
        pairs = {"(": ")", "[": "]", "{": "}"}
        opener = value[0]
        closer = value[-1]
        if pairs.get(opener) != closer:
            return False
        depth = 0
        for idx, char in enumerate(value):
            if char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth < 0:
                    return False
                if depth == 0 and idx != len(value) - 1:
                    return False
        return depth == 0

    @functools.lru_cache(maxsize=8192)
    def _parse_structured_answer(self, value: str) -> tuple[str, tuple[str, ...]] | None:
        cleaned = self._strip_trailing_punctuation(self._basic_clean_input(value))
        if len(cleaned) < 2 or not self._is_single_balanced_wrapper(cleaned):
            return None
        opener = cleaned[0]
        inner = cleaned[1:-1].strip()
        if not inner:
            return None
        items = tuple(item for item in self._split_top_level_commas(inner) if item)
        if len(items) < 2:
            return None
        return opener, items

    @functools.lru_cache(maxsize=16384)
    def _normalize_pattern_input(self, value: str) -> str:
        normalized = self._canonicalize_equiv_input(value)
        normalized = normalized.replace("π", r"\pi")
        normalized = normalized.replace(r"\dfrac", r"\frac")
        normalized = normalized.replace(r"\tfrac", r"\frac")
        normalized = normalized.replace(r"\left", "")
        normalized = normalized.replace(r"\right", "")
        normalized = normalized.replace(" ", "")
        return normalized

    @functools.lru_cache(maxsize=16384)
    def _parse_fraction_value(self, value: str) -> Fraction | None:
        normalized = self._normalize_pattern_input(value)
        if not normalized:
            return None
        if re.fullmatch(r"[+-]?\d+", normalized):
            return Fraction(int(normalized), 1)
        if re.fullmatch(r"[+-]?\d+\.\d+", normalized):
            return Fraction(normalized)
        latex_match = self._LATEX_FRAC_RE.fullmatch(normalized)
        if latex_match:
            numerator, denominator = latex_match.groups()
            denominator_int = int(denominator)
            if denominator_int == 0:
                return None
            return Fraction(int(numerator), denominator_int)
        plain_match = self._PLAIN_FRAC_RE.fullmatch(normalized)
        if plain_match:
            numerator, denominator = plain_match.groups()
            denominator_int = int(denominator)
            if denominator_int == 0:
                return None
            return Fraction(int(numerator), denominator_int)
        return None

    @functools.lru_cache(maxsize=16384)
    def _parse_pi_multiplier(self, value: str) -> Fraction | None:
        normalized = self._normalize_pattern_input(value).replace(r"\cdot", "").replace("*", "")
        if r"\pi" not in normalized:
            return None
        if normalized == r"\pi":
            return Fraction(1, 1)
        match = self._PI_TERM_RE.fullmatch(normalized)
        if not match:
            return None
        coefficient = match.group(1)
        if not coefficient:
            return Fraction(1, 1)
        return self._parse_fraction_value(coefficient)

    @functools.lru_cache(maxsize=16384)
    def _parse_binomial_notation(self, value: str) -> tuple[str, str] | None:
        normalized = self._normalize_pattern_input(value).replace(r"\dbinom", r"\binom")
        tex_match = self._BINOM_TEX_RE.fullmatch(normalized)
        if tex_match:
            left, right = tex_match.groups()
            return self._normalize_pattern_input(left), self._normalize_pattern_input(right)
        call_match = self._BINOM_CALL_RE.fullmatch(normalized)
        if call_match:
            left, right = call_match.groups()
            return self._normalize_pattern_input(left), self._normalize_pattern_input(right)
        return None

    @functools.lru_cache(maxsize=16384)
    def _parse_open_interval(self, value: str) -> tuple[str, str] | None:
        normalized = self._normalize_pattern_input(value)
        inequality_match = self._INEQ_INTERVAL_RE.fullmatch(normalized)
        if inequality_match:
            left, right = inequality_match.groups()
            return self._normalize_pattern_input(left), self._normalize_pattern_input(right)
        interval_match = self._OPEN_INTERVAL_RE.fullmatch(normalized)
        if interval_match:
            left, right = interval_match.groups()
            return self._normalize_pattern_input(left), self._normalize_pattern_input(right)
        return None

    @functools.lru_cache(maxsize=16384)
    def _parse_simple_trig(self, value: str) -> tuple[str, str, int] | None:
        normalized = self._normalize_pattern_input(value)
        normalized = normalized.replace(r"^{\circ}", "").replace(r"^\circ", "").replace("°", "")
        paren_match = self._SIMPLE_TRIG_PAREN_RE.fullmatch(normalized)
        if paren_match:
            coefficient, fn_name, angle_a, angle_b = paren_match.groups()
            total_angle = int(angle_a) + (int(angle_b) if angle_b is not None else 0)
            return coefficient, fn_name, total_angle
        bare_match = self._SIMPLE_TRIG_BARE_RE.fullmatch(normalized)
        if bare_match:
            coefficient, fn_name, angle = bare_match.groups()
            return coefficient, fn_name, int(angle)
        return None

    @functools.lru_cache(maxsize=16384)
    def _parse_matrix_like(self, value: str) -> tuple[str, ...] | None:
        cleaned = self._basic_clean_input(value)
        if not cleaned:
            return None
        matrix_match = self._MATRIX_ENV_RE.fullmatch(cleaned)
        if matrix_match:
            rows = tuple(row.strip() for row in self._MATRIX_ROW_SPLIT_RE.split(matrix_match.group(2)) if row.strip())
            return rows if len(rows) >= 2 else None
        if cleaned.startswith("(") and cleaned.endswith(")") and "," not in cleaned:
            inner = cleaned[1:-1].strip()
            rows = tuple(row.strip() for row in self._ROW_VECTOR_SPLIT_RE.split(inner) if row.strip())
            return rows if len(rows) >= 2 else None
        return None

    @functools.lru_cache(maxsize=16384)
    def _extract_boxed_candidates(self, solution_str: str) -> tuple[str, ...]:
        if not solution_str:
            return ()
        return tuple(match.group(1).strip() for match in self._BOXED_CANDIDATE_RE.finditer(solution_str))

    def _atomic_match(self, pred: str, gt: str) -> bool:
        pred_clean = self._basic_clean_input(pred)
        gt_clean = self._basic_clean_input(gt)
        if not pred_clean or not gt_clean:
            return False
        if pred_clean == gt_clean:
            return True
        pred_scalar = self._parse_scalar_key(pred_clean)
        gt_scalar = self._parse_scalar_key(gt_clean)
        if pred_scalar is not None and gt_scalar is not None:
            return pred_scalar == gt_scalar
        pred_norm = self._canonicalize_equiv_input(pred_clean)
        gt_norm = self._canonicalize_equiv_input(gt_clean)
        if pred_norm == gt_norm:
            return True
        if self.is_equiv(pred_norm, gt_norm):
            return True
        try:
            return self.strip_string(pred_norm) == self.strip_string(gt_norm)
        except Exception:
            return False

    def _structured_match(self, pred: str, gt: str) -> bool:
        pred_struct = self._parse_structured_answer(pred)
        gt_struct = self._parse_structured_answer(gt)
        if pred_struct is None or gt_struct is None:
            return False
        pred_open, pred_items = pred_struct
        gt_open, gt_items = gt_struct
        if pred_open != gt_open or len(pred_items) != len(gt_items):
            return False
        if pred_open == "{":
            remaining = list(gt_items)
            for pred_item in pred_items:
                matched = False
                for idx, gt_item in enumerate(remaining):
                    if self._atomic_match(pred_item, gt_item):
                        remaining.pop(idx)
                        matched = True
                        break
                if not matched:
                    return False
            return not remaining
        return all(self._atomic_match(pred_item, gt_item) for pred_item, gt_item in zip(pred_items, gt_items))

    def _rule_based_match(self, pred: str, gt: str) -> bool:
        pred_fraction = self._parse_fraction_value(pred)
        gt_fraction = self._parse_fraction_value(gt)
        if pred_fraction is not None and gt_fraction is not None and pred_fraction == gt_fraction:
            return True

        pred_pi = self._parse_pi_multiplier(pred)
        gt_pi = self._parse_pi_multiplier(gt)
        if pred_pi is not None and gt_pi is not None and pred_pi == gt_pi:
            return True

        pred_binom = self._parse_binomial_notation(pred)
        gt_binom = self._parse_binomial_notation(gt)
        if pred_binom is not None and gt_binom is not None and pred_binom == gt_binom:
            return True

        pred_interval = self._parse_open_interval(pred)
        gt_interval = self._parse_open_interval(gt)
        if pred_interval is not None and gt_interval is not None and pred_interval == gt_interval:
            return True

        pred_trig = self._parse_simple_trig(pred)
        gt_trig = self._parse_simple_trig(gt)
        if pred_trig is not None and gt_trig is not None and pred_trig == gt_trig:
            return True

        pred_matrix = self._parse_matrix_like(pred)
        gt_matrix = self._parse_matrix_like(gt)
        if pred_matrix is not None and gt_matrix is not None and len(pred_matrix) == len(gt_matrix):
            if all(self._atomic_match(pred_item, gt_item) for pred_item, gt_item in zip(pred_matrix, gt_matrix)):
                return True

        pred_mul = self._normalize_pattern_input(pred).replace(r"\cdot", "").replace("*", "")
        gt_mul = self._normalize_pattern_input(gt).replace(r"\cdot", "").replace("*", "")
        if pred_mul and gt_mul and pred_mul == gt_mul:
            return True

        return False

    def _answers_match(self, pred: str, gt: str) -> bool:
        return self._atomic_match(pred, gt) or self._structured_match(pred, gt) or self._rule_based_match(pred, gt)

    def _looks_like_scalar_tail(self, value: str) -> bool:
        cleaned = self._strip_trailing_punctuation(value.strip())
        return self._parse_scalar_key(cleaned) is not None

    def _looks_like_structured_tail(self, value: str) -> bool:
        return self._parse_structured_answer(value.strip()) is not None

    @functools.lru_cache(maxsize=16384)
    def _is_trivial_final_answer_candidate(self, value: str) -> bool:
        cleaned = self._strip_trailing_punctuation((value or "").strip())
        if not cleaned:
            return True
        return re.fullmatch(r"[$*\\\\\\[\\]\\(\\)\\s]+", cleaned) is not None

    @functools.lru_cache(maxsize=16384)
    def _extract_candidate(self, solution_str: str) -> str | None:
        if not solution_str:
            return None
        boxed = self.last_boxed_only_string(solution_str)
        if boxed:
            try:
                return self.remove_boxed(boxed).strip()
            except Exception:
                pass
        matches = list(self._FINAL_ANSWER_RE.finditer(solution_str))
        for match in reversed(matches):
            candidate = match.group(1).strip()
            if not self._is_trivial_final_answer_candidate(candidate):
                return candidate
        lines = [line.strip() for line in solution_str.splitlines() if line.strip()]
        if not lines:
            return None
        tail = lines[-1]
        if self._looks_like_scalar_tail(tail) or self._looks_like_structured_tail(tail):
            return tail
        return None

    @staticmethod
    def _ordered_unique_candidates(candidates: list[str]) -> tuple[str, ...]:
        seen = set()
        ordered = []
        for candidate in candidates:
            candidate = (candidate or "").strip()
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            ordered.append(candidate)
        return tuple(ordered)

    def _candidate_variants(self, solution_str: str) -> tuple[str, ...]:
        candidates: list[str] = []
        primary_candidate = self._extract_candidate(solution_str)
        if primary_candidate is not None:
            candidates.append(primary_candidate)
        boxed_candidates = list(self._extract_boxed_candidates(solution_str))
        candidates.extend(boxed_candidates)
        if len(boxed_candidates) >= 2:
            candidates.append(f"({', '.join(boxed_candidates)})")
            candidates.append(", ".join(boxed_candidates))
        return self._ordered_unique_candidates(candidates)

    def compute_score(self, data_source: str, solution_str: str, ground_truth: str, extra_info: dict | None = None, **kwargs):
        candidates = self._candidate_variants(solution_str or "")
        if not candidates:
            return {"score": 0.0, "acc": False, "pred": None}
        matched_candidate = None
        for candidate in candidates:
            if self._answers_match(candidate, ground_truth or ""):
                matched_candidate = candidate
                break
        pred_source = matched_candidate if matched_candidate is not None else candidates[0]
        pred = self._canonicalize_equiv_input(pred_source)
        return {"score": 1.0 if matched_candidate is not None else 0.0, "acc": bool(matched_candidate is not None), "pred": pred}


def load_module(module_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iter_rollout_rows(rollout_dir: str):
    files = sorted(
        [name for name in os.listdir(rollout_dir) if name.endswith(".jsonl")],
        key=lambda name: int(name[:-6]),
    )
    for name in files:
        step = int(name[:-6])
        path = os.path.join(rollout_dir, name)
        with open(path) as f:
            for line in f:
                yield step, json.loads(line)


def last_boxed_answer(text: str) -> str | None:
    matches = list(BOXED_RE.finditer(text))
    return matches[-1].group(1).strip() if matches else None


def phase_name(step: int) -> str:
    if 1 <= step <= 10:
        return "early"
    if 11 <= step <= 30:
        return "mid"
    return "late"


def _legacy_answers_match(reward_mod, pred: str, gt: str) -> bool:
    return bool(reward_mod._atomic_match(pred, gt or "") or reward_mod._structured_match(pred, gt or ""))


def safe_eval_current(reward_mod, output: str, gt: str) -> EvalResult:
    result = reward_mod.compute_score(
        data_source="backtest",
        solution_str=output,
        ground_truth=gt,
        extra_info={},
    )
    return EvalResult(score=float(result["score"]), acc=bool(result["acc"]), pred=result["pred"])


def safe_eval_legacy_current(reward_mod, output: str, gt: str) -> EvalResult:
    candidate = reward_mod._extract_candidate(output or "")
    if candidate is None:
        return EvalResult(score=0.0, acc=False, pred=None)
    pred = reward_mod._canonicalize_equiv_input(candidate)
    acc = _legacy_answers_match(reward_mod, candidate, gt)
    return EvalResult(score=1.0 if acc else 0.0, acc=acc, pred=pred)


def safe_eval_boxed_only(reward_mod, output: str, gt: str) -> EvalResult:
    boxed = reward_mod.last_boxed_only_string(output or "")
    if boxed:
        try:
            candidate = reward_mod.remove_boxed(boxed).strip()
            pred = reward_mod._canonicalize_equiv_input(candidate)
            acc = _legacy_answers_match(reward_mod, candidate, gt)
            return EvalResult(score=1.0 if acc else 0.0, acc=acc, pred=pred)
        except Exception:
            pass
    return EvalResult(score=0.0, acc=False, pred=None)


def safe_eval_boxed_first(reward_mod, output: str, gt: str) -> EvalResult:
    boxed = reward_mod.last_boxed_only_string(output or "")
    if boxed:
        try:
            candidate = reward_mod.remove_boxed(boxed).strip()
            pred = reward_mod._canonicalize_equiv_input(candidate)
            acc = _legacy_answers_match(reward_mod, candidate, gt)
            return EvalResult(score=1.0 if acc else 0.0, acc=acc, pred=pred)
        except Exception:
            pass

    candidate = reward_mod._extract_candidate(output or "")
    if candidate is None:
        return EvalResult(score=0.0, acc=False, pred=None)

    pred = reward_mod._canonicalize_equiv_input(candidate)
    acc = _legacy_answers_match(reward_mod, candidate, gt)
    return EvalResult(score=1.0 if acc else 0.0, acc=acc, pred=pred)


def summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {}

    summary = {
        "n": total,
        "stored_acc": sum(1 for row in rows if row["stored_acc"]) / total,
        "legacy_acc": sum(1 for row in rows if row["legacy_acc"]) / total,
        "enhanced_acc": sum(1 for row in rows if row["enhanced_acc"]) / total,
        "boxed_only_acc": sum(1 for row in rows if row["boxed_only_acc"]) / total,
        "boxed_first_acc": sum(1 for row in rows if row["boxed_first_acc"]) / total,
        "no_boxed_rate": sum(1 for row in rows if not row["has_boxed"]) / total,
        "pred_empty_rate": sum(1 for row in rows if row["stored_pred_empty"]) / total,
        "extractor_bug_rate": sum(1 for row in rows if row["extractor_bug"]) / total,
        "fa_precedence_bug_rate": sum(1 for row in rows if row["fa_precedence_bug"]) / total,
        "midstream_end_rate": sum(1 for row in rows if row["ends_midstream"]) / total,
        "enhanced_uplift_vs_legacy": sum(1 for row in rows if row["enhanced_acc"]) / total
        - sum(1 for row in rows if row["legacy_acc"]) / total,
        "enhanced_uplift_vs_stored": sum(1 for row in rows if row["enhanced_acc"]) / total
        - sum(1 for row in rows if row["stored_acc"]) / total,
    }
    return {key: round(value, 4) if isinstance(value, float) else value for key, value in summary.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--reward-module", required=True)
    parser.add_argument("--show-samples", type=int, default=5)
    args = parser.parse_args()

    try:
        reward_mod = load_module(args.reward_module, "reward_module_backtest")
    except Exception as exc:
        print(f"[warn] Falling back to embedded reward logic because module import failed: {exc}")
        reward_mod = FallbackRewardLogic()

    rows = []
    sample_rows = []
    mismatch_counter = Counter()

    for step, row in iter_rollout_rows(args.rollout_dir):
        output = row["output"]
        gt = row.get("gts")
        stored_pred = row.get("pred")
        has_boxed = "\\boxed{" in output
        boxed_text = last_boxed_answer(output)
        final_answer_match = reward_mod._FINAL_ANSWER_RE.search(output or "")
        final_answer_candidate = final_answer_match.group(1).strip() if final_answer_match else None
        stored_pred_empty = stored_pred is None or (isinstance(stored_pred, str) and not stored_pred.strip())
        ends_midstream = not output.rstrip().endswith(("$$", "}", "]", ")", ".")) and "\\boxed{" not in output

        legacy_current = safe_eval_legacy_current(reward_mod, output, gt)
        current = safe_eval_current(reward_mod, output, gt)
        boxed_only = safe_eval_boxed_only(reward_mod, output, gt)
        boxed_first = safe_eval_boxed_first(reward_mod, output, gt)

        boxed_matches_gt = bool(boxed_only.acc)
        extractor_bug = (not legacy_current.acc) and boxed_matches_gt
        fa_precedence_bug = (
            extractor_bug
            and final_answer_candidate is not None
            and boxed_text is not None
            and final_answer_candidate != boxed_text
        )

        if (row.get("score"), row.get("acc"), row.get("pred")) != (legacy_current.score, legacy_current.acc, legacy_current.pred):
            mismatch_counter["stored_vs_recomputed_legacy"] += 1
        if (row.get("score"), row.get("acc"), row.get("pred")) != (current.score, current.acc, current.pred):
            mismatch_counter["stored_vs_recomputed_enhanced"] += 1

        record = {
            "step": step,
            "phase": phase_name(step),
            "stored_acc": bool(row.get("acc")),
            "legacy_acc": legacy_current.acc,
            "enhanced_acc": current.acc,
            "boxed_only_acc": boxed_only.acc,
            "boxed_first_acc": boxed_first.acc,
            "has_boxed": has_boxed,
            "stored_pred_empty": stored_pred_empty,
            "extractor_bug": extractor_bug,
            "fa_precedence_bug": fa_precedence_bug,
            "ends_midstream": ends_midstream,
            "final_answer_candidate": final_answer_candidate,
            "boxed_text": boxed_text,
            "gt": gt,
            "stored_pred": stored_pred,
            "legacy_pred": legacy_current.pred,
            "enhanced_pred": current.pred,
            "output_tail": output[-160:].replace("\n", " "),
            "question": re.search(r"user\n(.*?)\nassistant\n?$", row["input"], re.S).group(1).strip().replace("\n", " "),
        }
        rows.append(record)

        if extractor_bug and len(sample_rows) < args.show_samples:
            sample_rows.append(record)

    by_phase = defaultdict(list)
    by_step = defaultdict(list)
    for row in rows:
        by_phase[row["phase"]].append(row)
        by_step[row["step"]].append(row)

    print("=== Aggregate ===")
    print(json.dumps(summarize_bucket(rows), ensure_ascii=False, indent=2))

    print("\n=== By Phase ===")
    for phase in ["early", "mid", "late"]:
        print(f"{phase}:")
        print(json.dumps(summarize_bucket(by_phase[phase]), ensure_ascii=False, indent=2))

    print("\n=== Top Step Deltas (enhanced - legacy) ===")
    deltas = []
    for step, items in sorted(by_step.items()):
        legacy_acc = sum(1 for item in items if item["legacy_acc"]) / len(items)
        enhanced_acc = sum(1 for item in items if item["enhanced_acc"]) / len(items)
        deltas.append((enhanced_acc - legacy_acc, step, legacy_acc, enhanced_acc))
    for delta, step, legacy_acc, enhanced_acc in sorted(deltas, reverse=True)[:10]:
        print(
            json.dumps(
                {
                    "step": step,
                    "legacy_acc": round(legacy_acc, 4),
                    "enhanced_acc": round(enhanced_acc, 4),
                    "delta": round(delta, 4),
                },
                ensure_ascii=False,
            )
        )

    print("\n=== Recompute Check ===")
    print(json.dumps(dict(mismatch_counter), ensure_ascii=False, indent=2))

    if sample_rows:
        print("\n=== Extractor Bug Samples ===")
        for sample in sample_rows:
            print(json.dumps(sample, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
