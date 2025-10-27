"""Utilities for parsing narrative scripts into structured beats."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict
from typing import Callable, Iterable, List, Optional

try:  # pragma: no cover - optional dependency
    import spacy
except Exception:  # pragma: no cover - safety fallback
    spacy = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from transformers import pipeline
except Exception:  # pragma: no cover - safety fallback
    pipeline = None  # type: ignore


LOGGER = logging.getLogger(__name__)


@dataclass
class Beat:
    """A single beat (scene) in a narrative script."""

    index: int
    title: str
    text: str
    key_phrases: List[str]
    sentiment: float

    def to_dict(self) -> dict:
        """Serialize the beat as a JSON-friendly dictionary."""

        return asdict(self)


class _SentimentAnalyzer:
    """Wrapper that encapsulates the active sentiment implementation."""

    def __init__(self) -> None:
        self._analyzer: Optional[Callable[[str], float]] = None
        self._initialise()

    def _initialise(self) -> None:
        if pipeline is not None:
            try:  # pragma: no cover - relies on external model download
                hf_pipeline = pipeline("sentiment-analysis")
            except Exception as exc:  # pragma: no cover - model download failure
                LOGGER.warning("Falling back to rule-based sentiment: %s", exc)
            else:
                self._analyzer = self._make_transformer_wrapper(hf_pipeline)
                return

        self._analyzer = self._rule_based_sentiment

    @staticmethod
    def _make_transformer_wrapper(hf_pipeline: Callable[[str], List[dict]]) -> Callable[[str], float]:
        def _call(text: str) -> float:
            result = hf_pipeline(text[:512])  # type: ignore[index]
            if not result:
                return 0.0
            score = result[0].get("score", 0.0)
            label = result[0].get("label", "POSITIVE")
            return score if "POS" in label.upper() else -score

        return _call

    @staticmethod
    def _rule_based_sentiment(text: str) -> float:
        positive_words = {"love", "happy", "joy", "victory", "calm", "relief", "hope"}
        negative_words = {"death", "sad", "anger", "fear", "loss", "pain", "worry"}
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        if not tokens:
            return 0.0
        score = sum(1 for token in tokens if token in positive_words) - sum(
            1 for token in tokens if token in negative_words
        )
        return max(min(score / max(len(tokens), 1), 1.0), -1.0)

    def __call__(self, text: str) -> float:
        if self._analyzer is None:
            self._initialise()
        assert self._analyzer is not None
        return self._analyzer(text)


class _KeyPhraseExtractor:
    """Extract key phrases with spaCy if available, or fall back to heuristics."""

    def __init__(self) -> None:
        self._nlp = None
        if spacy is not None:
            try:  # pragma: no cover - external dependency
                self._nlp = spacy.load("en_core_web_sm")
            except Exception as exc:  # pragma: no cover - model download failure
                LOGGER.warning("Falling back to heuristic key phrase extraction: %s", exc)

    def __call__(self, text: str, limit: int = 5) -> List[str]:
        if self._nlp is None:
            return self._heuristic_key_phrases(text, limit)

        doc = self._nlp(text)
        phrases = {chunk.text.strip() for chunk in doc.noun_chunks if chunk.text.strip()}
        if not phrases:
            phrases = {ent.text.strip() for ent in doc.ents if ent.text.strip()}
        result = sorted(phrases, key=lambda phrase: (-len(phrase), phrase.lower()))
        return result[:limit]

    @staticmethod
    def _heuristic_key_phrases(text: str, limit: int = 5) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        keywords: List[str] = []
        for sentence in sentences:
            words = re.findall(r"[A-Za-z']+", sentence)
            capitalised = [word for word in words if word.istitle()]
            if capitalised:
                keywords.append(" ".join(capitalised))
            elif words:
                keywords.append(words[0])
        deduped: List[str] = []
        for word in keywords:
            if word not in deduped:
                deduped.append(word)
        return deduped[:limit]


_SENTIMENT_ANALYZER = _SentimentAnalyzer()
_KEY_PHRASE_EXTRACTOR = _KeyPhraseExtractor()


def _clean_text(text: str) -> str:
    """Normalise text by removing control characters and trimming whitespace."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u0000-\u001F]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_scenes(text: str) -> List[str]:
    """Split the script into rough scenes using screenplay conventions."""

    scene_headers = re.split(r"(?=^(?:INT\.|EXT\.|INT/EXT\.).*$)", text, flags=re.MULTILINE)
    if len(scene_headers) > 1:
        return [segment.strip() for segment in scene_headers if segment.strip()]

    segments = re.split(r"\n\n+", text)
    return [segment.strip() for segment in segments if segment.strip()]


def parse_script(raw_text: str) -> List[Beat]:
    """Parse raw script text into a sequence of beats."""

    text = _clean_text(raw_text)
    if not text:
        return []

    scenes = _split_into_scenes(text)
    beats: List[Beat] = []
    for index, scene in enumerate(scenes, start=1):
        title = _derive_scene_title(scene, index)
        key_phrases = _KEY_PHRASE_EXTRACTOR(scene)
        sentiment_score = _SENTIMENT_ANALYZER(scene)
        beats.append(
            Beat(
                index=index,
                title=title,
                text=scene,
                key_phrases=key_phrases,
                sentiment=round(sentiment_score, 4),
            )
        )
    return beats


def _derive_scene_title(scene: str, index: int) -> str:
    match = re.match(r"^(.*?)(?:\n|$)", scene)
    if match:
        title = match.group(1).strip()
        if title:
            return title
    return f"Scene {index}"


def beats_to_json(beats: Iterable[Beat]) -> List[dict]:
    """Convert an iterable of beats to JSON serialisable structures."""

    return [beat.to_dict() for beat in beats]


__all__ = ["Beat", "parse_script", "beats_to_json"]
