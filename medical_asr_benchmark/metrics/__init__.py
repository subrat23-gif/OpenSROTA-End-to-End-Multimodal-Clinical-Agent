"""
All metrics in one place for clean imports.

Usage:
    from medical_asr_benchmark.metrics import compute_all_metrics
    scores = compute_all_metrics(reference, hypothesis, audio_duration, inference_time, vocab)
"""

import time
import re
from collections import Counter
import jiwer
import numpy as np


# ---------------------------------------------------------------------------
# Text normalisation
# Applied to both reference and hypothesis before any metric computation.
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Uppercase, strip punctuation, collapse whitespace."""
    text = str(text).upper()
    text = re.sub(r"[^A-Z0-9 ']", ' ', text)  # keep apostrophes for contractions
    return ' '.join(text.split())


# Latency Metrics
# ---------------------------------------------------------------------------

def calculate_latency(inference_time: float) -> float:
    """
    Raw latency in seconds for a single sample.
    """
    return float(inference_time)


def calculate_latency_per_word(
    inference_time: float,
    hypothesis: str,
) -> float:
    """
    Seconds per generated word.

    Lower is better.
    """

    words = len(hypothesis.split())

    if words == 0:
        return 0.0

    return inference_time / words


# ---------------------------------------------------------------------------
# Dataset-level aggregation metrics
# ---------------------------------------------------------------------------

def average_latency(latencies: list[float]) -> float:
    """
    Mean latency across all samples.
    """
    if not latencies:
        return 0.0
    return float(np.mean(latencies))


def median_latency(latencies: list[float]) -> float:
    """
    Median latency across all samples.
    """
    if not latencies:
        return 0.0
    return float(np.median(latencies))


def p95_latency(latencies: list[float]) -> float:
    """
    95th percentile latency.

    95% of requests finish faster than this.
    """
    if not latencies:
        return 0.0
    return float(np.percentile(latencies, 95))


# ---------------------------------------------------------------------------
# WER — Word Error Rate
# Primary accuracy metric for ASR evaluation.
# Formula: (Substitutions + Deletions + Insertions) / N_reference_words
# ---------------------------------------------------------------------------
def calculate_wer(reference: str, hypothesis: str) -> float:
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.wer(ref, hyp)


# ---------------------------------------------------------------------------
# CER — Character Error Rate
# Same as WER but at character level. Better for short medical codes.
# ---------------------------------------------------------------------------
def calculate_cer(reference: str, hypothesis: str) -> float:
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.cer(ref, hyp)


# ---------------------------------------------------------------------------
# RTF — Real-Time Factor
# RTF = inference_time / audio_duration
# RTF < 1.0  = faster than real-time (required for live transcription)
# RTF < 0.3  = comfortably real-time with headroom
# ---------------------------------------------------------------------------
def calculate_rtf(inference_time: float, audio_duration: float) -> float:
    if audio_duration <= 0:
        return 0.0
    return inference_time / audio_duration


# ---------------------------------------------------------------------------
# MC-WER — Medical-term-focused WER
# Filters both reference and hypothesis to only medical vocabulary words,
# then computes WER on that subset.
# WHY: A model can have low overall WER but high error rate on medical terms.
# MC-WER isolates that failure mode.
# ---------------------------------------------------------------------------
def calculate_mc_wer(reference: str, hypothesis: str, vocab: set) -> float:
    ref_filtered = ' '.join(w for w in normalise(reference).split() if w in vocab)
    hyp_filtered = ' '.join(w for w in normalise(hypothesis).split() if w in vocab)

    if not ref_filtered and not hyp_filtered:
        return 0.0   # No medical terms in either — not applicable
    if not ref_filtered:
        return 1.0   # Reference has no medical terms but hypothesis does — suspicious
    if not hyp_filtered:
        return 1.0   # Missed all medical terms

    return jiwer.wer(ref_filtered, hyp_filtered)


# ---------------------------------------------------------------------------
# Medical Term Accuracy
# Simple set-overlap metric: what fraction of reference medical terms
# appear anywhere in the hypothesis?
# Less strict than MC-WER (doesn't penalise ordering or extra insertions).
# ---------------------------------------------------------------------------
def calculate_medical_term_accuracy(reference: str, hypothesis: str, vocab: set) -> float:
    ref_terms = set(w for w in normalise(reference).split() if w in vocab)
    if not ref_terms:
        return 1.0  # No medical terms in reference — vacuously perfect
    hyp_terms = set(w for w in normalise(hypothesis).split() if w in vocab)
    return len(ref_terms & hyp_terms) / len(ref_terms)


# ---------------------------------------------------------------------------
# Build medical vocabulary from dataset transcripts
# Heuristic: words that appear in medical datasets but not in LibriSpeech
# are likely medical terms. We also filter by minimum frequency.
# ---------------------------------------------------------------------------
def build_medical_vocab(all_samples: list, min_freq: int = 2) -> set:
    """
    Build a pseudo-medical vocabulary from dataset transcripts.

    Method:
    1. Collect all words from medical datasets (non-LibriSpeech)
    2. Keep words that appear >= min_freq times
    3. Keep words with >= 5 characters (filters out common short words)
    4. Keep top 2000 by frequency

    This is a bootstrap vocabulary — for production, use a curated
    medical vocabulary (UMLS, RxNorm, ICD-10 term list).
    """
    medical_text = ' '.join(
        s['transcript'] for s in all_samples
        if 'libri' not in s.get('dataset_name', '').lower()
    )
    words = re.findall(r'\b[A-Z0-9]+\b', medical_text.upper())
    freq = Counter(words)
    vocab = {w for w, c in freq.most_common(2000) if c >= min_freq}
    return vocab

def calculate_words_per_second(inference_time: float, hypothesis: str,) -> float:

    if inference_time <= 0:
        return 0.0

    words = len(hypothesis.split())

    return words / inference_time

# ---------------------------------------------------------------------------
# Convenience: compute all metrics in one call
# ---------------------------------------------------------------------------
def compute_all_metrics(
    reference,
    hypothesis,
    audio_duration,
    inference_time,
    vocab,
):
    return {
        'wer': calculate_wer(reference, hypothesis),
        'cer': calculate_cer(reference, hypothesis),
        'rtf': calculate_rtf(inference_time, audio_duration),
        'mc_wer': calculate_mc_wer(reference, hypothesis, vocab),
        'term_acc': calculate_medical_term_accuracy(reference, hypothesis, vocab),
        'latency': calculate_latency(inference_time),
        'latency_per_word': calculate_latency_per_word(inference_time,hypothesis,),
        'words_per_second': calculate_words_per_second(inference_time,hypothesis,),
    }
