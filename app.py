import gc
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import opencc
from PIL import Image

import voxcpm

os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


class PresenterError(Exception):
    """An expected processing failure; the caller decides how to display it."""


_OPENCC_S2TWP = opencc.OpenCC("s2twp")

OUTPUTS_DIR = Path.cwd() / "outputs"


MAX_REFERENCE_AUDIO_SECONDS = 45.0
REFERENCE_AUDIO_SAMPLE_TEXT = (
    "歡迎使用 AI 簡報工具。這段建議錄音稿可以幫助你提供聲音範例，讓系統使用你的音色產生簡報旁白。"
    "操作流程很簡單：先上傳簡報，再提供參考音訊，以及與錄音內容一致的逐字稿。"
    "系統會為簡報產生語音旁白，並搭配與語音自動對齊的字幕。"
    "讓觀眾在觀看投影片的同時，也能透過旁白與同步字幕，更清楚地掌握簡報重點。"
)
PPTX_EXPORT_WIDTH = 1920
PPTX_EXPORT_HEIGHT = 1080
PPTX_VIDEO_FPS = 30
PPTX_DEFAULT_PAUSE_SECONDS = 0.5
PPTX_EMPTY_SLIDE_SECONDS = 1.5
PPTX_DEFAULT_AUDIO_SR = 24000
PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE = "zh"
PPTX_LANGUAGE_CHOICES = [
    ("中文（Chinese）", "zh"),
    ("英文（English）", "en"),
    ("日文（Japanese）", "ja"),
    ("韓文（Korean）", "ko"),
    ("法文（French）", "fr"),
    ("德文（German）", "de"),
    ("西班牙文（Spanish）", "es"),
    ("義大利文（Italian）", "it"),
    ("葡萄牙文（Portuguese）", "pt"),
    ("俄文（Russian）", "ru"),
]
PPTX_NO_TRANSLATION = ""
PPTX_TRANSLATION_LANGUAGE_CHOICES = [("不翻譯", PPTX_NO_TRANSLATION)] + PPTX_LANGUAGE_CHOICES
PPTX_TRANSLATION_LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
}
PPTX_TRANSLATION_MODEL_ID = "tencent/HY-MT1.5-1.8B"
PPTX_TRANSLATION_MAX_NEW_TOKENS = 1024
PPTX_SUBTITLE_MAX_SECONDS = 5.0
PPTX_SUBTITLE_TEXT_COLOUR = "#FFFFFF"
PPTX_SUBTITLE_OUTLINE_COLOUR = "#000000"
PPTX_SUBTITLE_MAX_CHARS = 24
PPTX_SUBTITLE_MAX_CHARS_SPACED = 42
PPTX_SCRIPT_LANGUAGES = {"latin": "en", "cjk": "zh", "hangul": "ko", "cyrillic": "ru"}
PPTX_LANGUAGE_SCRIPTS = {"zh": "cjk", "ja": "cjk", "ko": "hangul", "ru": "cyrillic"}
_CJK_RANGES = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\u1100-\u11ff"


@dataclass(frozen=True)
class _Slide:
    image_path: Optional[Path]
    notes: str


@dataclass(frozen=True)
class _SlideNarration:
    page_number: int
    image_path: Path
    audio_path: Path
    text: str
    duration_seconds: float
    offset_seconds: float


class _CharTiming(TypedDict):
    start: float
    end: float
    score: float


class _PendingTranscriptUnit(TypedDict):
    start: Optional[float]
    end: Optional[float]
    length: int
    text_start: int
    text_end: int


class _TranscriptUnit(TypedDict):
    start: float
    end: float
    text_start: int
    text_end: int


INTRO_TEXT = """
# AI Slide Presenter

<div style="font-size: 0.8rem; color: #666; margin-top: -0.5rem;">
Made by Yu-Jie Li · Powered by VoxCPM2 · WhisperX · HY-MT
</div>

自動擷取每頁投影片截圖與備忘稿，將備忘稿轉成旁白，並在換頁前後加入短暫停頓。
"""

_CUSTOM_CSS = """
/* Toggle switch style */
.switch-toggle {
    padding: 8px 12px;
    border-radius: 8px;
    background: var(--block-background-fill);
}

.switch-toggle input[type="checkbox"] {
    appearance: none;
    -webkit-appearance: none;
    width: 44px;
    height: 24px;
    background: #ccc;
    border-radius: 12px;
    position: relative;
    cursor: pointer;
    transition: background 0.3s ease;
    flex-shrink: 0;
}

.switch-toggle input[type="checkbox"]::after {
    content: "";
    position: absolute;
    top: 2px;
    left: 2px;
    width: 20px;
    height: 20px;
    background: white;
    border-radius: 50%;
    transition: transform 0.3s ease;
    box-shadow: 0 1px 3px rgba(0,0,0,0.2);
}

.switch-toggle input[type="checkbox"]:checked {
    background: var(--color-accent);
}

.switch-toggle input[type="checkbox"]:checked::after {
    transform: translateX(20px);
}
"""

_APP_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="gray",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"],
)


def _trim_reference_audio_if_needed(audio_path: str) -> Tuple[str, bool]:
    try:
        info = sf.info(audio_path)
    except Exception as exc:
        logger.warning("Could not inspect reference audio duration: %s", exc)
        return audio_path, False

    if not info.samplerate or not info.frames:
        return audio_path, False

    duration = info.frames / info.samplerate
    if duration <= MAX_REFERENCE_AUDIO_SECONDS:
        return audio_path, False

    max_frames = int(MAX_REFERENCE_AUDIO_SECONDS * info.samplerate)
    logger.info(
        "Reference audio is %.2fs; truncating to %.0fs.",
        duration,
        MAX_REFERENCE_AUDIO_SECONDS,
    )

    with sf.SoundFile(audio_path) as source:
        audio_data = source.read(frames=max_frames, always_2d=True)
        samplerate = source.samplerate

    with tempfile.NamedTemporaryFile(prefix="voxcpm_ref_", suffix=".wav", delete=False) as temp_file:
        trimmed_path = temp_file.name

    try:
        sf.write(trimmed_path, audio_data, samplerate)
    except BaseException:
        _cleanup_temp_audio(trimmed_path, True)
        raise
    return trimmed_path, True


def _cleanup_temp_audio(audio_path: str, should_delete: bool) -> None:
    if not should_delete:
        return
    try:
        os.unlink(audio_path)
    except OSError as exc:
        logger.warning("Failed to remove temporary audio file %s: %s", audio_path, exc)


def _find_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    common_path = Path("C:/ffmpeg/bin/ffmpeg.exe")
    if common_path.exists():
        return str(common_path)

    raise PresenterError("找不到 ffmpeg，請先安裝 ffmpeg，或把 ffmpeg.exe 加到 PATH。")


def _run_ffmpeg(args: List[str]) -> None:
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        logger.error("ffmpeg failed: %s", result.stderr[-2000:])
        raise PresenterError("影片輸出失敗，請查看終端機中的 ffmpeg 錯誤紀錄以確認原因。")


def _valid_notes_text(text: str) -> bool:
    value = (text or "").strip()
    if not value:
        return False
    placeholders = {
        "click to add notes",
        "click to add text",
        "按一下以新增備忘稿",
        "按一下以新增文字",
        "新增備忘稿",
    }
    return value.lower() not in placeholders


def _shape_text(shape) -> str:
    try:
        if not shape.HasTextFrame or not shape.TextFrame.HasText:
            return ""
        return str(shape.TextFrame.TextRange.Text).strip()
    except Exception:
        return ""


def _placeholder_type(shape) -> Optional[int]:
    try:
        return int(shape.PlaceholderFormat.Type)
    except Exception:
        return None


def _extract_slide_notes(slide) -> str:
    notes_page = slide.NotesPage
    shapes = notes_page.Shapes

    try:
        body_text = _shape_text(shapes.Placeholders(2))
        if _valid_notes_text(body_text):
            return body_text
    except Exception:
        pass

    parts: List[str] = []
    seen = set()
    for index in range(1, shapes.Count + 1):
        shape = shapes.Item(index)
        if _placeholder_type(shape) != 2:
            continue

        text = _shape_text(shape)
        if not _valid_notes_text(text) or text in seen:
            continue
        parts.append(text)
        seen.add(text)

    return "\n".join(parts).strip()


def _pptx_export_size(presentation) -> Tuple[int, int]:
    """Fit the slide inside the export box without distorting a non-16:9 deck."""
    try:
        slide_width = float(presentation.PageSetup.SlideWidth)
        slide_height = float(presentation.PageSetup.SlideHeight)
    except Exception as exc:
        logger.warning("Could not read slide size, falling back to %sx%s: %s",
                       PPTX_EXPORT_WIDTH, PPTX_EXPORT_HEIGHT, exc)
        return PPTX_EXPORT_WIDTH, PPTX_EXPORT_HEIGHT

    if slide_width <= 0 or slide_height <= 0:
        return PPTX_EXPORT_WIDTH, PPTX_EXPORT_HEIGHT

    scale = min(PPTX_EXPORT_WIDTH / slide_width, PPTX_EXPORT_HEIGHT / slide_height)
    width = _even(slide_width * scale)
    height = _even(slide_height * scale)
    logger.info("Slide aspect %.3f -> exporting at %sx%s", slide_width / slide_height, width, height)
    return width, height


def _even(value: float) -> int:
    """H.264 with yuv420p needs even dimensions."""
    size = int(round(value))
    return max(2, size - (size % 2))


def _normalize_slide_image(image_path: Path) -> None:
    """Flatten exported PNGs onto white with one consistent, opaque RGB format."""
    with Image.open(image_path) as source:
        rgba = source.convert("RGBA")
    with rgba, Image.new("RGB", rgba.size, "white") as rgb:
        with rgba.getchannel("A") as alpha:
            rgb.paste(rgba, mask=alpha)
        rgb.save(image_path, format="PNG")


def _export_pptx_slides_and_notes(
    pptx_path: str,
    output_dir: Optional[Path] = None,
) -> List[_Slide]:
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise PresenterError("PPTX 模式需要 pywin32，請先執行：pip install pywin32") from exc

    pythoncom.CoInitialize()
    powerpoint = None
    presentation = None
    slides: List[_Slide] = []

    try:
        powerpoint = win32com.client.DispatchEx("PowerPoint.Application")
        pptx_file = str(Path(pptx_path).resolve())
        try:
            presentation = powerpoint.Presentations.Open(
                pptx_file,
                ReadOnly=1,
                Untitled=0,
                WithWindow=0,
            )
        except Exception:
            powerpoint.Visible = 1
            presentation = powerpoint.Presentations.Open(
                pptx_file,
                ReadOnly=1,
                Untitled=0,
                WithWindow=1,
            )

        if output_dir is not None:
            export_width, export_height = _pptx_export_size(presentation)

        for index in range(1, presentation.Slides.Count + 1):
            slide = presentation.Slides.Item(index)
            image_path: Optional[Path] = None
            if output_dir is not None:
                image_path = output_dir / f"slide_{index:03d}.png"
                slide.Export(str(image_path), "PNG", export_width, export_height)
                _normalize_slide_image(image_path)
            slides.append(_Slide(image_path=image_path, notes=_extract_slide_notes(slide)))
    except Exception as exc:
        logger.exception("Failed to export pptx slides and notes.")
        raise PresenterError("無法讀取 PPTX 或處理投影片圖片。請確認 PowerPoint 可開啟檔案，並查看終端機中的錯誤紀錄。") from exc
    finally:
        if presentation is not None:
            try:
                presentation.Close()
            except Exception:
                pass
        if powerpoint is not None:
            try:
                powerpoint.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()

    return slides


def _read_pptx_notes(pptx_path: str) -> List[str]:
    return [slide.notes for slide in _export_pptx_slides_and_notes(pptx_path)]


def _audio_to_mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim == 0:
        return np.zeros(0, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= 2 and audio.shape[1] > audio.shape[0]:
        return audio.mean(axis=0)
    return audio.mean(axis=1)


def _write_audio_with_pauses(
    output_path: Path,
    sample_rate: int,
    audio: Optional[np.ndarray],
    pause_before: float,
    pause_after: float,
    empty_seconds: float = PPTX_EMPTY_SLIDE_SECONDS,
) -> float:
    if audio is None:
        body = np.zeros(int(sample_rate * empty_seconds), dtype=np.float32)
    else:
        body = _audio_to_mono(audio)
        if body.size == 0:
            body = np.zeros(int(sample_rate * empty_seconds), dtype=np.float32)

    before = np.zeros(max(0, int(sample_rate * pause_before)), dtype=np.float32)
    after = np.zeros(max(0, int(sample_rate * pause_after)), dtype=np.float32)
    padded = np.concatenate([before, body, after])

    # Pad up to a whole number of video frames. Without this the rendered clip is
    # quantised to the frame grid while the subtitle timeline keeps the raw audio
    # length, so the two drift apart by up to 1/fps per slide.
    frames = int(np.ceil(len(padded) * PPTX_VIDEO_FPS / sample_rate))
    target_samples = int(round(frames * sample_rate / PPTX_VIDEO_FPS))
    if target_samples > len(padded):
        padded = np.concatenate([padded, np.zeros(target_samples - len(padded), dtype=np.float32)])

    sf.write(str(output_path), padded, sample_rate)
    return len(padded) / sample_rate


def _quote_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def _write_slideshow_concat_list(
    slides: List[_SlideNarration],
    list_path: Path,
) -> None:
    """Write a concat demuxer list of still images, each held for its slide duration."""
    lines: List[str] = []
    for slide in slides:
        lines.append(f"file '{_quote_concat_path(slide.image_path)}'")
        # Without this the demuxer reads stills at its default 25 fps and rounds every
        # duration up to a multiple of 1/25 s, which shifts each slide boundary off the
        # narration timeline (e.g. 3.500s becomes 3.520s).
        lines.append(f"option framerate {PPTX_VIDEO_FPS}")
        lines.append(f"duration {slide.duration_seconds:.6f}")
    if slides:
        # The concat demuxer ignores the final entry's duration, so repeat the last
        # image; the output -t below trims the extra frame back off.
        lines.append(f"file '{_quote_concat_path(slides[-1].image_path)}'")
        lines.append(f"option framerate {PPTX_VIDEO_FPS}")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _concat_wav_files(wav_paths: List[Path], output_path: Path) -> None:
    """Stream the per-slide wavs into one continuous track for a single encode pass."""
    if not wav_paths:
        raise PresenterError("沒有可合併的旁白音訊。")

    with sf.SoundFile(str(wav_paths[0])) as first:
        samplerate = first.samplerate
        channels = first.channels

    with sf.SoundFile(
        str(output_path),
        mode="w",
        samplerate=samplerate,
        channels=channels,
        subtype="FLOAT",
    ) as sink:
        for wav_path in wav_paths:
            with sf.SoundFile(str(wav_path)) as source:
                if source.samplerate != samplerate:
                    raise PresenterError("旁白音訊取樣率不一致，無法合併成單一音軌。")
                while True:
                    block = source.read(frames=1 << 16, dtype="float32", always_2d=True)
                    if not len(block):
                        break
                    sink.write(block)


def _render_slideshow_video(
    ffmpeg_path: str,
    list_path: Path,
    audio_path: Path,
    output_path: Path,
    total_duration: float,
    subtitle_path: Optional[Path] = None,
    subtitle_style: str = "",
) -> None:
    """Encode slides + narration (+ optional burned-in subtitles) in one ffmpeg pass."""
    # scale first (it only sees one frame per slide), then fps to expand the stills into
    # a constant-rate stream. An output -r would retime the sparse frames instead of
    # resampling them, which silently compresses the video against the audio.
    video_filters = [
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        f"fps={PPTX_VIDEO_FPS}",
    ]
    # subtitles must come after fps, otherwise one rendered cue is duplicated across the
    # whole slide instead of changing over time.
    if subtitle_path is not None:
        subtitle_file = _escape_ffmpeg_filter_path(subtitle_path)
        video_filters.append(
            f"subtitles='{subtitle_file}':charenc=UTF-8:force_style='{subtitle_style}'"
        )
    video_filters.append("format=yuv420p")

    _run_ffmpeg(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-i",
            str(audio_path),
            "-t",
            # Sub-millisecond precision: rounding down here can drop the final frame.
            f"{total_duration:.6f}",
            "-vf",
            ",".join(video_filters),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "stillimage",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )


def _load_whisperx():
    try:
        import whisperx
    except ImportError as exc:
        raise PresenterError("要產生字幕請先安裝 WhisperX：pip install whisperx") from exc
    return whisperx


def _get_whisperx_align_model(
    language_code: str,
    device: str,
    align_model_cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]],
) -> Tuple[Any, Any, Dict[str, Any]]:
    language = (language_code or PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE).strip().lower()
    cache_key = f"{language}:{device}"
    if cache_key not in align_model_cache:
        whisperx = _load_whisperx()
        logger.info("Loading WhisperX alignment model for language=%s on %s", language, device)
        try:
            align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
        except Exception as exc:
            raise PresenterError(f"WhisperX 載入 {language} 對齊模型失敗，請確認語言碼或模型下載狀態。") from exc
        align_model_cache[cache_key] = (whisperx, align_model, metadata)
    return align_model_cache[cache_key]


def _validate_align_models(language_codes: List[str]) -> None:
    whisperx = _load_whisperx()
    for language in language_codes:
        logger.info("Verifying WhisperX alignment model for language=%s", language)
        try:
            align_model, _metadata = whisperx.load_align_model(language_code=language, device="cpu")
        except Exception as exc:
            raise PresenterError(
                f"WhisperX 載入 {language} 對齊模型失敗，請確認語言碼或模型下載狀態。"
            ) from exc
        del align_model
    gc.collect()


def _align_transcript_with_whisperx(
    audio_path: Path,
    transcript: str,
    duration: float,
    language_codes: List[str],
    device: str,
    align_model_cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]],
) -> Tuple[List[_TranscriptUnit], List[Dict[str, Any]]]:
    languages = [language for language in language_codes if language] or [
        PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE
    ]
    # 中日韓文沒有詞間空格，黏著的英文單字必須先斷開才會拿到自己的時間
    spaced_transcript = _space_script_boundaries(transcript).strip()

    times_by_language: Dict[str, List[Optional[_CharTiming]]] = {}
    primary_word_segments: List[Dict[str, Any]] = []

    for index, language in enumerate(languages):
        whisperx, align_model, metadata = _get_whisperx_align_model(language, device, align_model_cache)
        segments = [
            {
                "start": 0.0,
                "end": max(0.1, float(duration)),
                "text": spaced_transcript,
            }
        ]
        aligned = whisperx.align(
            segments,
            align_model,
            metadata,
            str(audio_path),
            device,
            return_char_alignments=False,
        )
        word_segments = aligned.get("word_segments", [])
        if index == 0:
            primary_word_segments = word_segments

        char_times = _char_times_from_words(word_segments, transcript)
        scored = [entry["score"] for entry in char_times if entry is not None]
        # 平均分數是判斷「這個模型讀不讀得懂這段文字」最直接的訊號
        logger.info(
            "Alignment pass %s: %d/%d characters timed, mean score %.2f",
            language,
            len(scored),
            len(char_times),
            sum(scored) / len(scored) if scored else 0.0,
        )
        times_by_language[language] = char_times

    merged = _merge_char_times(times_by_language, languages, transcript)
    return _units_from_char_times(merged, transcript), primary_word_segments


def _char_script(char: str) -> str:
    code = ord(char)
    if 0x3040 <= code <= 0x30FF or 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
        return "cjk"
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF:
        return "hangul"
    if 0x0400 <= code <= 0x04FF:
        return "cyrillic"
    if char.isalpha():
        return "latin"
    return "other"


def _language_script(language_code: str) -> str:
    return PPTX_LANGUAGE_SCRIPTS.get(_normalize_pptx_language_code(language_code), "latin")


def _text_scripts(text: str) -> List[str]:
    scripts: List[str] = []
    for char in text or "":
        script = _char_script(char)
        if script != "other" and script not in scripts:
            scripts.append(script)
    return scripts


def _alignment_languages(text: str, primary_language: str) -> List[str]:
    primary = _normalize_pptx_language_code(primary_language)
    languages = [primary]
    primary_script = _language_script(primary)
    has_kana = any(0x3040 <= ord(char) <= 0x30FF for char in text or "")

    for script in _text_scripts(text):
        if script == primary_script:
            continue
        extra = "ja" if (script == "cjk" and has_kana) else PPTX_SCRIPT_LANGUAGES.get(script)
        if extra and extra not in languages:
            languages.append(extra)
    return languages


def _space_script_boundaries(text: str) -> str:
    spaced = re.sub(r"([%s])([A-Za-z0-9])" % _CJK_RANGES, r"\1 \2", text or "")
    return re.sub(r"([A-Za-z0-9])([%s])" % _CJK_RANGES, r"\1 \2", spaced)


def _language_without_word_spaces(language_code: str) -> bool:
    return (language_code or "").lower().split("-")[0] in {"zh", "ja", "th", "lo", "my", "km"}


_NARROW_CHAR_UNITS = PPTX_SUBTITLE_MAX_CHARS / PPTX_SUBTITLE_MAX_CHARS_SPACED


def _subtitle_display_units(text: str) -> float:
    return sum(
        1.0 if unicodedata.east_asian_width(char) in ("F", "W") else _NARROW_CHAR_UNITS
        for char in text
    )


def _join_subtitle_tokens(tokens: List[str], language_code: str) -> str:
    clean_tokens = [token.strip() for token in tokens if token and token.strip()]
    if _language_without_word_spaces(language_code):
        parts: List[str] = []
        for token in clean_tokens:
            if parts and _subtitle_tokens_need_space(parts[-1], token):
                parts.append(" ")
            parts.append(token)
        text = "".join(parts)
    else:
        text = " ".join(clean_tokens)

    text = re.sub(r"\s+([,.;:!?，。！？、；：）\]\}])", r"\1", text)
    text = re.sub(r"([(（\[\{])\s+", r"\1", text)
    return text.strip()


def _subtitle_tokens_need_space(previous: str, current: str) -> bool:
    if not previous or not current:
        return False
    return _ascii_word_edge(previous[-1]) and _ascii_word_edge(current[0])


def _ascii_word_edge(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _ascii_word_char(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char in {"_", "-", "'"})


def _subtitle_boundary_inside_ascii_word(
    text: str,
    left_end: Optional[int],
    right_start: int,
) -> bool:
    if left_end is None or left_end <= 0 or right_start >= len(text):
        return False

    # 如果中間有空白或標點，就不是同一個英文單字
    if text[left_end:right_start]:
        return False

    return _ascii_word_char(text[left_end - 1]) and _ascii_word_char(text[right_start])


def _split_text_preserving_ascii_words(text: str) -> List[str]:
    units: List[str] = []
    index = 0

    while index < len(text):
        char = text[index]

        # 連續英文、數字、底線、連字號、撇號視為同一個 token
        if _ascii_word_char(char):
            start = index
            index += 1
            while index < len(text) and _ascii_word_char(text[index]):
                index += 1
            units.append(text[start:index])
            continue

        units.append(char)
        index += 1

    chunks: List[str] = []
    current: List[str] = []

    def flush(keep: int) -> None:
        chunk = "".join(current[:keep]).strip()
        if chunk:
            chunks.append(chunk)
        del current[:keep]

    for unit in units:
        if current and _subtitle_display_units("".join(current) + unit) > PPTX_SUBTITLE_MAX_CHARS:
            # 和主要分句器一樣，優先切在標點後面而不是硬切在寬度上限
            minimum = PPTX_SUBTITLE_MAX_CHARS * 0.4
            keep = len(current)
            for position in range(len(current), 0, -1):
                if _subtitle_display_units("".join(current[:position])) < minimum:
                    break
                if current[position - 1][-1] in _SUBTITLE_BREAK_CHARS:
                    keep = position
                    break
            flush(keep)
        current.append(unit)

    flush(len(current))
    return chunks


def _subtitle_sentence_ended(text: str) -> bool:
    return bool(text) and text.rstrip()[-1] in ".!?。！？；;"


def _clean_subtitle_display_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _optional_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _average_seconds_per_char(entries: List[_PendingTranscriptUnit]) -> float:
    total_seconds = 0.0
    total_chars = 0
    for entry in entries:
        if entry["start"] is None or entry["end"] is None:
            continue
        total_seconds += max(0.0, entry["end"] - entry["start"])
        total_chars += entry["length"]
    if total_chars <= 0 or total_seconds <= 0:
        return 0.25
    return total_seconds / total_chars


def _fill_untimed_transcript_units(entries: List[_PendingTranscriptUnit]) -> None:
    if not any(entry["start"] is not None for entry in entries):
        return  # nothing aligned at all; the caller falls back to even spacing

    seconds_per_char = _average_seconds_per_char(entries)

    index = 0
    while index < len(entries):
        if entries[index]["start"] is not None:
            index += 1
            continue

        run_start = index
        while index < len(entries) and entries[index]["start"] is None:
            index += 1
        run = entries[run_start:index]

        before = entries[run_start - 1] if run_start > 0 else None
        after = entries[index] if index < len(entries) else None

        # No anchor in front means the run opens the audio; none behind means it closes
        # it, and then the gap is estimated from how fast the aligned words were read.
        window_start = float(before["end"]) if before is not None else 0.0
        total_chars = sum(entry["length"] for entry in run) or 1
        if after is not None:
            window_end = float(after["start"])
        else:
            window_end = window_start + seconds_per_char * total_chars
        if window_end <= window_start:
            window_end = window_start + 0.05 * len(run)

        span = window_end - window_start
        consumed = 0
        for entry in run:
            entry["start"] = window_start + span * consumed / total_chars
            consumed += entry["length"]
            entry["end"] = window_start + span * consumed / total_chars


def _char_times_from_words(
    word_segments: List[Dict[str, Any]],
    transcript: str,
) -> List[Optional[_CharTiming]]:
    nonspace_positions = [index for index, char in enumerate(transcript) if not char.isspace()]
    times: List[Optional[_CharTiming]] = [None] * len(nonspace_positions)
    cursor = 0

    for word in word_segments:
        token = str(word.get("word", "")).strip()
        token_length = sum(1 for char in token if not char.isspace())
        if token_length <= 0 or cursor >= len(nonspace_positions):
            continue

        end_cursor = min(len(nonspace_positions), cursor + token_length)
        word_start = _optional_float(word.get("start"))
        word_end = _optional_float(word.get("end"))
        if word_start is not None:
            span = max(1, end_cursor - cursor)
            if word_end is None or word_end <= word_start:
                word_end = word_start + 0.05 * span
            score = _optional_float(word.get("score")) or 0.0
            for index in range(cursor, end_cursor):
                first = (index - cursor) / span
                last = (index - cursor + 1) / span
                times[index] = {
                    "start": word_start + (word_end - word_start) * first,
                    "end": word_start + (word_end - word_start) * last,
                    "score": score,
                }
        cursor = end_cursor

    return times


def _char_scripts(transcript: str, default_script: str) -> List[str]:
    scripts: List[str] = []
    current = default_script
    for char in transcript:
        if char.isspace():
            continue
        script = _char_script(char)
        if script == "other":
            script = current
        else:
            current = script
        scripts.append(script)
    return scripts


def _script_runs(scripts: List[str]) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    index = 0
    while index < len(scripts):
        start = index
        while index < len(scripts) and scripts[index] == scripts[start]:
            index += 1
        runs.append((start, index))
    return runs


def _timed_span(
    times: List[Optional[_CharTiming]],
    start: int,
    end: int,
) -> Optional[Tuple[float, float]]:
    entries = [entry for entry in times[start:end] if entry is not None]
    if not entries:
        return None
    return entries[0]["start"], entries[-1]["end"]


def _secondary_run_is_consistent(
    primary_times: List[Optional[_CharTiming]],
    secondary_times: List[Optional[_CharTiming]],
    start: int,
    end: int,
) -> bool:
    secondary = _timed_span(secondary_times, start, end)
    if secondary is None:
        return False
    primary = _timed_span(primary_times, start, end)
    if primary is None:
        return True
    return min(primary[1], secondary[1]) > max(primary[0], secondary[0])


def _resolve_script_run_overlaps(
    merged: List[Optional[_CharTiming]],
    scripts: List[str],
) -> None:
    runs: List[Tuple[int, int]] = []
    index = 0
    while index < len(scripts):
        if merged[index] is None:
            index += 1
            continue
        start = index
        script = scripts[index]
        while index < len(scripts) and merged[index] is not None and scripts[index] == script:
            index += 1
        runs.append((start, index))

    for position, (start, end) in enumerate(runs):
        if position + 1 >= len(runs):
            continue
        limit = merged[runs[position + 1][0]]["start"]
        run_start = merged[start]["start"]
        run_end = merged[end - 1]["end"]
        if run_end <= limit:
            continue
        if limit <= run_start or run_end <= run_start:
            # 完全重疊，無法縮放；交給內插重新分配
            for k in range(start, end):
                merged[k] = None
            continue
        scale = (limit - run_start) / (run_end - run_start)
        for k in range(start, end):
            entry = merged[k]
            entry["start"] = run_start + (entry["start"] - run_start) * scale
            entry["end"] = run_start + (entry["end"] - run_start) * scale


def _merge_char_times(
    times_by_language: Dict[str, List[Optional[_CharTiming]]],
    languages: List[str],
    transcript: str,
) -> List[Optional[_CharTiming]]:
    if not languages:
        return [None] * sum(1 for char in transcript if not char.isspace())

    primary = languages[0]
    scripts = _char_scripts(transcript, _language_script(primary))
    empty: List[Optional[_CharTiming]] = [None] * len(scripts)
    primary_times = times_by_language.get(primary) or empty

    owner_by_script: Dict[str, str] = {}
    for language in languages:
        owner_by_script.setdefault(_language_script(language), language)

    merged: List[Optional[_CharTiming]] = [None] * len(scripts)
    for start, end in _script_runs(scripts):
        owner = owner_by_script.get(scripts[start], primary)
        source = times_by_language.get(owner) or empty
        if owner != primary and not _secondary_run_is_consistent(
            primary_times, source, start, end
        ):
            # 外語 pass 的落點不可信；主 pass 雖然位置對，卻會把讀不懂的字元擠成每字幾
            # 十毫秒（長度不對）。兩邊的時間都不能用，整段留白交給內插，用前後鄰居的錨點
            # 重新分配。
            logger.info(
                "Alignment: %s pass placed %r outside the %s pass span; interpolating instead.",
                owner,
                "".join(char for char in transcript if not char.isspace())[start:end][:24],
                primary,
            )
            continue

        for index in range(start, end):
            entry = source[index] or primary_times[index]
            merged[index] = entry.copy() if entry is not None else None

    _resolve_script_run_overlaps(merged, scripts)
    return merged


def _units_from_char_times(
    char_times: List[Optional[_CharTiming]],
    transcript: str,
) -> List[_TranscriptUnit]:
    nonspace_positions = [index for index, char in enumerate(transcript) if not char.isspace()]
    if not nonspace_positions:
        return []

    entries: List[_PendingTranscriptUnit] = [
        {
            "start": entry["start"] if entry else None,
            "end": entry["end"] if entry else None,
            "length": 1,
            "text_start": nonspace_positions[index],
            "text_end": nonspace_positions[index] + 1,
        }
        for index, entry in enumerate(char_times)
    ]

    _fill_untimed_transcript_units(entries)

    units: List[_TranscriptUnit] = []
    last_end = 0.0
    for entry in entries:
        if entry["start"] is None or entry["end"] is None:
            continue
        start = max(float(entry["start"]), last_end)
        end = max(float(entry["end"]), start + 0.01)
        last_end = end
        units.append(
            {
                "start": start,
                "end": end,
                "text_start": entry["text_start"],
                "text_end": entry["text_end"],
            }
        )
    return units


def _build_timed_transcript_units(
    word_segments: List[Dict[str, Any]],
    transcript: str,
) -> List[_TranscriptUnit]:
    return _units_from_char_times(_char_times_from_words(word_segments, transcript), transcript)


# 可以斷句的位置：句尾、句中標點與各種收尾符號
_SUBTITLE_BREAK_CHARS = frozenset("。！？；，、：,.;:!?)）]】}」』’”…—")


def _preferred_subtitle_break(
    units: List[_TranscriptUnit],
    transcript: str,
) -> Optional[int]:
    minimum = PPTX_SUBTITLE_MAX_CHARS * 0.4
    text_start = units[0]["text_start"]
    for count in range(len(units), 0, -1):
        end = units[count - 1]["text_end"]
        if end <= 0 or end > len(transcript):
            continue
        if _subtitle_display_units(transcript[text_start:end]) < minimum:
            break
        following = transcript[end] if end < len(transcript) else ""
        if transcript[end - 1] in _SUBTITLE_BREAK_CHARS or following.isspace():
            return count
    return None


def _build_subtitle_cues_from_transcript_units(
    units: List[_TranscriptUnit],
    transcript: str,
    offset_seconds: float,
) -> List[Tuple[float, float, str]]:
    cues: List[Tuple[float, float, str]] = []
    current: List[_TranscriptUnit] = []

    def cue_text_of(chunk: List[_TranscriptUnit]) -> str:
        if not chunk:
            return ""
        return _clean_subtitle_display_text(
            transcript[chunk[0]["text_start"]:chunk[-1]["text_end"]]
        )

    def flush(keep: Optional[int] = None) -> None:
        nonlocal current
        chunk = current if keep is None else current[:keep]
        remainder = [] if keep is None else current[keep:]
        text = cue_text_of(chunk)
        if text:
            cues.append(
                (
                    offset_seconds + float(chunk[0]["start"]),
                    offset_seconds + float(chunk[-1]["end"]),
                    text,
                )
            )
        current = remainder

    for unit in units:
        if current:
            candidate = current + [unit]
            candidate_text = cue_text_of(candidate)
            candidate_duration = float(unit["end"]) - float(current[0]["start"])
            if (
                _subtitle_display_units(candidate_text) > PPTX_SUBTITLE_MAX_CHARS
                or candidate_duration > PPTX_SUBTITLE_MAX_SECONDS
            ):
                keep = _preferred_subtitle_break(current, transcript)
                if keep is not None:
                    flush(keep)
                elif not _subtitle_boundary_inside_ascii_word(
                    transcript,
                    current[-1]["text_end"],
                    unit["text_start"],
                ):
                    flush()
                # 找不到天然斷點又會切斷英文單字時，寧可讓這一句超過上限

        current.append(unit)
        if _subtitle_sentence_ended(cue_text_of(current)):
            flush()

    flush()
    return cues


def _build_subtitle_cues_from_words(
    word_segments: List[Dict[str, Any]],
    offset_seconds: float,
    language_code: str,
) -> List[Tuple[float, float, str]]:
    tokens = [str(word.get("word", "")).strip() for word in word_segments]
    transcript = _join_subtitle_tokens(tokens, language_code)
    if not transcript:
        return []

    units = _build_timed_transcript_units(word_segments, transcript)
    if not units:
        return []
    return _build_subtitle_cues_from_transcript_units(
        units,
        transcript,
        offset_seconds,
    )


def _split_subtitle_text(text: str, language_code: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", (text or "").replace("\r", " ").replace("\n", " ")).strip()
    if not normalized:
        return []

    sentence_parts = [
        part.strip()
        for part in re.split(r"(?<=[。！？.!?；;])\s*", normalized)
        if part and part.strip()
    ]
    chunks: List[str] = []

    for part in sentence_parts:
        if _language_without_word_spaces(language_code):
            chunks.extend(_split_text_preserving_ascii_words(part))
            continue

        current_words: List[str] = []
        for word in part.split():
            candidate = " ".join(current_words + [word])
            if current_words and _subtitle_display_units(candidate) > PPTX_SUBTITLE_MAX_CHARS:
                chunks.append(" ".join(current_words))
                current_words = [word]
            else:
                current_words.append(word)
        if current_words:
            chunks.append(" ".join(current_words))

    return chunks


def _merge_punctuation_only_cues(
    cues: List[Tuple[float, float, str]],
) -> List[Tuple[float, float, str]]:
    merged: List[Tuple[float, float, str]] = []
    for start, end, text in cues:
        if merged and not any(char.isalnum() for char in text):
            previous_start, _previous_end, previous_text = merged[-1]
            merged[-1] = (previous_start, end, previous_text + text)
            continue
        merged.append((start, end, text))
    return merged


def _build_fallback_subtitle_cues(
    text: str,
    start_seconds: float,
    end_seconds: float,
    language_code: str,
) -> List[Tuple[float, float, str]]:
    chunks = _split_subtitle_text(text, language_code)
    if not chunks:
        return []

    body_start = max(0.0, float(start_seconds))
    body_end = max(body_start + 0.5, float(end_seconds))
    available = body_end - body_start
    cues: List[Tuple[float, float, str]] = []
    for index, chunk in enumerate(chunks):
        cue_start = body_start + available * index / len(chunks)
        cue_end = body_start + available * (index + 1) / len(chunks)
        cues.append((cue_start, cue_end, chunk))
    return cues


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _write_srt_file(cues: List[Tuple[float, float, str]], output_path: Path) -> None:
    lines: List[str] = []
    last_end = 0.0
    for index, (start, end, text) in enumerate(cues, start=1):
        cue_start = max(0.0, float(start))
        cue_end = max(cue_start + 0.1, float(end))
        if cue_start < last_end:
            cue_start = last_end + 0.001
            cue_end = max(cue_end, cue_start + 0.1)
        last_end = cue_end

        lines.extend(
            [
                str(index),
                f"{_format_srt_timestamp(cue_start)} --> {_format_srt_timestamp(cue_end)}",
                text.strip(),
                "",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_colour(value: str) -> Optional[Tuple[int, int, int]]:
    text = (value or "").strip()
    match = re.fullmatch(r"#?([0-9A-Fa-f]{6})", text)
    if match:
        digits = match.group(1)
        return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))

    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if len(numbers) >= 3:
        red, green, blue = (max(0, min(255, int(float(n)))) for n in numbers[:3])
        return (red, green, blue)
    return None


def _ass_colour(value: str, default: str) -> str:
    rgb = _parse_colour(value)
    if rgb is None:
        if value:
            logger.warning("Unrecognised subtitle colour %r, falling back to %s", value, default)
        rgb = _parse_colour(default) or (255, 255, 255)
    red, green, blue = rgb
    return "&H00%02X%02X%02X" % (blue, green, red)


def _subtitle_force_style(text_colour: str, outline_colour: str) -> str:
    return (
        "FontName=Microsoft JhengHei,"
        "FontSize=18,"
        f"PrimaryColour={_ass_colour(text_colour, PPTX_SUBTITLE_TEXT_COLOUR)},"
        f"OutlineColour={_ass_colour(outline_colour, PPTX_SUBTITLE_OUTLINE_COLOUR)},"
        "BorderStyle=1,"
        "Outline=2,"
        "Shadow=0,"
        "MarginV=36"
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    value = path.resolve().as_posix()
    value = value.replace("\\", "/")
    value = value.replace(":", "\\:")
    value = value.replace("'", "\\'")
    value = value.replace(",", "\\,")
    return value


def _normalize_pptx_language_code(language_code: str, default: str = PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE) -> str:
    code = (language_code or default).strip().lower()
    return code or default


def _translation_target_language_name(language_code: str) -> str:
    code = _normalize_pptx_language_code(language_code)
    if code not in PPTX_TRANSLATION_LANGUAGE_NAMES:
        valid_codes = ", ".join(PPTX_TRANSLATION_LANGUAGE_NAMES)
        raise PresenterError(f"不支援的翻譯語言：{code}。可用語言碼：{valid_codes}")
    return PPTX_TRANSLATION_LANGUAGE_NAMES[code]


def _translation_enabled(translation_language: str) -> bool:
    return bool((translation_language or "").strip())


def _is_chinese_language(language_code: str) -> bool:
    return (language_code or "").strip().lower().split("-")[0] == "zh"


def _convert_to_traditional_chinese_tw(text: str) -> str:
    return _OPENCC_S2TWP.convert(text)


def _new_run_output_dir() -> Path:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_DIR / f"run_{timestamp}"
    suffix = 0
    while run_dir.exists():
        suffix += 1
        run_dir = OUTPUTS_DIR / f"run_{timestamp}_{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir


@dataclass(frozen=True)
class _NarrationSettings:
    reference_audio_path: str
    prompt_text: str
    cfg_value: float
    normalize: bool
    denoise: bool
    inference_timesteps: int
    pause_seconds: float


@dataclass(frozen=True)
class _SubtitleSettings:
    enabled: bool
    language: str
    burn: bool
    text_colour: str
    outline_colour: str


@dataclass(frozen=True)
class _NarrationResult:
    slides: List[_SlideNarration]

    @property
    def slides_with_notes(self) -> int:
        return sum(bool(slide.text) for slide in self.slides)

    @property
    def total_duration(self) -> float:
        if not self.slides:
            return 0.0
        last_slide = self.slides[-1]
        return last_slide.offset_seconds + last_slide.duration_seconds


@dataclass(frozen=True)
class _SubtitleResult:
    path: Optional[Path] = None
    cue_count: int = 0
    fallback_count: int = 0
    dual_alignment_count: int = 0


@dataclass(frozen=True)
class _VideoResult:
    path: Path
    burn_status: str = ""


def _prepare_subtitle_alignment(
    narration_texts: List[str],
    settings: _SubtitleSettings,
    progress_start: float,
    progress=None,
) -> List[List[str]]:
    """Validate required alignment models before spending time on narration."""
    languages_by_slide = [
        _alignment_languages(text, settings.language)
        if settings.enabled and text.strip() else []
        for text in narration_texts
    ]
    required_languages: List[str] = []
    for languages in languages_by_slide:
        for language in languages:
            if language not in required_languages:
                required_languages.append(language)
    if required_languages:
        if progress:
            progress(progress_start, desc="檢查字幕對齊模型")
        logger.info("Alignment models required: %s", required_languages)
        _validate_align_models(required_languages)
    return languages_by_slide


def _export_pptx_video(
    ffmpeg_path: str,
    work_dir: Path,
    run_dir: Path,
    narration: _NarrationResult,
    subtitles: _SubtitleResult,
    settings: _SubtitleSettings,
    progress=None,
) -> _VideoResult:
    """Combine narration and slides, retrying without burned subtitles on failure."""
    if progress:
        progress(0.92, desc="合併旁白音軌")
    narration_track = work_dir / "narration.wav"
    _concat_wav_files([slide.audio_path for slide in narration.slides], narration_track)
    slideshow_list = work_dir / "slides.txt"
    _write_slideshow_concat_list(narration.slides, slideshow_list)

    should_burn = bool(subtitles.path and settings.burn)
    output_path = run_dir / ("video_with_subtitles.mp4" if should_burn else "video.mp4")
    if progress:
        progress(0.95, desc="燒錄字幕並輸出影片" if should_burn else "輸出影片")
    try:
        _render_slideshow_video(
            ffmpeg_path, slideshow_list, narration_track, output_path,
            narration.total_duration, subtitles.path if should_burn else None,
            _subtitle_force_style(settings.text_colour, settings.outline_colour),
        )
    except PresenterError as exc:
        if not should_burn:
            raise
        burn_status = "含字幕的影片輸出失敗，已改為輸出未燒錄字幕的影片，另附 SRT 字幕檔。"
        logger.warning("Video export with subtitles failed; retrying without subtitles: %s", exc)
        output_path = run_dir / "video.mp4"
        if progress:
            progress(0.95, desc="改為輸出未燒錄字幕的影片")
        _render_slideshow_video(
            ffmpeg_path, slideshow_list, narration_track, output_path, narration.total_duration,
        )
        return _VideoResult(path=output_path, burn_status=burn_status)
    return _VideoResult(path=output_path)


def _format_pptx_status(
    total_slides: int,
    narration: _NarrationResult,
    subtitles: _SubtitleResult,
    video: _VideoResult,
    settings: _SubtitleSettings,
    translation_target_name: str,
    translated_slide_count: int,
) -> str:
    parts = [f"✅ 完成：共 {total_slides} 頁，{narration.slides_with_notes} 頁已產生旁白。"]
    slides_without_notes = total_slides - narration.slides_with_notes
    if slides_without_notes:
        parts.append(f"⚠️ {slides_without_notes} 頁沒有備忘稿，已使用靜音停留。")
    if translation_target_name:
        parts.append(f"🌐 翻譯：已翻譯 {translated_slide_count} 頁為 {translation_target_name}。")
    if settings.enabled:
        if subtitles.path:
            parts.append(f"📝 字幕：已產生 SRT，共 {subtitles.cue_count} 段。")
            if subtitles.dual_alignment_count:
                parts.append(f"🔤 字幕：{subtitles.dual_alignment_count} 頁使用雙語對齊。")
            if subtitles.fallback_count:
                parts.append(
                    f"⚠️ {subtitles.fallback_count} 頁字幕未能完成語音對齊，"
                    "已改用估算時間，字幕可能與旁白不同步。"
                )
            if settings.burn and not video.burn_status:
                parts.append("🎬 字幕：已燒錄到影片。")
            elif video.burn_status:
                parts.append(f"⚠️ {video.burn_status}")
        else:
            parts.append("📝 字幕：未產生，未取得可用的字幕內容。")
    return "\n\n".join(parts)


class VoxCPMDemo:
    def __init__(self, model_id: str = "openbmb/VoxCPM2") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Running on device: %s", self.device)

        self.asr_model_id = "iic/SenseVoiceSmall"
        self.asr_model: Optional[Any] = None

        self.voxcpm_model: Optional[voxcpm.VoxCPM] = None
        self.translation_tokenizer: Optional[Any] = None
        self.translation_model: Optional[Any] = None
        self.translation_model_id = PPTX_TRANSLATION_MODEL_ID
        self._model_id = model_id
        self.whisperx_align_model_cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]] = {}

    def _release_torch_memory(self) -> None:
        """Force Python and CUDA memory cleanup after unloading large models."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception as exc:
                logger.debug("torch.cuda.ipc_collect failed: %s", exc)

    def get_or_load_asr(self) -> Any:
        if self.asr_model is not None:
            return self.asr_model

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise PresenterError("要辨識參考音訊請先安裝 funasr：pip install funasr") from exc

        logger.info("Loading ASR model: %s", self.asr_model_id)
        self.asr_model = AutoModel(
            model=self.asr_model_id,
            disable_update=True,
            log_level="DEBUG",
            device="cuda:0" if self.device == "cuda" else "cpu",
        )
        return self.asr_model

    def unload_asr(self) -> None:
        """Release SenseVoice; only the reference-audio transcribe button needs it."""
        if self.asr_model is None:
            self._release_torch_memory()
            return

        logger.info("Unloading ASR model.")
        model = self.asr_model
        self.asr_model = None
        del model
        self._release_torch_memory()

    def unload_voxcpm(self) -> None:
        """Release VoxCPM2 before entering the translation stage."""
        if self.voxcpm_model is None:
            self._release_torch_memory()
            return

        logger.info("Unloading VoxCPM2 model.")
        model = self.voxcpm_model
        self.voxcpm_model = None
        del model
        self._release_torch_memory()

    def unload_translation_model(self) -> None:
        """Release the translation model after all slide notes are translated."""
        if self.translation_model is None and self.translation_tokenizer is None:
            self._release_torch_memory()
            return

        logger.info("Unloading translation model.")
        model = self.translation_model
        tokenizer = self.translation_tokenizer
        self.translation_model = None
        self.translation_tokenizer = None
        del model
        del tokenizer
        self._release_torch_memory()

    def unload_whisperx_align_models(self) -> None:
        """Release cached WhisperX alignment models."""
        if not self.whisperx_align_model_cache:
            self._release_torch_memory()
            return

        logger.info("Unloading WhisperX alignment models: %s", list(self.whisperx_align_model_cache))
        for cache_key, (_whisperx, align_model, _metadata) in list(self.whisperx_align_model_cache.items()):
            try:
                if hasattr(align_model, "to"):
                    align_model.to("cpu")
            except Exception as exc:
                logger.debug("Failed to move WhisperX align model %s to CPU: %s", cache_key, exc)

        self.whisperx_align_model_cache.clear()
        self._release_torch_memory()

    def get_or_load_voxcpm(self) -> voxcpm.VoxCPM:
        if self.voxcpm_model is not None:
            return self.voxcpm_model
        logger.info("Loading model: %s", self._model_id)
        self.voxcpm_model = voxcpm.VoxCPM.from_pretrained(self._model_id, optimize=True)
        logger.info("Model loaded successfully.")
        return self.voxcpm_model

    def get_or_load_translation_model(self) -> Tuple[Any, Any]:
        if self.translation_tokenizer is not None and self.translation_model is not None:
            return self.translation_tokenizer, self.translation_model

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise PresenterError("要使用翻譯功能，請先安裝：pip install transformers accelerate") from exc

        logger.info("Loading translation model: %s", self.translation_model_id)
        try:
            self.translation_tokenizer = AutoTokenizer.from_pretrained(self.translation_model_id)
            self.translation_model = AutoModelForCausalLM.from_pretrained(
                self.translation_model_id,
                dtype="auto",
                device_map="auto",
            )
        except Exception as exc:
            logger.exception("Failed to load translation model.")
            raise PresenterError("翻譯模型載入失敗，請確認 transformers、accelerate 與模型下載狀態。") from exc

        logger.info("Translation model loaded successfully.")
        return self.translation_tokenizer, self.translation_model

    def translate_segment(self, text: str, target_language: str) -> str:
        source_text = (text or "").strip()
        if not source_text:
            return ""

        target_language_name = _translation_target_language_name(target_language)
        tokenizer, model = self.get_or_load_translation_model()
        messages = [
            {
                "role": "user",
                "content": (
                    f"Translate the following segment into {target_language_name}, "
                    "without additional explanation.\n\n"
                    f"{source_text}"
                ),
            },
        ]

        try:
            input_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_tensors="pt",
            )
            model_device = getattr(model, "device", None)
            if model_device is None:
                model_device = next(model.parameters()).device
            input_ids = input_ids.to(model_device)

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=PPTX_TRANSLATION_MAX_NEW_TOKENS,
                    do_sample=True,
                    top_k=20,
                    top_p=0.6,
                    repetition_penalty=1.05,
                    temperature=0.7,
                )

            generated_ids = outputs[0][input_ids.shape[-1]:]
            translated_text = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()
        except PresenterError:
            raise
        except Exception as exc:
            logger.exception("Translation failed.")
            raise PresenterError("翻譯失敗，請確認翻譯模型可正常執行。") from exc

        if not translated_text:
            raise PresenterError("翻譯模型沒有回傳內容。")

        if _is_chinese_language(target_language):
            translated_text = _convert_to_traditional_chinese_tw(translated_text)

        return translated_text

    def prompt_wav_recognition(self, prompt_wav: Optional[str]) -> str:
        if prompt_wav is None:
            return ""
        audio_path, should_cleanup = _trim_reference_audio_if_needed(prompt_wav)
        try:
            res = self.get_or_load_asr().generate(input=audio_path, language="auto", use_itn=True)
            return res[0]["text"].split("|>")[-1]
        finally:
            _cleanup_temp_audio(audio_path, should_cleanup)

    def _generate_tts_with_prepared_reference(
        self,
        *,
        text: str,
        audio_path: str,
        prompt_text_clean: str,
        cfg_value_input: float,
        do_normalize: bool,
        denoise: bool,
        inference_timesteps: int,
    ) -> Tuple[int, np.ndarray]:
        current_model = self.get_or_load_voxcpm()
        logger.info("[Ultimate Cloning] prompt_wav + prompt_text + reference_wav")
        logger.info("Generating audio for text: '%s...'", text[:80])

        wav = current_model.generate(
            text=text,
            reference_wav_path=audio_path,
            prompt_wav_path=audio_path,
            prompt_text=prompt_text_clean,
            cfg_value=float(cfg_value_input),
            inference_timesteps=int(inference_timesteps),
            normalize=do_normalize,
            denoise=denoise,
        )
        return (current_model.tts_model.sample_rate, wav)

    def _translate_slide_notes(
        self,
        notes_by_slide: List[str],
        target_language: str,
        progress=None,
    ) -> Tuple[List[str], int]:
        if not target_language:
            self.unload_translation_model()
            return list(notes_by_slide), 0

        if progress:
            progress(0.03, desc="準備翻譯備忘稿")
        self.unload_voxcpm()
        self.unload_whisperx_align_models()

        translated_texts: List[str] = []
        translated_count = 0
        try:
            if progress:
                progress(0.06, desc="載入翻譯模型")
            self.get_or_load_translation_model()
            for index, notes in enumerate(notes_by_slide, start=1):
                if not notes:
                    translated_texts.append("")
                    continue
                if progress:
                    progress(
                        0.08 + 0.27 * (index - 1) / max(1, len(notes_by_slide)),
                        desc=f"翻譯第 {index} / {len(notes_by_slide)} 頁備忘稿",
                    )
                translated_text = self.translate_segment(notes, target_language)
                translated_texts.append(translated_text)
                translated_count += 1
                logger.info(
                    "Translated slide %s notes from %s to %s characters.",
                    index, len(notes), len(translated_text),
                )
        finally:
            self.unload_translation_model()
        if progress:
            progress(0.35, desc="備忘稿翻譯完成")
        return translated_texts, translated_count

    def _generate_slide_narration(
        self,
        slides: List[_Slide],
        narration_texts: List[str],
        work_dir: Path,
        *,
        settings: _NarrationSettings,
        progress_start: float,
        progress_span: float,
        progress=None,
    ) -> _NarrationResult:
        """Generate per-slide audio and build the shared video/subtitle timeline."""
        timeline_sample_rate = PPTX_DEFAULT_AUDIO_SR
        if any(text.strip() for text in narration_texts):
            if progress:
                progress(progress_start, desc="載入 VoxCPM2")
            timeline_sample_rate = int(self.get_or_load_voxcpm().tts_model.sample_rate)

        narrated_slides: List[_SlideNarration] = []
        timeline_offset = 0.0
        total = len(slides)
        for index, (slide, narration_text) in enumerate(
            zip(slides, narration_texts), start=1,
        ):
            if slide.image_path is None:
                raise PresenterError(f"第 {index} 頁沒有投影片圖片，無法製作影片。")
            if progress:
                progress(
                    progress_start + progress_span * (index - 1) / max(1, total),
                    desc=(
                        f"產生第 {index} / {total} 頁旁白"
                        if (narration_text or "").strip()
                        else f"建立第 {index} / {total} 頁靜音停留"
                    ),
                )
            audio_file = work_dir / f"slide_{index:03d}.wav"
            narration_text = (narration_text or "").strip()
            wav = None
            sample_rate = timeline_sample_rate
            if narration_text:
                sample_rate, wav = self._generate_tts_with_prepared_reference(
                    text=narration_text,
                    audio_path=settings.reference_audio_path,
                    prompt_text_clean=settings.prompt_text,
                    cfg_value_input=settings.cfg_value,
                    do_normalize=settings.normalize,
                    denoise=settings.denoise,
                    inference_timesteps=settings.inference_timesteps,
                )
                if sample_rate != timeline_sample_rate:
                    logger.warning(
                        "Slide %s returned %s Hz, expected %s Hz.",
                        index, sample_rate, timeline_sample_rate,
                    )
                    timeline_sample_rate = sample_rate
            duration = _write_audio_with_pauses(
                audio_file, sample_rate, wav, settings.pause_seconds, settings.pause_seconds,
            )
            narrated_slides.append(_SlideNarration(
                page_number=index,
                image_path=slide.image_path,
                audio_path=audio_file,
                text=narration_text,
                duration_seconds=duration,
                offset_seconds=timeline_offset,
            ))
            timeline_offset += duration
        return _NarrationResult(slides=narrated_slides)

    def _generate_slide_subtitles(
        self,
        narration: _NarrationResult,
        languages_by_slide: List[List[str]],
        run_dir: Path,
        *,
        settings: _SubtitleSettings,
        pause_seconds: float,
        progress=None,
    ) -> _SubtitleResult:
        """Align finished narration after releasing VoxCPM2, then write the SRT."""
        if not settings.enabled:
            return _SubtitleResult()
        pending_slides = [slide for slide in narration.slides if slide.text]
        if not pending_slides:
            return _SubtitleResult()
        if progress:
            progress(0.88, desc="準備字幕對齊")
        self.unload_voxcpm()

        subtitle_device = "cuda" if self.device == "cuda" else "cpu"
        cues: List[Tuple[float, float, str]] = []
        fallback_count = 0
        dual_alignment_count = 0
        align_total = len(pending_slides)
        for order, slide in enumerate(pending_slides, start=1):
            if progress:
                progress(
                    0.88 + 0.04 * order / max(1, align_total),
                    desc=f"對齊第 {slide.page_number} / {len(languages_by_slide)} 頁字幕",
                )
            languages = languages_by_slide[slide.page_number - 1]
            slide_cues: List[Tuple[float, float, str]] = []
            try:
                units, primary_words = _align_transcript_with_whisperx(
                    slide.audio_path, slide.text, slide.duration_seconds, languages, subtitle_device,
                    self.whisperx_align_model_cache,
                )
                if units:
                    if len(languages) > 1:
                        dual_alignment_count += 1
                    slide_cues = _build_subtitle_cues_from_transcript_units(
                        units, slide.text, slide.offset_seconds,
                    )
                else:
                    slide_cues = _build_subtitle_cues_from_words(
                        primary_words, slide.offset_seconds, settings.language,
                    )
            except PresenterError:
                raise
            except Exception as exc:
                logger.warning("WhisperX alignment failed for slide %s: %s", slide.page_number, exc)
            if not slide_cues:
                fallback_count += 1
                slide_cues = _build_fallback_subtitle_cues(
                    slide.text,
                    slide.offset_seconds + max(0.0, float(pause_seconds)),
                    slide.offset_seconds + max(0.0, slide.duration_seconds - max(0.0, float(pause_seconds))),
                    settings.language,
                )
            cues.extend(_merge_punctuation_only_cues(slide_cues))
        self.unload_whisperx_align_models()

        subtitle_path = None
        if cues:
            subtitle_path = run_dir / "subtitles.srt"
            _write_srt_file(cues, subtitle_path)
        return _SubtitleResult(
            path=subtitle_path,
            cue_count=len(cues),
            fallback_count=fallback_count,
            dual_alignment_count=dual_alignment_count,
        )

    def generate_pptx_video(
        self,
        pptx_path_input: Optional[str],
        reference_wav_path_input: Optional[str],
        prompt_text: str,
        cfg_value_input: float = 2.0,
        do_normalize: bool = False,
        denoise: bool = False,
        inference_timesteps: int = 10,
        pause_seconds: float = PPTX_DEFAULT_PAUSE_SECONDS,
        enable_subtitles: bool = True,
        narration_source_language: str = PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE,
        translation_language: str = PPTX_NO_TRANSLATION,
        burn_subtitles: bool = True,
        subtitle_text_colour: str = PPTX_SUBTITLE_TEXT_COLOUR,
        subtitle_outline_colour: str = PPTX_SUBTITLE_OUTLINE_COLOUR,
        progress=None,
    ) -> Tuple[str, Optional[str], str]:
        """Validate inputs and coordinate translation, narration, subtitles and export."""
        if not pptx_path_input:
            raise PresenterError("請上傳 PPTX 檔案。")
        if not reference_wav_path_input:
            raise PresenterError("請上傳參考音訊。")
        prompt_text_clean = (prompt_text or "").strip()
        if not prompt_text_clean:
            raise PresenterError("請提供參考音訊逐字稿。")

        source_language = _normalize_pptx_language_code(narration_source_language)
        target_language = (translation_language or PPTX_NO_TRANSLATION).strip().lower()
        should_translate = _translation_enabled(target_language)
        narration_language = (
            _normalize_pptx_language_code(target_language) if should_translate else source_language
        )
        translation_target_name = (
            _translation_target_language_name(narration_language) if should_translate else ""
        )
        subtitle_settings = _SubtitleSettings(
            enabled=enable_subtitles, language=narration_language, burn=burn_subtitles,
            text_colour=subtitle_text_colour, outline_colour=subtitle_outline_colour,
        )

        run_dir = _new_run_output_dir()
        prepared_audio_path, should_cleanup = _trim_reference_audio_if_needed(reference_wav_path_input)
        try:
            narration_settings = _NarrationSettings(
                reference_audio_path=prepared_audio_path, prompt_text=prompt_text_clean,
                cfg_value=cfg_value_input, normalize=do_normalize, denoise=denoise,
                inference_timesteps=inference_timesteps, pause_seconds=pause_seconds,
            )
            self.unload_asr()
            ffmpeg_path = _find_ffmpeg()
            with tempfile.TemporaryDirectory(prefix="voxcpm_pptx_work_") as temp_dir:
                work_dir = Path(temp_dir)
                if progress:
                    progress(0.0, desc="讀取 PPTX 並擷取投影片")
                slides = _export_pptx_slides_and_notes(pptx_path_input, work_dir)
                if not slides:
                    raise PresenterError("PPTX 沒有可用的投影片。")
                notes = [slide.notes.strip() for slide in slides]
                if not any(notes):
                    raise PresenterError("這份簡報沒有任何備忘稿，無法產生旁白。")

                narration_texts, translated_count = self._translate_slide_notes(
                    notes, target_language, progress=progress,
                )
                generation_start = 0.37 if should_translate else 0.05
                generation_end = 0.88 if enable_subtitles else 0.92
                languages_by_slide = _prepare_subtitle_alignment(
                    narration_texts, subtitle_settings, generation_start, progress=progress,
                )
                narration = self._generate_slide_narration(
                    slides, narration_texts, work_dir,
                    settings=narration_settings,
                    progress_start=generation_start, progress_span=generation_end - generation_start,
                    progress=progress,
                )
                subtitles = self._generate_slide_subtitles(
                    narration, languages_by_slide, run_dir,
                    settings=subtitle_settings, pause_seconds=narration_settings.pause_seconds,
                    progress=progress,
                )
                video = _export_pptx_video(
                    ffmpeg_path, work_dir, run_dir, narration, subtitles, subtitle_settings,
                    progress=progress,
                )

            if progress:
                progress(1.0, desc="完成")
            status = _format_pptx_status(
                len(slides), narration, subtitles, video, subtitle_settings,
                translation_target_name, translated_count,
            )
            return str(video.path), str(subtitles.path) if subtitles.path else None, status
        finally:
            try:
                self.unload_whisperx_align_models()
            finally:
                _cleanup_temp_audio(prepared_audio_path, should_cleanup)


def create_demo_interface(demo: VoxCPMDemo):
    def _generate_pptx(
        pptx_path: Optional[str],
        ref_wav: Optional[str],
        transcript_text: str,
        cfg_value: float,
        do_normalize: bool,
        denoise: bool,
        dit_steps: int,
        pause_seconds: float,
        enable_subtitles: bool,
        narration_source_language: str,
        translation_language: str,
        burn_subtitles: bool,
        subtitle_text_colour: str,
        subtitle_outline_colour: str,
        progress=gr.Progress(),
    ):
        try:
            return demo.generate_pptx_video(
                pptx_path_input=pptx_path,
                reference_wav_path_input=ref_wav,
                prompt_text=transcript_text,
                cfg_value_input=cfg_value,
                do_normalize=do_normalize,
                denoise=denoise,
                inference_timesteps=int(dit_steps),
                pause_seconds=float(pause_seconds),
                enable_subtitles=bool(enable_subtitles),
                narration_source_language=narration_source_language,
                translation_language=translation_language,
                burn_subtitles=bool(burn_subtitles),
                subtitle_text_colour=subtitle_text_colour,
                subtitle_outline_colour=subtitle_outline_colour,
                progress=progress,
            )
        except PresenterError as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            logger.exception("Video generation failed.")
            raise gr.Error("影片製作失敗，請查看終端機中的錯誤紀錄以確認原因。") from exc

    def _announce_pptx(pptx_path: Optional[str]) -> str:
        """Return the reason generation is blocked, or an empty string when ready."""
        if not pptx_path:
            return "請先上傳 PPTX"

        try:
            notes = _read_pptx_notes(pptx_path)
        except PresenterError as exc:
            gr.Warning(str(exc))
            return "PPTX 讀取失敗，請重新上傳"
        except Exception:
            logger.exception("Failed to read pptx notes after upload.")
            gr.Warning("PPTX 讀取失敗，請確認檔案可在 PowerPoint 中開啟，或查看終端機中的錯誤紀錄。")
            return "PPTX 讀取失敗，請重新上傳"

        total = len(notes)
        if not total:
            gr.Warning("這份簡報沒有投影片。")
            return "請上傳含有投影片的 PPTX"

        with_notes = sum(1 for note in notes if note.strip())
        if not with_notes:
            gr.Warning(f"共 {total} 頁，沒有任何一頁有備忘稿，無法產生旁白。")
            return "請在 PPTX 中加入備忘稿"

        gr.Info(f"共 {total} 頁，{with_notes} 頁有備忘稿。")
        return ""

    def _run_button_state(pptx_block_reason: str, reference_wav: Optional[str], transcript: str):
        if pptx_block_reason:
            return gr.update(value=pptx_block_reason, interactive=False)
        if not reference_wav:
            return gr.update(value="請先提供參考音訊", interactive=False)
        if not (transcript or "").strip():
            return gr.update(value="請先填寫參考音訊逐字稿", interactive=False)
        return gr.update(value="製作影片", interactive=True)

    def _run_asr(audio_path: Optional[str]):
        if not audio_path:
            raise gr.Error("請先上傳參考音訊。")
        try:
            logger.info("Running ASR on reference audio...")
            asr_text = demo.prompt_wav_recognition(audio_path)
            logger.info("ASR result: %s...", asr_text[:60])
            return gr.update(value=asr_text)
        except PresenterError as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            logger.exception("ASR recognition failed.")
            raise gr.Error("自動辨識失敗，請手動貼上逐字稿。") from exc

    with gr.Blocks(title="AI Slide Presenter") as interface:
        gr.Markdown(INTRO_TEXT)

        pptx_block_reason = gr.State("請先上傳 PPTX")

        with gr.Row():
            with gr.Column(scale=2):
                pptx_file = gr.File(
                    label="PPTX 檔案",
                    file_types=[".pptx"],
                    type="filepath",
                )
                narration_source_language = gr.Dropdown(
                    choices=PPTX_LANGUAGE_CHOICES,
                    value=PPTX_DEFAULT_NARRATION_SOURCE_LANGUAGE,
                    label="備忘稿主要語言",
                    info=(
                        "用來做字幕對齊與斷句。文字中夾雜的英文會自動改用英文模型對齊。"
                        "若選擇翻譯目標語言，系統會用翻譯後的語言對齊，並忽略此設定。"
                    ),
                    allow_custom_value=False,
                )
                translation_language = gr.Dropdown(
                    choices=PPTX_TRANSLATION_LANGUAGE_CHOICES,
                    value=PPTX_NO_TRANSLATION,
                    label="翻譯目標語言",
                    info="選擇語言後，每頁備忘稿會先翻譯一次；旁白與字幕都使用翻譯後版本。",
                    allow_custom_value=False,
                )
                pptx_reference_wav = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="參考音訊",
                )
                pptx_transcript_text = gr.Textbox(
                    value="",
                    label="參考音訊逐字稿",
                    placeholder="貼上參考音訊的逐字稿，或用下方按鈕自動辨識。",
                    info=(
                        "必須與參考音訊的內容完全一致，否則音色複製會失準。"
                        "音訊超過 45 秒時系統只會使用前 45 秒，逐字稿也請只填前 45 秒的部分。"
                    ),
                    lines=5,
                )
                pptx_sample_transcript_btn = gr.Button("填入範例稿", variant="secondary")
                pptx_transcribe_btn = gr.Button(
                    "自動辨識參考音訊", variant="secondary", interactive=False,
                )

                with gr.Accordion("進階設定", open=False):
                    gr.Markdown("**旁白設定**")
                    pptx_denoise_prompt_audio = gr.Checkbox(
                        value=False,
                        label="參考音訊增強",
                        elem_classes=["switch-toggle"],
                        info="產生旁白前先對參考音訊降噪。",
                    )
                    pptx_normalize_text = gr.Checkbox(
                        value=False,
                        label="文字正規化",
                        elem_classes=["switch-toggle"],
                        info="使用 wetext 正規化數字、日期與縮寫。",
                    )
                    pptx_cfg_value = gr.Slider(
                        minimum=1.0,
                        maximum=3.0,
                        value=2.0,
                        step=0.1,
                        label="CFG",
                        info="數值越高越貼近參考音訊與逐字稿，越低變化較多。",
                    )
                    pptx_dit_steps = gr.Slider(
                        minimum=1,
                        maximum=50,
                        value=10,
                        step=1,
                        label="LocDiT steps",
                        info="步數越高可能提升品質，但產生旁白的速度較慢。",
                    )
                    pause_seconds = gr.Slider(
                        minimum=0.0,
                        maximum=2.0,
                        value=PPTX_DEFAULT_PAUSE_SECONDS,
                        step=0.05,
                        label="換頁停頓秒數",
                        info="每頁的順序是：換頁 → 停頓 → 旁白 → 停頓 → 換下一頁。",
                    )

                    gr.Markdown("**字幕輸出**")
                    enable_subtitles = gr.Checkbox(
                        value=True,
                        label="產生字幕檔",
                        elem_classes=["switch-toggle"],
                        info="開啟後，會根據每頁備忘稿產生 SRT 字幕檔。",
                    )
                    burn_subtitles = gr.Checkbox(
                        value=True,
                        label="將字幕燒錄到影片",
                        elem_classes=["switch-toggle"],
                        info="需同時開啟「產生字幕檔」。燒錄後，字幕會固定顯示在影片畫面上。",
                    )
                    subtitle_text_colour = gr.ColorPicker(
                        value=PPTX_SUBTITLE_TEXT_COLOUR,
                        label="字幕文字顏色",
                    )
                    subtitle_outline_colour = gr.ColorPicker(
                        value=PPTX_SUBTITLE_OUTLINE_COLOUR,
                        label="字幕外框顏色",
                    )

                pptx_run_btn = gr.Button(
                    "請先上傳 PPTX",
                    variant="primary",
                    size="lg",
                    interactive=False,
                )

            with gr.Column(scale=3):
                pptx_video_output = gr.Video(label="輸出影片")
                pptx_subtitle_output = gr.File(label="字幕 SRT")
                pptx_status = gr.Markdown(
                    "### 使用步驟\n"
                    "1. 上傳 `.pptx`，確認每頁備忘稿已填好旁白內容\n"
                    "2. 上傳或錄製一段參考音訊（建議 45 秒內）\n"
                    "3. 填入參考音訊的逐字稿，或按「自動辨識參考音訊」\n"
                    "4. 視需要調整進階設定\n"
                    "5. 按「製作影片」"
                )

        button_inputs = [pptx_block_reason, pptx_reference_wav, pptx_transcript_text]

        pptx_file.change(
            fn=_announce_pptx,
            inputs=[pptx_file],
            outputs=[pptx_block_reason],
        ).then(
            fn=_run_button_state,
            inputs=button_inputs,
            outputs=[pptx_run_btn],
            queue=False,
        )

        for _component in (pptx_reference_wav, pptx_transcript_text):
            _component.change(
                fn=_run_button_state,
                inputs=button_inputs,
                outputs=[pptx_run_btn],
                queue=False,
            )

        pptx_reference_wav.change(
            fn=lambda audio_path: gr.update(interactive=bool(audio_path)),
            inputs=[pptx_reference_wav],
            outputs=[pptx_transcribe_btn],
            queue=False,
        )

        pptx_sample_transcript_btn.click(
            fn=lambda: REFERENCE_AUDIO_SAMPLE_TEXT,
            outputs=[pptx_transcript_text],
            queue=False,
        )

        pptx_transcribe_btn.click(
            fn=_run_asr,
            inputs=[pptx_reference_wav],
            outputs=[pptx_transcript_text],
            show_progress=True,
            concurrency_id="gpu",
        )

        run_event = pptx_run_btn.click(
            fn=lambda: gr.update(value="製作中…", interactive=False),
            outputs=[pptx_run_btn],
            queue=False,
        ).then(
            fn=_generate_pptx,
            inputs=[
                pptx_file,
                pptx_reference_wav,
                pptx_transcript_text,
                pptx_cfg_value,
                pptx_normalize_text,
                pptx_denoise_prompt_audio,
                pptx_dit_steps,
                pause_seconds,
                enable_subtitles,
                narration_source_language,
                translation_language,
                burn_subtitles,
                subtitle_text_colour,
                subtitle_outline_colour,
            ],
            outputs=[pptx_video_output, pptx_subtitle_output, pptx_status],
            show_progress=True,
            api_name="generate_pptx_video",
            concurrency_id="gpu",
        )

        run_event.then(
            fn=_run_button_state,
            inputs=button_inputs,
            outputs=[pptx_run_btn],
            queue=False,
        )

    return interface


def run_demo(
    server_name: str = "127.0.0.1",
    server_port: int = 8808,
    show_error: bool = False,
    model_id: str = "openbmb/VoxCPM2",
):
    demo = VoxCPMDemo(model_id=model_id)
    interface = create_demo_interface(demo)
    interface.queue(max_size=10, default_concurrency_limit=1).launch(
        theme=_APP_THEME,
        css=_CUSTOM_CSS,
        server_name=server_name,
        server_port=server_port,
        show_error=show_error,
        share=True
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        default="openbmb/VoxCPM2",
        help="Local path or HuggingFace repo ID (default: openbmb/VoxCPM2)",
    )
    parser.add_argument("--port", type=int, default=8808, help="Server port")
    args = parser.parse_args()
    run_demo(model_id=args.model_id, server_port=args.port)
