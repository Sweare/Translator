"""
Offline translation with Meta's NLLB-200 model (200 languages, runs on the GPU).
The model is downloaded once (~5 GB for 1.3B, ~2.5 GB for 600M) and then works offline.
"""

import re
import threading
from pathlib import Path

# A local fp16 safetensors copy (converted once, see models/) is used when present;
# otherwise the model is downloaded from Hugging Face.
_LOCAL = Path(__file__).parent / "models" / "nllb-200-distilled-1.3B"
DEFAULT_MODEL = str(_LOCAL) if (_LOCAL / "model.safetensors").exists() else "facebook/nllb-200-distilled-1.3B"

# Whisper / app language code -> NLLB (FLORES-200) code
NLLB_CODES = {
    "en": "eng_Latn", "hu": "hun_Latn", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn",
    "it": "ita_Latn", "pt": "por_Latn", "pl": "pol_Latn", "ro": "ron_Latn", "cs": "ces_Latn",
    "sk": "slk_Latn", "nl": "nld_Latn", "ru": "rus_Cyrl", "uk": "ukr_Cyrl", "tr": "tur_Latn",
    "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans", "zh-CN": "zho_Hans", "zh-TW": "zho_Hant",
    "yue": "yue_Hant", "ar": "arb_Arab", "hi": "hin_Deva", "th": "tha_Thai", "vi": "vie_Latn",
    "id": "ind_Latn", "ms": "zsm_Latn", "tl": "tgl_Latn", "sv": "swe_Latn", "fi": "fin_Latn",
    "da": "dan_Latn", "no": "nob_Latn", "el": "ell_Grek", "he": "heb_Hebr", "bg": "bul_Cyrl",
    "hr": "hrv_Latn", "sr": "srp_Cyrl", "sl": "slv_Latn", "fa": "pes_Arab", "bn": "ben_Beng",
    "ta": "tam_Taml", "ur": "urd_Arab", "ca": "cat_Latn", "lt": "lit_Latn", "lv": "lvs_Latn",
    "et": "est_Latn",
}


class LocalTranslator:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = self._tok = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            import torch
            import transformers
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            transformers.logging.set_verbosity_error()
            transformers.logging.disable_progress_bar()
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            if torch.cuda.is_available():
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name, dtype=torch.float16).to("cuda").eval()
            else:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).eval()

    @staticmethod
    def supports(lang: str) -> bool:
        return lang in NLLB_CODES

    def translate(self, texts, src: str, tgt: str):
        """Translate a list of strings from src to tgt (app/Whisper language codes)."""
        import torch
        self.load()
        if src not in NLLB_CODES or tgt not in NLLB_CODES:
            raise ValueError(f"Language not supported by NLLB: {src} -> {tgt}")
        self._tok.src_lang = NLLB_CODES[src]
        if src in ("zh", "zh-CN", "zh-TW", "yue", "ja"):
            # Whisper separates CJK phrases with spaces; NLLB expects punctuation
            texts = ["，".join(t.split()) for t in texts]
        out = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            enc = self._tok(batch, return_tensors="pt", padding=True).to(self._model.device)
            with torch.inference_mode():
                gen = self._model.generate(
                    **enc, forced_bos_token_id=self._tok.convert_tokens_to_ids(NLLB_CODES[tgt]),
                    max_new_tokens=int(enc["input_ids"].shape[1] * 2.5) + 10,  # no runaway output
                    num_beams=4, no_repeat_ngram_size=4, repetition_penalty=1.15)
            out.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
        if tgt not in ("zh", "zh-CN", "zh-TW", "yue", "ja", "ko"):
            # drop untranslated leftovers like "呀" and tidy the punctuation around them
            out = [re.sub(r"\s*[぀-ヿ㐀-鿿가-힯]+[，,]?\s*", " ", t).strip(" ,") for t in out]
        return out
