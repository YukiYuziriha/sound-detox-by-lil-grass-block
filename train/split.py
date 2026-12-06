"""Deterministic pack-level train/val/test split with zero pack, author, or duplicate leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from config import load_config
from src.renderer import parse_fxp
from src.search import is_arp_preset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "index" / "metadata.json"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"

SERUM1_PRESETS_ROOT = Path(r"C:\Users\rando\Documents\Xfer\Serum Presets\Presets").resolve()
SERUM2_PRESETS_ROOT = Path(r"C:\Users\rando\Documents\Xfer\Serum 2 Presets\Presets").resolve()

SUPPORTED_EXTENSIONS = {".fxp", ".serumpreset"}

# Core v1 pack assignments (sticky from v1/v2; zero silent fallbacks).
PACK_SPLIT_MAP: dict[str, tuple[str, str]] = {
    # Train (core)
    "S1/DefRock Sounds Suite Bundle": ("train", "pack:S1/DefRock Sounds Suite Bundle"),
    "S2/! AMLegendary Serum Bank 10.02.2025": ("train", "pack:S2/! AMLegendary Serum Bank 10.02.2025"),
    "S1/default": ("train", "pack:S1/default"),
    "S1/Neon Pop Serum Bank [Created by @beatsfez @iamsynthetic_]": (
        "train",
        "pack:S1/Neon Pop Serum Bank [Created by @beatsfez @iamsynthetic_]",
    ),
    # Val (core, sticky)
    "S2/Make Pop Music - Poptopia Presets": ("val", "vendor:make_pop_music"),
    "S1/@sunboy.ww @prodkrey - SOUL Serum Bank": ("val", "pack:S1/@sunboy.ww @prodkrey - SOUL Serum Bank"),
    "S1/Splice": ("val", "vendor:splice"),
    "S2/Splice": ("val", "vendor:splice"),
    # Test (core, sticky)
    "S2/Cymatics - Ultimate Serum Bank (VENOM)": ("test", "vendor:cymatics"),
    "S1/Cymatics - Titan Serum Expansion - Presets": ("test", "vendor:cymatics"),
}

# Explicit sub-pack / vendor mapping for S2/iBenji (complex_v2 domain, sticky from v2).
IBENJI_SUBPACK_MAP: dict[str, tuple[str, str]] = {
    # Train
    "S2/iBenji/IBENJI PRESETS": ("train", "vendor:ibenji"),
    "S2/iBenji/IBENJI PRIVATE PACK 6": ("train", "vendor:ibenji"),
    "S2/iBenji/IBENJI PRIVATE PACK 6 LITE": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM 2 PRIVATE PACK 4": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM 2 PRIVATE PACK 5": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM PRIVATE PACK 01": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM PRIVATE PACK  02": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM PRIVATE PACK  03": ("train", "vendor:ibenji"),
    "S2/iBenji/SERUM DRUMS PACK": ("train", "vendor:ibenji"),
    "S2/iBenji/iBenji REESE BASS": ("train", "vendor:ibenji"),
    "S2/iBenji/JUNGLE PRESETS": ("train", "vendor:ibenji"),
    "S2/iBenji/User": ("train", "vendor:ibenji"),
    "S2/iBenji/_root_singles": ("train", "vendor:ibenji"),
    "S2/iBenji/NEW TUNES PRESETS": ("train", "vendor:ibenji"),
    "S2/iBenji/S1 Presets": ("train", "vendor:ibenji"),
    "S2/iBenji/XLNT-Wooktronic Serum Presets": ("train", "vendor:xlnt"),
    "S2/iBenji/XLNTSOUND Drops Only XOXO Vol. 1 Serum 2 Presets": ("train", "vendor:xlnt"),
    "S2/iBenji/XLNT Drops Only Knocked Up Vol.1": ("train", "vendor:xlnt"),
    "S2/iBenji/Packs/Armaku": ("train", "vendor:armaku"),
    "S2/iBenji/FORBIDDEN SAMPLES UK Sound Vol. 1": ("train", "vendor:shadow_forbidden"),
    "S2/iBenji/Shadow Samples - UK Bass Vol. 4 (Serum 2 Presets)": ("train", "vendor:shadow_forbidden"),
    "S2/iBenji/SW - CYBER SYNTHS [VSD]": ("train", "vendor:sonicweaponry"),
    # Val (sticky)
    "S2/iBenji/Splice": ("val", "vendor:splice"),
    "S2/iBenji/SPLICE PRESETS": ("val", "vendor:splice"),
    "S2/iBenji/S1 Presets/Splice": ("val", "vendor:splice"),
    "S2/iBenji/Packs/PRIVATE PACK": ("val", "vendor:splice"),
    "S2/iBenji/Packs/VELLUM": ("val", "vendor:splice"),
    "S2/iBenji/Avant - Aweminus Serum 2 Vol. 1 Presets": ("val", "vendor:aweminus"),
    "S2/iBenji/Packs/Virtual Riot": ("val", "vendor:virtual_riot"),
    # Test (sticky)
    "S2/iBenji/Packs/EvoSounds": ("test", "vendor:evosounds"),
    "S2/iBenji/Packs/STRANJAH": ("test", "vendor:stranjah"),
    "S2/iBenji/Packs/Black Octopus Sound": ("test", "vendor:black_octopus_voe"),
    "S2/iBenji/Packs/Noise Dept": ("test", "vendor:noise_dept"),
}

# Grab-bag / compilation folders deprioritized during canonical SHA-256 deduplication.
_DEDUP_GRAB_BAG_PACKS = frozenset(
    {
        "S2/iBenji/NEW TUNES PRESETS",
        "S2/iBenji/IBENJI PRIVATE PACK 6 LITE",
        "S2/iBenji/User",
        "S2/iBenji/_root_singles",
        "S2/iBenji/S1 Presets",
    }
)

# Serum 2 Factory split by normalized presetAuthor (sticky from v2; also aligns with new_v3 vendors).
S2_FACTORY_VAL_AUTHORS = frozenset({"splice", "synthhacker", "audiotent"})
S2_FACTORY_TEST_AUTHORS = frozenset({"cfa-sound", "level 8", "@mrbillstunes", "caster"})

# Explicit vendor alias rules matched against normalized leaf-pack name (order: longest/specific first).
_VENDOR_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("basicwavez.com", "vendor:basic_wavez"),
    ("basic wavez", "vendor:basic_wavez"),
    ("dreams vol 4", "vendor:basic_wavez"),  # filenames: BW DV4 - ...
    ("studio tronnic", "vendor:tronnic_audio"),
    ("tronnic audio", "vendor:tronnic_audio"),
    ("make pop music", "vendor:make_pop_music"),
    ("makepopmusic", "vendor:make_pop_music"),
    ("synthhacker", "vendor:synthhacker"),
    ("synth hacker", "vendor:synthhacker"),
    ("sam smyers", "vendor:sam_smyers"),
    ("sound factory", "vendor:sound_factory"),
    ("voltage club sounds", "vendor:sound_factory"),  # presetAuthor == Sound Factory
    ("audiotent", "vendor:audiotent"),
    ("evosounds", "vendor:evosounds"),
    ("deceiver8", "vendor:evosounds"),
    ("cymatics", "vendor:cymatics"),
    ("7 skies", "vendor:7_skies"),
    ("nest", "vendor:nest"),
    ("pml", "vendor:pml"),
    ("dropgun", "vendor:dropgun"),
    ("standalone music", "vendor:standalone_music"),
    ("stickz", "vendor:stickz"),
    ("vandalism", "vendor:vandalism"),
    ("audentity", "vendor:audentity"),
    ("siik sounds", "vendor:siik_sounds"),
    ("slctd collections", "vendor:siik_sounds"),
    ("abt sounds", "vendor:abt_sounds"),
    ("lunara serum 2 bank", "vendor:abt_sounds"),
    ("midnight", "vendor:abt_sounds"),
    ("moment", "vendor:moment"),
    ("loopsy", "vendor:loopsy_store"),
    ("kllr", "vendor:kllr"),
    ("morph modern tech house", "vendor:kllr"),
    ("mojulate", "vendor:mojulate"),
    ("big z", "vendor:big_z"),
    ("bvker", "vendor:bvker"),
    ("modeaudio", "vendor:modeaudio"),
    ("unwav", "vendor:unwav"),
    ("toolroom", "vendor:toolroom"),
    ("mercurial tones", "vendor:mercurial_tones"),
    ("sonance sounds", "vendor:sonance_sounds"),
    ("acid sound kit", "vendor:acid_sound_kit"),
    ("mirage afro house", "vendor:mirage_afro_house"),
    ("resonance sound", "vendor:resonance_sound"),
    ("dansyn", "vendor:dansyn"),
    ("@prod deshun", "vendor:prod_deshun"),
    ("metal phonk", "vendor:alt_sounds"),
    ("phonk kong", "vendor:phonk_kong"),
    ("thm", "vendor:thm"),
    ("back2hell", "vendor:back2hell"),
    ("anorre", "vendor:anorre"),
    ("cisum", "vendor:cisum"),
    ("kawaii serum2 preset by midy", "vendor:midy"),
    ("whiteout", "vendor:whiteout"),
    ("emp magnifik klub", "vendor:emp_house_anatomy"),
    ("ftmi", "vendor:ftmi"),
    ("bound to divide", "vendor:bound_to_divide"),
)

# Explicit vendor -> split assignment for all non-Factory / non-iBenji packs (zero silent fallbacks).
VENDOR_SPLIT_MAP: dict[str, str] = {
    # Sticky val (matches v1/v2 Factory & core)
    "vendor:splice": "val",
    "vendor:make_pop_music": "val",
    "vendor:synthhacker": "val",
    "vendor:audiotent": "val",
    # Sticky test (matches v1/v2 Factory, core & complex_v2)
    "vendor:cymatics": "test",
    "vendor:evosounds": "test",
    # Sticky train (matches S2/Factory train authors)
    "vendor:7_skies": "train",
    "vendor:nest": "train",
    # New v3 val (~15% of new_v3, genre-diverse: House/Pop/Melodic Techno/Deep House/Techno)
    "vendor:siik_sounds": "val",
    "vendor:audentity": "val",
    "vendor:vandalism": "val",
    # New v3 test (~15% of new_v3, genre-diverse: UKG/Tech/Bass/Indie/Slap/Deep House/Phonk/Ambient)
    "vendor:sam_smyers": "test",
    "vendor:dropgun": "test",
    "vendor:bvker": "test",
    "vendor:modeaudio": "test",
    # New v3 train (~70% of new_v3)
    "vendor:tronnic_audio": "train",
    "vendor:basic_wavez": "train",
    "vendor:sound_factory": "train",
    "vendor:pml": "train",
    "vendor:moment": "train",
    "vendor:stickz": "train",
    "vendor:standalone_music": "train",
    "vendor:abt_sounds": "train",
    "vendor:unwav": "train",
    "vendor:toolroom": "train",
    "vendor:mercurial_tones": "train",
    "vendor:mojulate": "train",
    "vendor:sonance_sounds": "train",
    "vendor:acid_sound_kit": "train",
    "vendor:mirage_afro_house": "train",
    "vendor:loopsy_store": "train",
    "vendor:resonance_sound": "train",
    "vendor:dansyn": "train",
    "vendor:prod_deshun": "train",
    "vendor:kllr": "train",
    "vendor:big_z": "train",
    "vendor:alt_sounds": "train",
    "vendor:phonk_kong": "train",
    "vendor:thm": "train",
    "vendor:back2hell": "train",
    "vendor:anorre": "train",
    "vendor:cisum": "train",
    "vendor:midy": "train",
    "vendor:whiteout": "train",
    "vendor:emp_house_anatomy": "train",
    "vendor:ftmi": "train",
    "vendor:bound_to_divide": "train",
}

_BASS_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(bass|basses|sub|808|reese|reesebass|subbass|midbass|bs|ba|acid|wobble)(?:$|[\s_\-/\\)\].0-9])",
    re.IGNORECASE,
)
_DRUM_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(drum|drums|kick|kicks|snare|snares|clap|claps|hat|hats|hihat|perc|percussion|rim|tom|cymbal|crash|ride)(?:$|[\s_\-/\\)\].0-9])",
    re.IGNORECASE,
)
_FX_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(fx|sfx|riser|risers|downlifter|uplifter|sweep|sweeps|impact|impacts|foley|atmo|atmosphere|noise|transition)(?:$|[\s_\-/\\)\].0-9])",
    re.IGNORECASE,
)

_CAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("chords", re.compile(r"(?:^|[\s_\-/\\(\[])(chord|chords|chrd|stab|stabs)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("keys", re.compile(r"(?:^|[\s_\-/\\(\[])(key|keys|ky|kb|piano|ep|rhodes|organ|clav|marimba|bell|bells|mallet|kalimba)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("vox", re.compile(r"(?:^|[\s_\-/\\(\[])(vox|voice|vocal|vocals|choir|vo)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("brass", re.compile(r"(?:^|[\s_\-/\\(\[])(brass|horn|horns|trumpet|sax|trombone|brs)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("guitar", re.compile(r"(?:^|[\s_\-/\\(\[])(guitar|guitars|gtr|gt)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("pluck", re.compile(r"(?:^|[\s_\-/\\(\[])(pluck|plucks|plk|pl)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("pad", re.compile(r"(?:^|[\s_\-/\\(\[])(pad|pads|pd|strings|drone|swell|texture|ambient)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("lead", re.compile(r"(?:^|[\s_\-/\\(\[])(lead|leads|ld)(?:$|[\s_\-/\\)\].0-9])", re.I)),
    ("synth", re.compile(r"(?:^|[\s_\-/\\(\[])(synth|synths|syn|sy|supersaw)(?:$|[\s_\-/\\)\].0-9])", re.I)),
)


def normalize_text(text: str) -> str:
    """Fix mojibake, normalize Unicode NFKC, strip trademark symbols, and collapse punctuation."""
    s = text.replace("┬о", "®").replace("â„¢", "™")
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("®", "").replace("™", "")
    s = re.sub(r"[^a-zA-Z0-9@]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def resolve_vendor_from_leaf(leaf_name: str) -> str:
    """Map a normalized leaf-pack name to an explicit canonical vendor key."""
    norm = normalize_text(leaf_name)
    for prefix, vendor_key in _VENDOR_PREFIX_RULES:
        if norm.startswith(prefix) or f" {prefix} " in f" {norm} ":
            return vendor_key
    raise ValueError(f"Unmapped new_v3 vendor for leaf pack {leaf_name!r} (normalized={norm!r})")


def is_bass_preset(item: dict[str, Any]) -> bool:
    """Return True if a preset name or parent folder indicates a bass patch."""
    name = str(item.get("preset_name", ""))
    pp = Path(str(item.get("preset_path", "")))
    return bool(_BASS_PATTERN.search(name) or _BASS_PATTERN.search(pp.parent.name) or "Bass" in pp.parts)


def is_drum_preset(item: dict[str, Any]) -> bool:
    """Return True if a preset name or folder indicates a drum/percussion patch."""
    name = str(item.get("preset_name", ""))
    pp = Path(str(item.get("preset_path", "")))
    return bool(_DRUM_PATTERN.search(name) or any(_DRUM_PATTERN.search(part) for part in pp.parts))


def is_fx_preset(item: dict[str, Any]) -> bool:
    """Return True if a preset name or folder indicates an FX/transition patch."""
    name = str(item.get("preset_name", ""))
    pp = Path(str(item.get("preset_path", "")))
    return bool(_FX_PATTERN.search(name) or any(_FX_PATTERN.search(part) for part in pp.parts))


def classify_category(item: dict[str, Any], s2_tags: list[str] | None = None) -> str:
    """Assign a single primary sound category from name, folder hierarchy, and S2 tags."""
    if is_arp_preset(item):
        return "arp"
    if is_drum_preset(item):
        return "drum"
    if is_fx_preset(item):
        return "fx"
    if is_bass_preset(item):
        return "bass"

    name = str(item.get("preset_name", ""))
    pp = Path(str(item.get("preset_path", "")))
    parent = pp.parent.name
    for cat, pat in _CAT_PATTERNS:
        if pat.search(name) or pat.search(parent):
            return cat

    tags_low = {t.lower() for t in (s2_tags or [])}
    for cat in ("bass", "lead", "pad", "pluck", "keys", "chords", "vox", "brass", "guitar", "synth"):
        if cat in tags_low:
            return cat
    if "arp" in tags_low or "seq" in tags_low:
        return "arp"
    return "other"


def assign_random_split(patch_id: str) -> str:
    """Deterministically assign synthetic/random patches 80/10/10 across train/val/test."""
    bucket = int.from_bytes(hashlib.sha256(patch_id.encode("utf-8")).digest()[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _read_s2_meta(preset_path: Path) -> dict[str, Any]:
    """Read the fast JSON header from a .SerumPreset file without decompressing its payload."""
    import serum2_preset_loader

    meta = serum2_preset_loader.read_preset_metadata(str(preset_path))
    return meta if isinstance(meta, dict) else {}


def _compute_fast_hashes(preset_path: Path, s2_meta: dict[str, Any] | None = None) -> tuple[str, str]:
    """Compute (file_sha256, content_hash) quickly for .fxp and .SerumPreset files."""
    h = hashlib.sha256()
    with open(preset_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    file_hash = h.hexdigest()

    ext = preset_path.suffix.lower()
    if ext == ".fxp":
        try:
            fp_chunk = parse_fxp(preset_path).chunk
            payload = fp_chunk
            if fp_chunk[:1] == b"x":
                try:
                    payload = zlib.decompress(fp_chunk)
                except zlib.error:
                    payload = fp_chunk
            content_hash = "fxp:" + hashlib.sha256(payload).hexdigest()
        except Exception:
            content_hash = "raw:" + file_hash
    elif ext == ".serumpreset":
        meta = s2_meta if s2_meta is not None else _read_s2_meta(preset_path)
        hdr_hash = str(meta.get("hash") or "").strip()
        if len(hdr_hash) >= 16:
            content_hash = "s2hdr:" + hdr_hash.lower()
        else:
            content_hash = "raw:" + file_hash
    else:
        content_hash = "raw:" + file_hash

    return file_hash, content_hash


def _get_library_roots() -> list[tuple[str, Path]]:
    """Return [(root_tag, resolved_root_path), ...] from config.json preset_libraries."""
    cfg = load_config()
    roots: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for lib in cfg.preset_libraries:
        if not lib.enabled or not lib.path.is_dir():
            continue
        rp = lib.path.resolve()
        norm = os.path.normcase(str(rp))
        if norm in seen:
            continue
        seen.add(norm)
        if rp == SERUM1_PRESETS_ROOT or "serum presets" in str(rp).lower():
            tag = "S1"
        elif rp == SERUM2_PRESETS_ROOT or "serum 2 presets" in str(rp).lower():
            tag = "S2"
        else:
            tag = lib.name
        roots.append((tag, rp))
    if not roots:
        roots = [("S1", SERUM1_PRESETS_ROOT), ("S2", SERUM2_PRESETS_ROOT)]
    return roots


def _ibenji_subpack_key(rel: Path) -> str:
    """Map a path relative to SERUM2_PRESETS_ROOT inside iBenji/... to its canonical sub-pack key."""
    if len(rel.parts) == 2:
        return "S2/iBenji/_root_singles"
    sub1 = rel.parts[1]
    if sub1 == "Packs" and len(rel.parts) >= 4:
        return f"S2/iBenji/Packs/{rel.parts[2]}"
    if sub1 == "S1 Presets":
        if len(rel.parts) >= 4 and rel.parts[2] == "Splice":
            return "S2/iBenji/S1 Presets/Splice"
        return "S2/iBenji/S1 Presets"
    return f"S2/iBenji/{sub1}"


def _extract_new_v3_leaf(root_tag: str, rel: Path) -> tuple[str, str]:
    """Return (pack_id, leaf_name_for_vendor_resolution) for a new_v3 preset."""
    if len(rel.parts) == 1:
        # Root-level preset file (e.g. S2/2025_11_21_PML BS Eat Your Man.SerumPreset)
        stem = rel.stem
        # Strip leading date prefix YYYY_MM_DD_ if present
        cleaned = re.sub(r"^\d{4}_\d{2}_\d{2}_", "", stem)
        return f"{root_tag}/_root_singles", cleaned

    top = rel.parts[0]
    if root_tag == "S2" and top == "User" and len(rel.parts) >= 3:
        sub1 = rel.parts[1]
        if sub1 == "Packs":
            # S2/User/Packs/<vendor_dir>/<leaf_pack>/... OR S2/User/Packs/<leaf_pack>/...
            if len(rel.parts) >= 4:
                # Check if rel.parts[2] is a container/vendor folder holding sub-packs (len >= 5 means file inside sub-pack)
                # Note: Audentity MT Illusion 1/2 hold presets directly at len == 4 (Packs / Audentity / file.SerumPreset)
                parent_dir = rel.parts[2]
                child = rel.parts[3]
                if len(rel.parts) >= 5 or not child.lower().endswith((".fxp", ".serumpreset")):
                    return f"S2/User/Packs/{parent_dir}/{child}", child
                return f"S2/User/Packs/{parent_dir}", parent_dir
            return f"S2/User/Packs/{rel.parts[2]}", rel.parts[2]
        if sub1 == "TEKNEEZ" and len(rel.parts) >= 4:
            return f"S2/User/TEKNEEZ/{rel.parts[2]}", rel.parts[2]
        return f"S2/User/{sub1}", sub1

    if root_tag == "S2" and top in ("TikTok", "! rndm", "! dnc") and len(rel.parts) >= 3:
        return f"S2/{top}/{rel.parts[1]}", rel.parts[1]

    return f"{root_tag}/{top}", top


def classify_preset(
    item: dict[str, Any],
    roots: list[tuple[str, Path]] | None = None,
    s2_meta: dict[str, Any] | None = None,
) -> tuple[str, str, str, str]:
    """Return (split, pack_id, vendor_key, domain) for a preset with strict explicit mapping."""
    resolved = Path(str(item["preset_path"])).resolve()
    synth = str(item.get("synth", "serum2" if resolved.suffix.lower() == ".serumpreset" else "serum1"))
    search_roots = roots or [("S1", SERUM1_PRESETS_ROOT), ("S2", SERUM2_PRESETS_ROOT)]

    root_tag = ""
    rel: Path | None = None
    for tag, root in search_roots:
        try:
            rel = resolved.relative_to(root)
            root_tag = tag
            break
        except ValueError:
            continue

    if rel is None or not rel.parts:
        raise ValueError(f"Preset path is outside configured preset_libraries roots: {resolved}")

    top = rel.parts[0] if len(rel.parts) > 1 else "(root)"
    base_pack = f"{root_tag}/{top}"

    # 1. Core domain: S2/Factory (split by normalized presetAuthor) + v1 core packs
    if base_pack == "S2/Factory" and synth == "serum2":
        meta = s2_meta if s2_meta is not None else _read_s2_meta(resolved)
        author_raw = str(meta.get("presetAuthor") or "").strip() or "(unknown)"
        author_low = author_raw.lower()
        # Normalize known Factory authors to canonical vendor keys when they match external packs
        if author_low in ("splice", "synthhacker", "audiotent"):
            vendor_key = f"vendor:{author_low}"
        elif author_low == "7 skies":
            vendor_key = "vendor:7_skies"
        elif author_low == "nest acoustics":
            vendor_key = "vendor:nest"
        else:
            vendor_key = f"s2_author:{author_low}"

        if author_low in S2_FACTORY_VAL_AUTHORS:
            split = "val"
        elif author_low in S2_FACTORY_TEST_AUTHORS:
            split = "test"
        else:
            split = "train"
        return split, f"S2/Factory/{author_raw}", vendor_key, "core"

    # Mirror S2/S2 -> same as Factory (hash dedup collapses it anyway)
    if base_pack == "S2/S2" and synth == "serum2":
        meta = s2_meta if s2_meta is not None else _read_s2_meta(resolved)
        author_raw = str(meta.get("presetAuthor") or "").strip() or "(unknown)"
        author_low = author_raw.lower()
        if author_low in S2_FACTORY_VAL_AUTHORS:
            split = "val"
        elif author_low in S2_FACTORY_TEST_AUTHORS:
            split = "test"
        else:
            split = "train"
        return split, f"S2/S2/{author_raw}", f"s2_author:{author_low}", "core"

    if base_pack == "S2/iBenji":
        subpack = _ibenji_subpack_key(rel)
        if subpack not in IBENJI_SUBPACK_MAP:
            raise ValueError(f"Unmapped S2/iBenji sub-pack {subpack!r} for preset {resolved}")
        split, vendor_key = IBENJI_SUBPACK_MAP[subpack]
        return split, subpack, vendor_key, "complex_v2"

    if base_pack in PACK_SPLIT_MAP:
        split, vendor_key = PACK_SPLIT_MAP[base_pack]
        if top == "DefRock Sounds Suite Bundle" and len(rel.parts) > 2:
            pack_id = f"{root_tag}/DefRock/{rel.parts[1]}"
        else:
            pack_id = base_pack
        return split, pack_id, vendor_key, "core"

    # 2. New v3 packs: leaf-pack vendor normalization + explicit VENDOR_SPLIT_MAP
    pack_id, leaf_name = _extract_new_v3_leaf(root_tag, rel)
    vendor_key = resolve_vendor_from_leaf(leaf_name)
    if vendor_key not in VENDOR_SPLIT_MAP:
        raise ValueError(f"Vendor {vendor_key!r} (from {pack_id!r}) missing from VENDOR_SPLIT_MAP.")
    split = VENDOR_SPLIT_MAP[vendor_key]
    return split, pack_id, vendor_key, "new_v3"


def _load_v1_group_lookup(metadata_path: Path) -> tuple[dict[str, int], list[list[int]], dict[str, int], int]:
    """Load existing metadata.json path->group_id and duplicate groups read-only if present."""
    if not metadata_path.is_file():
        return {}, [], {}, 0
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    v1_presets: list[dict[str, Any]] = meta.get("presets", [])
    v1_dup_groups: list[list[int]] = meta.get("duplicate_groups", [])
    path_to_gid: dict[str, int] = {}
    path_to_v1_idx: dict[str, int] = {}
    max_gid = -1
    for idx, item in enumerate(v1_presets):
        norm = os.path.normcase(str(Path(str(item["preset_path"])).resolve()))
        gid = int(item.get("group_id", idx))
        path_to_gid[norm] = gid
        path_to_v1_idx[norm] = idx
        if gid > max_gid:
            max_gid = gid
    return path_to_gid, v1_dup_groups, path_to_v1_idx, max_gid + 1


def scan_config_presets(metadata_path: Path = DEFAULT_METADATA_PATH) -> tuple[list[dict[str, Any]], dict[str, Any], list[list[str]]]:
    """Scan config.json preset_libraries (skipping junctions), compute hashes, and deduplicate canonically."""
    roots = _get_library_roots()
    ignored_exts: Counter[str] = Counter()
    seen_paths: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for _tag, root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            # Prune Windows junctions / symlinks (e.g. S2/S1 Presets -> Serum Presets/Presets)
            dirnames[:] = [
                d for d in sorted(dirnames) if not (dp / d).is_symlink() and not (dp / d).is_junction()
            ]
            for fn in sorted(filenames):
                p = dp / fn
                ext = p.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    ignored_exts[ext or "(no_ext)"] += 1
                    continue
                resolved = p.resolve()
                norm_path = os.path.normcase(str(resolved))
                if norm_path in seen_paths:
                    continue
                seen_paths.add(norm_path)

                synth = "serum2" if ext == ".serumpreset" else "serum1"
                s2_meta = _read_s2_meta(resolved) if synth == "serum2" else None
                split, pack_id, vendor_key, domain = classify_preset(
                    {"preset_path": str(resolved), "synth": synth},
                    roots=roots,
                    s2_meta=s2_meta,
                )
                file_hash, content_hash = _compute_fast_hashes(resolved, s2_meta=s2_meta)

                if domain == "core":
                    prio = 0
                elif pack_id in _DEDUP_GRAB_BAG_PACKS:
                    prio = 3
                elif domain == "complex_v2":
                    prio = 1
                else:
                    prio = 2

                rec: dict[str, Any] = {
                    "preset_path": str(resolved),
                    "norm_path": norm_path,
                    "preset_name": resolved.stem,
                    "synth": synth,
                    "split": split,
                    "pack_id": pack_id,
                    "vendor_key": vendor_key,
                    "domain": domain,
                    "file_hash": file_hash,
                    "content_hash": content_hash,
                    "priority": prio,
                }
                if s2_meta is not None:
                    if s2_meta.get("version") is not None:
                        rec["s2_version"] = str(s2_meta["version"])
                    if isinstance(s2_meta.get("tags"), list):
                        rec["s2_tags"] = [str(t) for t in s2_meta["tags"]]
                    if s2_meta.get("presetAuthor"):
                        rec["s2_author"] = str(s2_meta["presetAuthor"]).strip()
                candidates.append(rec)

    # Sort deterministically by dedup priority so core packs & primary vendor packs win over grab-bags.
    candidates.sort(key=lambda r: (r["priority"], r["pack_id"], r["norm_path"]))

    seen_file_hash: dict[str, dict[str, Any]] = {}
    seen_content_hash: dict[str, dict[str, Any]] = {}
    dup_pairs: Counter[tuple[str, str]] = Counter()
    dropped_file = 0
    dropped_content = 0
    kept: list[dict[str, Any]] = []

    for c in candidates:
        fh = c["file_hash"]
        ch = c["content_hash"]
        if fh in seen_file_hash:
            dropped_file += 1
            dup_pairs[(seen_file_hash[fh]["pack_id"], c["pack_id"])] += 1
            continue
        if ch in seen_content_hash:
            dropped_content += 1
            dup_pairs[(seen_content_hash[ch]["pack_id"], c["pack_id"])] += 1
            continue
        seen_file_hash[fh] = c
        seen_content_hash[ch] = c
        kept.append(c)

    # Restore existing group_ids where present and assign fresh unique group_ids to new presets.
    v1_path_to_gid, v1_dup_groups, v1_path_to_idx, next_gid = _load_v1_group_lookup(metadata_path)
    v1_idx_to_norm: dict[int, str] = {idx: norm for norm, idx in v1_path_to_idx.items()}
    kept_norms = {r["norm_path"] for r in kept}

    for r in kept:
        if r["norm_path"] in v1_path_to_gid:
            r["group_id"] = v1_path_to_gid[r["norm_path"]]
        else:
            r["group_id"] = next_gid
            next_gid += 1

    # Preserve existing duplicate groups (including fingerprint-level near-duplicates) whose members survive.
    surviving_groups: list[list[str]] = []
    for grp in v1_dup_groups:
        norms = [v1_idx_to_norm[i] for i in grp if i in v1_idx_to_norm and v1_idx_to_norm[i] in kept_norms]
        if len(norms) >= 2:
            surviving_groups.append(norms)

    dedup_stats = {
        "total_scanned_serum_files": len(candidates),
        "dropped_by_file_hash": dropped_file,
        "dropped_by_content_hash": dropped_content,
        "unique_kept": len(kept),
        "ignored_non_serum_extensions": dict(sorted(ignored_exts.items())),
        "top_duplicate_pairs": [
            {"kept_pack": k, "dropped_pack": d, "count": cnt}
            for (k, d), cnt in dup_pairs.most_common(30)
        ],
    }
    return kept, dedup_stats, surviving_groups


def build_splits(
    metadata_path: Path = DEFAULT_METADATA_PATH,
    out_path: Path = DEFAULT_SPLITS_PATH,
    source: str = "config",
) -> dict[str, Any]:
    """Generate pack-level splits, assert zero leakage, and write splits.json."""
    if source == "metadata":
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        presets_in: list[dict[str, Any]] = meta.get("presets", [])
        raw_dup_groups: list[list[int]] = meta.get("duplicate_groups", [])
        roots = _get_library_roots()
        records_raw: list[dict[str, Any]] = []
        for idx, item in enumerate(presets_in):
            resolved = Path(str(item["preset_path"])).resolve()
            synth = str(item.get("synth", "serum1"))
            s2_meta = _read_s2_meta(resolved) if synth == "serum2" and resolved.is_file() else None
            split, pack_id, vendor_key, domain = classify_preset(item, roots=roots, s2_meta=s2_meta)
            fh, ch = _compute_fast_hashes(resolved, s2_meta=s2_meta) if resolved.is_file() else ("", "")
            rec_in = {
                "preset_path": str(resolved),
                "norm_path": os.path.normcase(str(resolved)),
                "preset_name": str(item.get("preset_name", resolved.stem)),
                "synth": synth,
                "split": split,
                "pack_id": pack_id,
                "vendor_key": vendor_key,
                "domain": domain,
                "file_hash": fh,
                "content_hash": ch,
                "group_id": int(item.get("group_id", idx)),
            }
            if s2_meta is not None and isinstance(s2_meta.get("tags"), list):
                rec_in["s2_tags"] = [str(t) for t in s2_meta["tags"]]
            records_raw.append(rec_in)
        dup_norm_groups = [
            [records_raw[i]["norm_path"] for i in grp if 0 <= i < len(records_raw)]
            for grp in raw_dup_groups
        ]
        dedup_stats: dict[str, Any] = {
            "source": "metadata",
            "total_scanned_serum_files": len(records_raw),
            "unique_kept": len(records_raw),
        }
    else:
        records_raw, dedup_stats, dup_norm_groups = scan_config_presets(metadata_path=metadata_path)
        dedup_stats["source"] = "config"

    by_path: dict[str, dict[str, Any]] = {}
    by_norm: dict[str, dict[str, Any]] = {}
    vendor_splits: dict[str, set[str]] = defaultdict(set)
    vendor_summary: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"split": "", "domains": set(), "packs": set(), "total": 0, "non_arp": 0, "serum1": 0, "serum2": 0}
    )
    file_hash_splits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    content_hash_splits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    pack_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"split": "", "domain": "", "vendor_key": "", "synth": Counter(), "total": 0, "non_arp": 0, "bass": 0, "drum": 0, "fx": 0}
    )

    for rec_in in records_raw:
        resolved_str = rec_in["preset_path"]
        s2_tags = rec_in.get("s2_tags")
        arp = is_arp_preset(rec_in)
        bass = (not arp) and is_bass_preset(rec_in)
        drum = is_drum_preset(rec_in)
        fx = is_fx_preset(rec_in)
        cat = classify_category(rec_in, s2_tags=s2_tags)

        rec: dict[str, Any] = {
            "preset_path": resolved_str,
            "preset_name": str(rec_in["preset_name"]),
            "synth": str(rec_in["synth"]),
            "split": str(rec_in["split"]),
            "domain": str(rec_in["domain"]),
            "pack_id": str(rec_in["pack_id"]),
            "vendor_key": str(rec_in["vendor_key"]),
            "category": cat,
            "is_arp": arp,
            "is_bass": bass,
            "is_drum": drum,
            "is_fx": fx,
            "group_id": int(rec_in["group_id"]),
            "file_hash": str(rec_in.get("file_hash", "")),
            "content_hash": str(rec_in.get("content_hash", "")),
        }
        if "s2_version" in rec_in:
            rec["s2_version"] = rec_in["s2_version"]
        if "s2_tags" in rec_in:
            rec["s2_tags"] = rec_in["s2_tags"]
        if "s2_author" in rec_in:
            rec["s2_author"] = rec_in["s2_author"]

        by_path[resolved_str] = rec
        by_norm[rec_in["norm_path"]] = rec
        vendor_splits[rec["vendor_key"]].add(rec["split"])
        if rec["file_hash"]:
            file_hash_splits[rec["file_hash"]].append((rec["split"], resolved_str))
        if rec["content_hash"]:
            content_hash_splits[rec["content_hash"]].append((rec["split"], resolved_str))

        vs = vendor_summary[rec["vendor_key"]]
        vs["split"] = rec["split"]
        vs["domains"].add(rec["domain"])
        vs["packs"].add(rec["pack_id"])
        vs["total"] += 1
        if not arp:
            vs["non_arp"] += 1
        vs[rec["synth"]] += 1

        ps = pack_stats[rec["pack_id"]]
        ps["split"] = rec["split"]
        ps["domain"] = rec["domain"]
        ps["vendor_key"] = rec["vendor_key"]
        ps["synth"][rec["synth"]] += 1
        ps["total"] += 1
        if not arp:
            ps["non_arp"] += 1
        if bass:
            ps["bass"] += 1
        if drum:
            ps["drum"] += 1
        if fx:
            ps["fx"] += 1

    # Zero-leakage assertions:
    # 1. No pack/vendor or S2 author spans multiple splits.
    leaking_vendors = {k: sorted(v) for k, v in vendor_splits.items() if len(v) > 1}
    if leaking_vendors:
        raise AssertionError(f"Vendor/author split leakage detected: {leaking_vendors}")

    # 2. No file_hash or content_hash appears more than once in config mode.
    if source == "config":
        dup_fh = {h: locs for h, locs in file_hash_splits.items() if len(locs) > 1}
        if dup_fh:
            raise AssertionError(f"Duplicate file_hash survived deduplication: {len(dup_fh)}")
        dup_ch = {h: locs for h, locs in content_hash_splits.items() if len(locs) > 1}
        if dup_ch:
            raise AssertionError(f"Duplicate content_hash survived deduplication: {len(dup_ch)}")

    # 3. Every preserved duplicate group stays within one split.
    leaking_groups = []
    for norms in dup_norm_groups:
        grp_splits = {by_norm[n]["split"] for n in norms if n in by_norm}
        if len(grp_splits) > 1:
            leaking_groups.append((norms, sorted(grp_splits)))
    if leaking_groups:
        raise AssertionError(f"Duplicate-group split leakage detected: {leaking_groups[:5]}")

    all_recs = list(by_path.values())

    def _summarize_recs(sub: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(sub),
            "serum1": sum(1 for r in sub if r["synth"] == "serum1"),
            "serum2": sum(1 for r in sub if r["synth"] == "serum2"),
            "non_arp": sum(1 for r in sub if not r["is_arp"]),
            "bass": sum(1 for r in sub if r["is_bass"]),
            "drum": sum(1 for r in sub if r["is_drum"]),
            "fx": sum(1 for r in sub if r["is_fx"]),
        }

    domains = ("core", "complex_v2", "new_v3")
    split_totals = {
        sp: _summarize_recs([r for r in all_recs if r["split"] == sp])
        for sp in ("train", "val", "test")
    }
    domain_split_totals = {
        dom: {
            sp: _summarize_recs([r for r in all_recs if r["domain"] == dom and r["split"] == sp])
            for sp in ("train", "val", "test")
        }
        for dom in domains
    }

    category_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total": 0})
    s2_tag_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total": 0})
    for r in all_recs:
        cat = r["category"]
        sp = r["split"]
        category_totals[cat][sp] += 1
        category_totals[cat]["total"] += 1
        for tag in r.get("s2_tags", []):
            s2_tag_totals[tag][sp] += 1
            s2_tag_totals[tag]["total"] += 1

    payload = {
        "total_presets": len(all_recs),
        "duplicate_groups_checked": len(dup_norm_groups),
        "dedup_stats": dedup_stats,
        "split_totals": split_totals,
        "domain_split_totals": domain_split_totals,
        "category_totals": dict(sorted(category_totals.items(), key=lambda kv: -kv[1]["total"])),
        "s2_tag_totals": dict(sorted(s2_tag_totals.items(), key=lambda kv: -kv[1]["total"])),
        "vendor_summary": {
            k: {
                "split": v["split"],
                "domains": sorted(v["domains"]),
                "pack_count": len(v["packs"]),
                "total": v["total"],
                "non_arp": v["non_arp"],
                "serum1": v["serum1"],
                "serum2": v["serum2"],
            }
            for k, v in sorted(vendor_summary.items(), key=lambda kv: (kv[1]["split"], -kv[1]["total"], kv[0]))
        },
        "pack_summary": {
            k: {
                "split": v["split"],
                "domain": v["domain"],
                "vendor_key": v["vendor_key"],
                "synth": dict(v["synth"]),
                "total": v["total"],
                "non_arp": v["non_arp"],
                "bass": v["bass"],
                "drum": v["drum"],
                "fx": v["fx"],
            }
            for k, v in sorted(
                pack_stats.items(),
                key=lambda kv: (kv[1]["domain"], kv[1]["split"], -kv[1]["total"], kv[0]),
            )
        },
        "presets": by_path,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _format_metrics(ranks: list[int]) -> str:
    if not ranks:
        return "n=0"
    n = len(ranks)
    t1 = sum(1 for r in ranks if r == 1) / n * 100.0
    t5 = sum(1 for r in ranks if r <= 5) / n * 100.0
    t7 = sum(1 for r in ranks if r <= 7) / n * 100.0
    sr = sorted(ranks)
    med = sr[n // 2]
    return f"n={n:3d}  T1={t1:5.1f}%  T5={t5:5.1f}%  T7={t7:5.1f}%  med={med}"


def eval_breakdown(splits_payload: dict[str, Any], eval_paths: list[Path]) -> None:
    """Print Top-1 / Top-5 / Top-7 breakdown by split and domain for eval JSON files."""
    by_path: dict[str, dict[str, Any]] = splits_payload["presets"]
    by_norm = {os.path.normcase(str(Path(p).resolve())): rec for p, rec in by_path.items()}

    for ep in eval_paths:
        if not ep.is_file():
            print(f"[skip missing] {ep}")
            continue
        data = json.loads(ep.read_text(encoding="utf-8"))
        queries = data.get("queries", [])
        grouped: dict[str, list[int]] = defaultdict(list)
        for q in queries:
            norm = os.path.normcase(str(Path(q["preset_path"]).resolve()))
            rec = by_norm.get(norm)
            sp = rec["split"] if rec else "unknown"
            dom = rec.get("domain", "core") if rec else "unknown"
            rank = int(q["rank"])
            grouped["all"].append(rank)
            grouped[sp].append(rank)
            if sp in ("val", "test"):
                grouped["held_out"].append(rank)
                grouped[f"held_out_{dom}"].append(rank)

        print(
            f"\n=== {ep.name} (seed={data.get('seed')}, mode={data.get('mode')}, "
            f"pool={data.get('pool_size')}, subset={data.get('subset')}) ==="
        )
        for key, label in (
            ("all", "Overall"),
            ("train", "In-dist (train)"),
            ("held_out", "Held-out (val+test)"),
            ("held_out_core", "Held-out core"),
            ("held_out_complex_v2", "Held-out complex_v2"),
            ("held_out_new_v3", "Held-out new_v3"),
            ("val", "Held-out val"),
            ("test", "Held-out test"),
        ):
            if grouped[key] or key in ("all", "train", "held_out", "val", "test"):
                print(f"  {label:22s}: {_format_metrics(grouped[key])}")


def print_pack_table(splits_payload: dict[str, Any]) -> None:
    """Print Markdown summaries of dedup, vendor splits, domain/split totals, categories, and S2 tags."""
    ds = splits_payload.get("dedup_stats", {})
    if ds:
        print(
            f"Dedup: scanned={ds.get('total_scanned_serum_files')}, "
            f"dropped_file_hash={ds.get('dropped_by_file_hash', 0)}, "
            f"dropped_content_hash={ds.get('dropped_by_content_hash', 0)}, "
            f"unique_kept={ds.get('unique_kept')}"
        )
        if ds.get("ignored_non_serum_extensions"):
            print(f"Ignored non-Serum extensions: {ds['ignored_non_serum_extensions']}")

    print("\n### Split Totals (All Domains)")
    n_all = splits_payload["total_presets"]
    for sp in ("train", "val", "test"):
        t = splits_payload["split_totals"][sp]
        pct = t["total"] / n_all * 100.0 if n_all else 0.0
        print(
            f"- **{sp}**: {t['total']} ({pct:.1f}%) — S1={t['serum1']}, S2={t['serum2']}, "
            f"non-arp={t['non_arp']}, bass={t['bass']}, drum={t['drum']}, fx={t['fx']}"
        )

    dst = splits_payload.get("domain_split_totals", {})
    for dom in ("core", "complex_v2", "new_v3"):
        if dom not in dst:
            continue
        dom_total = sum(dst[dom][sp]["total"] for sp in ("train", "val", "test"))
        print(f"\n### Domain `{dom}` ({dom_total} presets)")
        for sp in ("train", "val", "test"):
            t = dst[dom][sp]
            pct = t["total"] / dom_total * 100.0 if dom_total else 0.0
            print(
                f"- **{sp}**: {t['total']} ({pct:.1f}%) — S1={t['serum1']}, S2={t['serum2']}, "
                f"non-arp={t['non_arp']}, bass={t['bass']}, drum={t['drum']}, fx={t['fx']}"
            )

    print("\n### Category Mix by Split")
    print("| Category | Train | Val | Test | Total |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for cat, cnts in splits_payload.get("category_totals", {}).items():
        print(f"| {cat} | {cnts['train']} | {cnts['val']} | {cnts['test']} | {cnts['total']} |")

    print("\n### Serum 2 Tags by Split")
    print("| Tag | Train | Val | Test | Total |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for tag, cnts in list(splits_payload.get("s2_tag_totals", {}).items())[:20]:
        print(f"| {tag} | {cnts['train']} | {cnts['val']} | {cnts['test']} | {cnts['total']} |")

    print("\n### Vendor -> Split Table")
    print("| Split | Vendor Key | Domains | Packs | Total | Non-Arp | S1 | S2 |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for vk, vs in splits_payload.get("vendor_summary", {}).items():
        doms = ",".join(vs["domains"])
        print(
            f"| {vs['split']} | {vk} | {doms} | {vs['pack_count']} | {vs['total']} | "
            f"{vs['non_arp']} | {vs['serum1']} | {vs['serum2']} |"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("config", "metadata"), default="config")
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--eval-breakdown", action="store_true", help="Break down eval JSONs by split & domain.")
    ap.add_argument("--eval-files", nargs="*", type=Path, default=None)
    args = ap.parse_args()

    payload = build_splits(args.metadata, args.out, source=args.source)
    print(
        f"Wrote {args.out} ({payload['total_presets']} presets, "
        f"{payload['duplicate_groups_checked']} existing dup groups verified)"
    )
    print_pack_table(payload)

    if args.eval_breakdown:
        eval_files = args.eval_files or [
            PROJECT_ROOT / "data" / "eval" / "stage6_v4_subset200.json",
            PROJECT_ROOT / "data" / "eval" / "stage6_v4_full.json",
            PROJECT_ROOT / "data" / "eval" / "stage6_v4_bass_low.json",
        ]
        eval_breakdown(payload, eval_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
