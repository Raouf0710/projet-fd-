"""Import multi-formats avec détection automatique de l'encodage, du séparateur et de l'en-tête."""
import bz2
import codecs
import csv
import gzip
import io
import json
import lzma
import os
import re
import sqlite3
import tempfile
import warnings
import zipfile
from collections import Counter

import numpy as np
import pandas as pd

NA_TOKENS = ["", "?", "NA", "N/A", "n/a", "na", "NaN", "nan", "NULL", "null", "None", "#N/A", "#NA"]
EXCEL = {"xlsx", "xls", "xlsm", "ods"}
SQLITE = {"db", "sqlite", "sqlite3"}
COMPRESSED = {"gz": gzip.decompress, "bz2": bz2.decompress, "xz": lzma.decompress}


def extension(name):
    return os.path.splitext(name)[1].lower().lstrip(".")


def _unpack_raw(name, data, member=None):
    ext = extension(name)
    if ext in COMPRESSED:
        return unpack(os.path.splitext(name)[0], COMPRESSED[ext](data))
    if ext == "zip":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = [m for m in archive.namelist()
                       if not m.endswith("/") and not m.startswith("__MACOSX")]
            if not members:
                raise ValueError("L'archive ZIP ne contient aucun fichier.")
            chosen = member or members[0]
            if chosen not in members:
                raise ValueError(f"Fichier « {chosen} » introuvable dans l'archive ZIP.")
            return unpack(chosen, archive.read(chosen))
    return name, data


def unpack(name, data, member=None):
    """Décompresse gz / bz2 / xz / zip et retourne (nom, contenu)."""
    try:
        return _unpack_raw(name, data, member)
    except ValueError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, lzma.LZMAError, KeyError) as error:
        raise ValueError(f"Archive ou fichier compressé invalide ou corrompu ({error}).") from error


def zip_members(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return [m for m in archive.namelist()
                    if not m.endswith("/") and not m.startswith("__MACOSX")]
    except (zipfile.BadZipFile, OSError) as error:
        raise ValueError(f"Archive ZIP invalide ou corrompue ({error}).") from error


def list_choices(name, data):
    """Feuilles Excel ou tables SQLite disponibles (liste vide pour les autres formats)."""
    name, data = unpack(name, data)
    ext = extension(name)
    try:
        if ext in EXCEL:
            return pd.ExcelFile(io.BytesIO(data)).sheet_names
        if ext in SQLITE:
            return _with_sqlite(data, lambda con: [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')")])
    except ValueError:
        raise
    except (sqlite3.Error, OSError, zipfile.BadZipFile) as error:
        raise ValueError(f"Impossible d'inspecter le fichier ({error}).") from error
    return []


def _with_sqlite(data, action):
    handle, path = tempfile.mkstemp(suffix=".db")
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(data)
        con = sqlite3.connect(path)
        try:
            return action(con)
        finally:
            con.close()
    finally:
        os.remove(path)


def detect_encoding(data):
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if data.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    for encoding in ("utf-8", "cp1252"):
        decoder = codecs.getincrementaldecoder(encoding)()
        try:
            view = memoryview(data)
            for start in range(0, len(data), 1 << 20):
                decoder.decode(view[start:start + (1 << 20)])
            decoder.decode(b"", final=True)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _sample_lines(data, encoding, limit=100):
    text = data[:200_000].decode(encoding, errors="ignore")
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[:limit]


def _split(line, sep):
    if sep == r"\s+":
        return line.split()
    return next(csv.reader([line], delimiter=sep, skipinitialspace=True))


def detect_separator(lines):
    best, best_score = ",", 0.0
    # L'ordre compte : à régularité égale, le premier candidat est conservé.
    for sep in ("\t", ";", "|", ","):
        counts = Counter(len(_split(line, sep)) for line in lines)
        fields, frequency = counts.most_common(1)[0]
        score = frequency / len(lines)
        if fields > 1 and score > best_score:
            best, best_score = sep, score
    if best_score < 0.8:
        counts = Counter(len(line.split()) for line in lines)
        fields, frequency = counts.most_common(1)[0]
        if fields > 1 and frequency / len(lines) > max(best_score, 0.8):
            return r"\s+"
    return best


def _is_number(token):
    try:
        float(token.strip().replace(",", "."))
        return True
    except ValueError:
        return False


def _detect_decimal(lines, sep):
    if sep == ",":
        return "."
    tokens = [t.strip() for line in (lines[1:] or lines) for t in _split(line, sep)]
    commas = sum(1 for t in tokens if t.count(",") == 1 and _is_number(t))
    dots = sum(1 for t in tokens if t.count(".") == 1 and _is_number(t))
    return "," if commas > dots else "."


def read_delimited(data, sep=None, encoding=None, header=None, nrows=None):
    encoding = encoding or detect_encoding(data)
    lines = _sample_lines(data, encoding)
    if not lines:
        raise ValueError("Le fichier est vide.")
    sep = sep or detect_separator(lines)
    if header is None:  # détection : une première ligne majoritairement numérique = pas d'en-tête
        first = _split(lines[0], sep)
        header = sum(_is_number(t) for t in first) < len(first) / 2
    options = dict(sep=sep, encoding=encoding, header=0 if header else None, nrows=nrows,
                   decimal=_detect_decimal(lines, sep), na_values=NA_TOKENS,
                   skipinitialspace=True, index_col=False)
    if sep != r"\s+":
        options["low_memory"] = False
    notes = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", pd.errors.ParserWarning)
            df = pd.read_csv(io.BytesIO(data), **options)
        if any(issubclass(w.category, pd.errors.ParserWarning) for w in caught):
            notes.append("Certaines valeurs excédentaires en fin de ligne ont été ignorées.")
    except pd.errors.ParserError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)
            df = pd.read_csv(io.BytesIO(data), on_bad_lines="skip", **options)
        notes.append("Certaines lignes mal formées ont été ignorées.")
    if not header:
        df.columns = [f"col_{i + 1}" for i in range(df.shape[1])]
    labels = {"\t": "tabulation", r"\s+": "espaces"}
    notes.insert(0, f"Encodage : {encoding} · séparateur : {labels.get(sep, sep)} · "
                    f"en-tête : {'oui' if header else 'non'}")
    return df, notes


def _parse_arff_attribute(line):
    rest = line[len("@attribute"):].strip()
    if not rest:
        return None
    if rest[0] in ("'", '"'):
        end = rest.find(rest[0], 1)
        name, kind = (rest[1:end], rest[end + 1:].strip()) if end != -1 else (rest[1:], "")
    else:
        parts = rest.split(None, 1)
        if len(parts) == 2:
            name, kind = parts
        elif "{" in rest:
            idx = rest.index("{")
            name, kind = rest[:idx].strip(), rest[idx:]
        else:
            name, kind = rest, ""
    kind_token = kind.strip().lower().split()[0] if kind.strip() else ""
    return name, kind_token


def _detect_arff_quotechar(rows, n_cols):
    """Choisit ' ou \" selon les délimiteurs réels de champs, sans piéger les apostrophes internes."""
    sample = [r for r in rows[:500] if "'" in r][:50] or [r for r in rows if "'" in r][:50]
    if not sample:
        return '"'
    best_q, best_score = '"', (-1, -len(sample) * n_cols)
    for q in ('"', "'"):
        other = "'" if q == '"' else '"'
        parsed = list(csv.reader(sample, quotechar=q, skipinitialspace=True))
        valid = [r for r in parsed if len(r) == n_cols]
        leftover = sum(1 for r in valid for v in r
                       if (s := v.strip()) and len(s) >= 2 and s[0] == other and s[-1] == other)
        score = (len(valid), -leftover)
        if score > best_score:
            best_q, best_score = q, score
    return best_q


def _clean_text_series(s):
    """Nettoie une colonne textuelle/objet et unifie les marqueurs de vide."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    if isinstance(s.dtype, pd.StringDtype):
        s = s.str.strip()
        return s.mask(s.isin(NA_TOKENS), np.nan)
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(object).map(
            lambda v: str(v) if isinstance(v, (list, dict, set, tuple, bytes)) else
            (v.strip() if isinstance(v, str) else v))
        return s.mask(s.isin(NA_TOKENS), np.nan).infer_objects()
    return s


def read_arff(data):
    text = data.decode(detect_encoding(data), errors="replace")
    names, types, rows, in_data = [], [], [], False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if in_data:
            if line.startswith("{"):
                raise ValueError("Le format ARFF creux (sparse) n'est pas pris en charge.")
            rows.append(line)
        elif re.match(r"^@attribute(?:\s+|$)", line, re.I):
            parsed_attr = _parse_arff_attribute(line)
            if parsed_attr is not None:
                names.append(parsed_attr[0])
                types.append(parsed_attr[1])
        elif re.match(r"^@data(?:\s|%|$)", line, re.I):
            in_data = True
    if not names:
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame(columns=names)
    body = "\n".join(rows)
    quote = _detect_arff_quotechar(rows, len(names)) if "'" in body else '"'
    numeric_mask = [k in ("numeric", "real", "integer") for k in types]
    str_dtypes = {i: str for i, is_num in enumerate(numeric_mask) if not is_num}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)
            df = pd.read_csv(
                io.StringIO(body), header=None, names=list(range(len(names))),
                na_values=NA_TOKENS, skipinitialspace=True, quotechar=quote,
                dtype=str_dtypes or None, on_bad_lines="skip", low_memory=False, index_col=False,
            )
    except pd.errors.ParserError:
        parsed = list(csv.reader(rows, quotechar=quote, skipinitialspace=True))
        df = pd.DataFrame([r for r in parsed if len(r) == len(names)], columns=list(range(len(names))))
    for i, is_num in enumerate(numeric_mask):
        s = df[i]
        if is_num:
            if not pd.api.types.is_numeric_dtype(s):
                df[i] = pd.to_numeric(s, errors="coerce")
        else:
            df[i] = _clean_text_series(s)
    df.columns = names
    return df


def read_json(data):
    text = data.decode(detect_encoding(data))
    try:
        content = json.loads(text)
    except json.JSONDecodeError:
        content = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(content, list):
        if content and isinstance(content[0], dict):
            return pd.json_normalize(content)
        return pd.DataFrame(content)
    if isinstance(content, dict):
        if "data" in content and "columns" in content and isinstance(content["data"], list):
            idx = content.get("index")
            return pd.DataFrame(
                content["data"],
                columns=content["columns"],
                index=idx if isinstance(idx, list) and len(idx) == len(content["data"]) else None,
            )
        for value in content.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.json_normalize(value)
        if content and all(isinstance(v, list) for v in content.values()):
            return pd.DataFrame(content)
        if content and all(isinstance(v, dict) for v in content.values()):
            keys = [set(v.keys()) for v in content.values()]
            if len(keys) > 1 and all(k == keys[0] for k in keys[1:]) and keys[0]:
                return pd.DataFrame(content)
        return pd.json_normalize(content)
    raise ValueError("Structure JSON non tabulaire.")


def tidy(df):
    """Noms de colonnes uniques, cellules complexes converties en texte, marqueurs de vide unifiés."""
    names, seen = [], set()
    for i, column in enumerate(df.columns):
        base = str(column).strip() or f"col_{i + 1}"
        name, n = base, 1
        while name in seen:
            n += 1
            name = f"{base}_{n}"
        seen.add(name)
        names.append(name)
    df.columns = names
    for column in df.columns:
        s = df[column]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        cleaned = _clean_text_series(s)
        if cleaned is not s:
            df[column] = cleaned
    empty = [c for c in df.columns if c.startswith("Unnamed") and df[c].isna().all()]
    if empty:
        df = df.drop(columns=empty)
    if not isinstance(df.index, pd.RangeIndex) or df.index.start != 0 or df.index.step != 1:
        df = df.reset_index(drop=True)
    return df


def load_dataset(name, data, sep=None, encoding=None, header=None, nrows=None, choice=None, member=None):
    """Point d'entrée unique : retourne (DataFrame, liste d'informations)."""
    name, data = unpack(name, data, member)
    ext = extension(name)
    notes = []
    try:
        if ext in EXCEL:
            df = pd.read_excel(io.BytesIO(data), sheet_name=choice or 0, nrows=nrows,
                               header=None if header is False else 0, na_values=NA_TOKENS)
            if header is False:
                df.columns = [f"col_{i + 1}" for i in range(df.shape[1])]
        elif ext in SQLITE:
            if not choice:
                choices = list_choices(name, data)
                if not choices:
                    raise ValueError("La base SQLite ne contient aucune table ni vue.")
                choice = choices[0]
            table = choice.replace('"', '""')
            limit = f" LIMIT {int(nrows)}" if nrows else ""
            df = _with_sqlite(data, lambda con: pd.read_sql(f'SELECT * FROM "{table}"{limit}', con))
        elif ext in ("json", "jsonl", "ndjson"):
            df = read_json(data)
        elif ext == "parquet":
            df = pd.read_parquet(io.BytesIO(data))
        elif ext == "feather":
            df = pd.read_feather(io.BytesIO(data))
        elif ext == "arff":
            df = read_arff(data)
        elif ext == "dta":
            df = pd.read_stata(io.BytesIO(data))
        elif ext in ("sas7bdat", "xpt"):
            df = pd.read_sas(io.BytesIO(data), format="sas7bdat" if ext == "sas7bdat" else "xport",
                             encoding=encoding or "latin-1")
        elif ext == "xml":
            if encoding is None:
                match = re.match(rb'^\s*<\?xml[^>]*encoding=["\']([^"\']+)["\']', data[:200], re.I)
                encoding = match.group(1).decode("ascii", errors="ignore") if match else detect_encoding(data)
            xml_opts = {"encoding": encoding}
            try:
                df = pd.read_xml(io.BytesIO(data), **xml_opts)
            except LookupError:
                df = pd.read_xml(io.BytesIO(data), parser="etree", **xml_opts)
        else:  # csv, tsv, txt, data et toute autre extension : fichier texte délimité
            if b"\x00" in data[:4096] and not data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
                raise ValueError(f"Format « .{ext} » non pris en charge : ce n'est pas un tableau de données.")
            df, notes = read_delimited(data, sep, encoding, header, nrows)
    except ValueError:
        raise
    except (OSError, UnicodeDecodeError, sqlite3.Error, pd.errors.DatabaseError,
            zipfile.BadZipFile, KeyError, Exception) as error:
        if ext in ("dta", "xml", "sqlite", "db", "sqlite3", "xlsx", "xls", "xlsm", "ods",
                   "parquet", "feather", "sas7bdat", "xpt") or isinstance(error, (sqlite3.Error, pd.errors.DatabaseError, OSError, UnicodeDecodeError)):
            raise ValueError(f"Impossible de lire le fichier « {name} » ({error}).") from error
        raise
    if nrows:
        df = df.head(nrows)
    df = tidy(df)
    if df.empty or df.shape[1] == 0:
        raise ValueError("Aucune donnée trouvée dans le fichier.")
    return df, notes
