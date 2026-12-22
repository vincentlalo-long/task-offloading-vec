from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

_CELL_COL_RE = re.compile(r"^([A-Z]+)")
_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(path: str | Path, max_rows: int | None = None) -> list[list[str | float | None]]:
    """Read first worksheet of an .xlsx file using Python stdlib only."""
    with zipfile.ZipFile(path, "r") as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            strings = ["".join(si.itertext()) for si in ss_root]

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in zf.namelist():
            candidates = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet"))
            if not candidates:
                raise FileNotFoundError(f"No worksheet found in {path}")
            sheet_name = candidates[0]

        root = ET.fromstring(zf.read(sheet_name))
        rows: list[list[str | float | None]] = []
        for row_el in root.findall(".//s:row", _NS):
            cells: dict[int, str | float | None] = {}
            max_col = -1
            for c in row_el.findall("s:c", _NS):
                ref = c.attrib.get("r", "")
                m = _CELL_COL_RE.match(ref)
                col_idx = _col_to_index(m.group(1)) if m else (max_col + 1)
                max_col = max(max_col, col_idx)

                ctype = c.attrib.get("t", "")
                if ctype == "inlineStr":
                    is_el = c.find("s:is", _NS)
                    val: str | float | None = "".join(is_el.itertext()) if is_el is not None else None
                else:
                    v_el = c.find("s:v", _NS)
                    if v_el is None or v_el.text is None:
                        val = None
                    elif ctype == "s":
                        val = strings[int(v_el.text)]
                    elif ctype in ("str", "b"):
                        val = v_el.text
                    else:
                        val = float(v_el.text)
                cells[col_idx] = val

            if max_col >= 0:
                rows.append([cells.get(i) for i in range(max_col + 1)])
            if max_rows is not None and len(rows) >= max_rows:
                break
        return rows
