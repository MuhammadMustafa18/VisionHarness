"""Export persisted workflow observations as portable reports."""

import csv
import json
import re
import uuid
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path

from visionharness.core import workflow_runs
from visionharness.core.alert_store import list_alerts


HEADERS = ("Time (local)", "Rule ID", "Track IDs", "Classes", "Event", "OCR text", "OCR confidence", "Alert ID", "Screenshots")
FORMATS = {"csv", "xlsx", "docx", "md", "txt"}
IMAGE_URL_PREFIX = "/output/alerts/"


def _image_path(url):
    if not isinstance(url, str) or not url.startswith(IMAGE_URL_PREFIX):
        return None
    root = Path(workflow_runs.ALERTS_DIR).resolve()
    path = (root / url.removeprefix(IMAGE_URL_PREFIX)).resolve()
    if path.is_relative_to(root) and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file():
        return path
    return None


def _rows(db, session_id, rule_id, start, end, ocr_only, alerts_only):
    sql, params = workflow_runs._query(session_id, rule_id)
    args = list(params)
    if start is not None:
        sql += " AND timestamp >= ?"
        args.append(start)
    if end is not None:
        sql += " AND timestamp < ?"
        args.append(end)
    alerts = {entry["id"]: entry for entry in list_alerts(session_id=session_id, limit=500)}
    for _, rule, timestamp, _, raw in db.execute(sql + " ORDER BY timestamp, id", args):
        event = json.loads(raw)
        alert_id = event.get("alert_id")
        if alerts_only and not alert_id:
            continue
        evidence = [
            step["image_url"] for step in event.get("trace", [])
            if step.get("type") == "save_snapshot" and step.get("image_url")
        ]
        alert = alerts.get(alert_id, {})
        if alert.get("screenshot_url") and not evidence:
            evidence.append(alert["screenshot_url"])
        logs = event.get("logs") or ([alert] if alert else [{}] if evidence else [])
        for log in logs:
            text = log.get("ocr_text")
            if ocr_only and not text:
                continue
            yield (
                datetime.fromtimestamp(timestamp).isoformat(sep=" ", timespec="seconds"),
                rule, ", ".join(map(str, event.get("track_ids", []))),
                ", ".join(event.get("classes", [])), log.get("label") or event.get("label"),
                text, log.get("ocr_confidence"), alert_id, "\n".join(dict.fromkeys(evidence)),
            )


def _write_report(path, rows, extension):
    count = 0
    images = 0
    if extension == "xlsx":
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        book = Workbook(write_only=True)
        sheet = book.create_sheet("Workflow events")
        sheet.freeze_panes = "A2"
        for index, width in enumerate((21, 28, 14, 22, 27, 22, 17, 30, 50), start=1):
            sheet.column_dimensions[get_column_letter(index)].width = width
        header = [WriteOnlyCell(sheet, value=value) for value in HEADERS]
        for cell in header:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="243447")
        sheet.append(header)
        for row in rows:
            cells = [WriteOnlyCell(sheet, value=value) for value in row]
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
            cells[-1].alignment = Alignment(wrap_text=True, vertical="top")
            sheet.append(cells)
            count += 1
        book.save(path)
    elif extension == "docx":
        from docx import Document
        from docx.shared import Inches, Pt

        document = Document()
        for style_name, size in (("Normal", 12), ("Title", 18), ("Heading 1", 14)):
            style = document.styles[style_name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(size)
        document.add_heading("Workflow report", level=0)
        for row in rows:
            document.add_heading(row[5] or row[4] or "Recorded event", level=1)
            fields = zip(HEADERS, row)
            document.add_paragraph("\n".join(f"{key}: {value}" for key, value in fields if key != "Screenshots" and value is not None and value != ""))
            for url in row[-1].splitlines():
                image = _image_path(url)
                if image:
                    picture = document.add_picture(str(image), width=Inches(5.5))
                    if picture.height > Inches(4):
                        picture.width = int(picture.width * Inches(4) / picture.height)
                        picture.height = Inches(4)
                    images += 1
            count += 1
        if count == 0:
            document.add_paragraph("No saved events matched this report.")
        document.save(path)
    elif extension == "csv":
        with path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(HEADERS)
            for row in rows:
                writer.writerow([
                    "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
                    for value in row
                ])
                count += 1
    else:
        with path.open("w", encoding="utf-8") as output:
            output.write("# Workflow report\n" if extension == "md" else "Workflow report\n")
            for row in rows:
                output.write("\n")
                for key, value in zip(HEADERS, row):
                    if value is not None and value != "":
                        plain = str(value).replace("\r", " ").replace("\n", ", ")
                        if extension == "md":
                            plain = re.sub(r"([\\`*_{}\[\]<>!|])", r"\\\1", plain)
                        output.write(f"{key}: {plain}\n")
                count += 1
            if count == 0:
                output.write("\nNo saved events matched this report.\n")
    return count, images


def export_report(session_id, *, filename, rule_id=None, start_date=None, end_date=None,
                  ocr_only=False, alerts_only=False):
    name = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\.([A-Za-z]+)", filename) if isinstance(filename, str) else None
    extension = name.group(1).lower() if name else None
    if extension not in FORMATS:
        return {"error": "Use a simple filename ending in .xlsx, .docx, .md, .txt, or .csv."}
    try:
        first = date.fromisoformat(start_date) if start_date else None
        last = date.fromisoformat(end_date) if end_date else None
        if first and last and first > last:
            return {"error": "The start date must be on or before the end date."}
        start = datetime.combine(first, time.min).timestamp() if first else None
        end = datetime.combine(last + timedelta(days=1), time.min).timestamp() if last else None
    except (TypeError, ValueError, OverflowError, OSError):
        return {"error": "Use local calendar dates in YYYY-MM-DD format."}
    directory = uuid.uuid4().hex
    path = Path(workflow_runs.ALERTS_DIR) / "workflow-exports" / directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(workflow_runs._connect()) as db:
            count, images = _write_report(path, _rows(db, session_id, rule_id, start, end, ocr_only, alerts_only), extension)
    except (ImportError, OSError, ValueError) as exc:
        path.unlink(missing_ok=True)
        return {"error": f"Could not write the {extension.upper()} report: {exc}"}
    return {
        "status": "exported", "path": str(path.resolve()), "filename": filename,
        "url": f"{IMAGE_URL_PREFIX}workflow-exports/{directory}/{filename}", "rows": count,
        "images_embedded": images,
    }
