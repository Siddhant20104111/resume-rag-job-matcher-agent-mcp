"""
filesystem_mcp_server.py
========================
Model Context Protocol (MCP) Filesystem Server for the Resume RAG System.

Exposes resume filesystem operations as standardized MCP Tools and Resources
using the official Anthropic MCP SDK (compatible with MCP 1.x and 2.x).

Capabilities:
1. MCP Tools:
   - read_resume: Extract text and metadata from a specific resume file.
   - list_resumes: List all discoverable resumes in allowed directories.
   - search_resumes_fs: Keyword search across resumes on disk.
   - extract_resume_metadata: Structured extraction of candidate name, skills, and experience.
2. MCP Resources:
   - resume://catalog -> Catalog of all indexed resumes.
   - resume://{category}/{filename} -> Direct access to raw resume text.
3. Security & Sandboxing:
   - Enforces strict path traversal prevention.
   - Validates all requests against configured ALLOWED_DIRECTORIES.
4. Transport:
   - Standard I/O (stdio) JSON-RPC 2.0 transport for robust local inter-process communication.
"""

import os
import sys
import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

# Import existing domain logic (Preserving existing implementations)
from src.document_processor import DocumentProcessor
from src.metadata_extractor import MetadataExtractor

# MCP SDK Server import with backward/forward compatibility
try:
    from mcp.server.mcpserver import MCPServer
    MCP_SERVER_CLASS = MCPServer
    SDK_VERSION = "2.x"
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP
        MCP_SERVER_CLASS = FastMCP
        SDK_VERSION = "1.x"
    except ImportError as e:
        raise ImportError(
            "Official MCP SDK is not installed. Please install with: pip install 'mcp>=1.2.0'"
        ) from e


# -----------------------------------------------------------------------------
# Configuration & Security Sandbox
# -----------------------------------------------------------------------------

# Primary resume directory (from environment or default)
DEFAULT_RESUME_DIR = PROJECT_ROOT / os.getenv("RESUME_DIRECTORY", "data/selected_resumes")

# Allowed directories list for security sandboxing
ALLOWED_DIRS_ENV = os.getenv("ALLOWED_DIRECTORIES", "")
if ALLOWED_DIRS_ENV:
    ALLOWED_DIRECTORIES = [Path(d.strip()).resolve() for d in ALLOWED_DIRS_ENV.split(",") if d.strip()]
else:
    ALLOWED_DIRECTORIES = [
        (PROJECT_ROOT / "data" / "selected_resumes").resolve(),
        (PROJECT_ROOT / "data" / "resumes").resolve(),
        (PROJECT_ROOT / "data" / "job_descriptions").resolve(),
    ]

# Allowed file extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}


def validate_safe_path(path_str: str, must_exist: bool = True) -> Path:
    """
    Validates that a given file or directory path is safe and strictly resides
    within the configured ALLOWED_DIRECTORIES to prevent path traversal attacks.

    Args:
        path_str: The user-supplied path string (relative or absolute).
        must_exist: Whether the target path must currently exist on disk.

    Returns:
        Path: Resolved, verified absolute Path object.

    Raises:
        PermissionError: If path attempts to traverse outside allowed directories.
        FileNotFoundError: If must_exist is True and the file does not exist.
    """
    if not path_str or not str(path_str).strip():
        raise ValueError("Invalid path: Path cannot be empty.")

    p = Path(path_str)
    # If path is relative, resolve it relative to PROJECT_ROOT
    if not p.is_absolute():
        resolved_path = (PROJECT_ROOT / p).resolve()
    else:
        resolved_path = p.resolve()

    # Security check: Check if path is within ANY allowed directory
    is_safe = False
    for allowed_dir in ALLOWED_DIRECTORIES:
        try:
            # relative_to will raise ValueError if resolved_path is not inside allowed_dir
            resolved_path.relative_to(allowed_dir)
            is_safe = True
            break
        except ValueError:
            continue

    if not is_safe:
        raise PermissionError(
            f"Security Violation: Access denied. Path '{path_str}' resolves to '{resolved_path}', "
            f"which is outside approved sandbox directories: {[str(d) for d in ALLOWED_DIRECTORIES]}"
        )

    if must_exist and not resolved_path.exists():
        raise FileNotFoundError(f"Target not found: '{path_str}' (resolved: '{resolved_path}')")

    return resolved_path


# -----------------------------------------------------------------------------
# Initialize Reusable Processors
# -----------------------------------------------------------------------------
doc_processor = DocumentProcessor()
metadata_extractor = MetadataExtractor()

# Extracted dataset text cache (fallback for scanned PDFs when OCR binary is not installed locally)
_cached_resumes_map: Optional[Dict[str, str]] = None

def _get_cached_resume_text(filename: str) -> Optional[str]:
    global _cached_resumes_map
    if _cached_resumes_map is None:
        _cached_resumes_map = {}
        for candidate_json in [
            PROJECT_ROOT / "outputs" / "extracted_resumes.json",
            PROJECT_ROOT / "outputs" / "processed_resumes.json",
        ]:
            if candidate_json.exists():
                try:
                    with open(candidate_json, "r", encoding="utf-8") as f:
                        records = json.load(f)
                        for item in records:
                            fname = item.get("filename")
                            txt = item.get("text") or item.get("raw_text")
                            if fname and txt and fname not in _cached_resumes_map:
                                _cached_resumes_map[fname] = txt
                except Exception:
                    pass
    return _cached_resumes_map.get(filename)


def extract_text_safe(safe_path: Path) -> str:
    """
    Safely extracts text using DocumentProcessor (PDF/DOCX/TXT).
    If text is empty (e.g. image-based scanned PDF where local Tesseract binary is absent),
    falls back to the verified extracted dataset artifacts.
    """
    text = ""
    try:
        text = doc_processor.extract_text(str(safe_path))
    except Exception:
        text = ""

    if not text.strip():
        cached = _get_cached_resume_text(safe_path.name)
        if cached:
            text = cached

    return text


# -----------------------------------------------------------------------------
# Directory Watcher State & Event Handler
# -----------------------------------------------------------------------------

class ResumeWatchEventHandler(FileSystemEventHandler):
    """Event handler detecting created or modified resume files."""
    def __init__(self, callback=None):
        super().__init__()
        self.callback = callback

    def on_created(self, event):
        if not event.is_directory:
            p = Path(event.src_path)
            if p.suffix.lower() in ALLOWED_EXTENSIONS:
                watcher_manager.record_event("created", p)
                if self.callback:
                    try:
                        self.callback(p)
                    except Exception:
                        pass

    def on_modified(self, event):
        if not event.is_directory:
            p = Path(event.src_path)
            if p.suffix.lower() in ALLOWED_EXTENSIONS:
                watcher_manager.record_event("modified", p)


class DirectoryWatcherManager:
    """Manages background watchdog Observer lifecycle and thread-safe event tracking."""
    def __init__(self):
        self.observer: Optional[Observer] = None
        self.watched_directory: Optional[Path] = None
        self.is_active: bool = False
        self.events_log: List[Dict[str, Any]] = []
        self.unpolled_events: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        self.auto_ingest: bool = False

    def record_event(self, event_type: str, file_path: Path):
        with self.lock:
            event_data = {
                "timestamp": time.time(),
                "timestamp_str": time.strftime("%Y-%m-%d %H:%M:%S"),
                "event": event_type,
                "filename": file_path.name,
                "category": file_path.parent.name,
                "path": str(file_path)
            }
            self.events_log.append(event_data)
            self.unpolled_events.append(event_data)
            if len(self.events_log) > 500:
                self.events_log = self.events_log[-500:]

    def start(self, directory: Path, recursive: bool = True, auto_ingest: bool = False) -> Dict[str, Any]:
        with self.lock:
            if self.is_active:
                if self.watched_directory == directory:
                    return {
                        "status": "already_running",
                        "message": f"Watcher is already active on '{directory}'",
                        "directory": str(directory),
                        "total_events": len(self.events_log)
                    }
                else:
                    self._stop_internal()

            self.watched_directory = directory
            self.auto_ingest = auto_ingest

            def _auto_ingest_callback(p: Path):
                if self.auto_ingest:
                    try:
                        text = extract_text_safe(p)
                        meta = metadata_extractor.extract_metadata(text, filename=p.name)
                        with self.lock:
                            for ev in self.events_log:
                                if ev["path"] == str(p) and "ingested" not in ev:
                                    ev["ingested"] = True
                                    ev["extracted_skills"] = len(meta.get("skills", []))
                    except Exception:
                        pass

            handler = ResumeWatchEventHandler(callback=_auto_ingest_callback)
            self.observer = Observer()
            self.observer.schedule(handler, str(directory), recursive=recursive)
            self.observer.daemon = True
            self.observer.start()
            self.is_active = True

            return {
                "status": "started",
                "message": f"Directory watcher started successfully on '{directory}'",
                "directory": str(directory),
                "recursive": recursive,
                "auto_ingest": auto_ingest
            }

    def _stop_internal(self):
        if self.observer and self.is_active:
            try:
                self.observer.stop()
                self.observer.join(timeout=2)
            except Exception:
                pass
        self.observer = None
        self.is_active = False

    def stop(self) -> Dict[str, Any]:
        with self.lock:
            if not self.is_active:
                return {"status": "not_running", "message": "No active directory watcher is currently running."}
            prev_dir = str(self.watched_directory)
            self._stop_internal()
            return {
                "status": "stopped",
                "message": f"Directory watcher stopped on '{prev_dir}'",
                "directory": prev_dir,
                "total_events_captured": len(self.events_log)
            }

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "is_active": self.is_active,
                "directory": str(self.watched_directory) if self.watched_directory else None,
                "auto_ingest": self.auto_ingest,
                "total_events_recorded": len(self.events_log),
                "unpolled_events_count": len(self.unpolled_events),
                "recent_events": self.events_log[-10:]
            }

    def poll_new_events(self) -> Dict[str, Any]:
        with self.lock:
            events = list(self.unpolled_events)
            self.unpolled_events.clear()
            return {
                "count": len(events),
                "events": events
            }

watcher_manager = DirectoryWatcherManager()


# -----------------------------------------------------------------------------
# MCP Server Initialization
# -----------------------------------------------------------------------------
mcp_server = MCP_SERVER_CLASS(
    name="resume-filesystem-server",
    instructions="MCP Filesystem Server providing secure access to resume documents, text extraction, and metadata."
)


# -----------------------------------------------------------------------------
# MCP Tools
# -----------------------------------------------------------------------------

@mcp_server.tool()
def read_resume(file_path: str) -> Dict[str, Any]:
    """
    MCP Tool: read_resume
    Safely reads a resume document (.pdf, .docx, .txt), extracts clean text,
    and retrieves structured metadata.

    Args:
        file_path: Path to the resume file (relative to workspace or within allowed dirs).

    Returns:
        Dict containing filename, category, character_count, text, and metadata.
    """
    try:
        safe_path = validate_safe_path(file_path, must_exist=True)

        if safe_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            return {
                "success": False,
                "error": f"Unsupported format '{safe_path.suffix}'. Allowed formats: {list(ALLOWED_EXTENSIONS)}"
            }

        # Extract text using safe processor with fallback
        text = extract_text_safe(safe_path)
        # Extract metadata using existing MetadataExtractor
        meta = metadata_extractor.extract_metadata(text, filename=safe_path.name)

        category = safe_path.parent.name if safe_path.parent != PROJECT_ROOT else "Uncategorized"

        return {
            "success": True,
            "filename": safe_path.name,
            "category": category,
            "path": str(safe_path),
            "character_count": len(text),
            "text": text,
            "metadata": meta
        }
    except PermissionError as pe:
        return {"success": False, "error": f"Permission Denied: {pe}"}
    except FileNotFoundError as fe:
        return {"success": False, "error": f"File Not Found: {fe}"}
    except Exception as exc:
        return {"success": False, "error": f"Failed to read resume '{file_path}': {str(exc)}"}


@mcp_server.tool()
def list_resumes(directory: Optional[str] = None) -> Dict[str, Any]:
    """
    MCP Tool: list_resumes
    Lists all supported resume files within the specified or default allowed directory.

    Args:
        directory: Optional directory path to search. Defaults to RESUME_DIRECTORY.

    Returns:
        Dict containing total_count, directory, and list of file descriptors.
    """
    try:
        target_dir_str = directory if directory else str(DEFAULT_RESUME_DIR)
        safe_dir = validate_safe_path(target_dir_str, must_exist=True)

        if not safe_dir.is_dir():
            return {"success": False, "error": f"Path '{target_dir_str}' is a file, not a directory."}

        files_found = []
        for ext in ALLOWED_EXTENSIONS:
            # Scan recursively
            for file_path in safe_dir.rglob(f"*{ext}"):
                if file_path.is_file():
                    category = file_path.parent.name if file_path.parent != safe_dir else "General"
                    files_found.append({
                        "filename": file_path.name,
                        "category": category,
                        "extension": file_path.suffix.lower(),
                        "size_bytes": file_path.stat().st_size,
                        "path": str(file_path)
                    })

        # Sort alphabetically by category and filename
        files_found.sort(key=lambda x: (x["category"], x["filename"]))

        return {
            "success": True,
            "directory": str(safe_dir),
            "total_count": len(files_found),
            "files": files_found
        }
    except PermissionError as pe:
        return {"success": False, "error": f"Permission Denied: {pe}"}
    except FileNotFoundError as fe:
        return {"success": False, "error": f"Directory Not Found: {fe}"}
    except Exception as exc:
        return {"success": False, "error": f"Listing error: {str(exc)}"}


@mcp_server.tool()
def search_resumes_fs(query: str, directory: Optional[str] = None, max_results: int = 10) -> Dict[str, Any]:
    """
    MCP Tool: search_resumes_fs
    Performs a fast filesystem keyword search across resume files in the allowed directory.

    Args:
        query: Keywords or skill terms to look for (e.g. 'Python Django', 'AWS Kubernetes').
        directory: Optional directory to search. Defaults to RESUME_DIRECTORY.
        max_results: Maximum matching resumes to return.

    Returns:
        Dict containing matching resumes, score, and matched text snippets.
    """
    try:
        if not query or not query.strip():
            return {"success": False, "error": "Query cannot be empty."}

        target_dir_str = directory if directory else str(DEFAULT_RESUME_DIR)
        safe_dir = validate_safe_path(target_dir_str, must_exist=True)

        query_terms = [t.lower() for t in query.split() if len(t) > 1]
        matches = []

        for ext in ALLOWED_EXTENSIONS:
            for file_path in safe_dir.rglob(f"*{ext}"):
                if not file_path.is_file():
                    continue

                try:
                    text = extract_text_safe(file_path)
                    text_lower = text.lower()

                    # Count keyword hits
                    term_hits = {term: text_lower.count(term) for term in query_terms}
                    total_hits = sum(term_hits.values())

                    if total_hits > 0:
                        # Extract a relevant preview snippet
                        first_pos = -1
                        for term in query_terms:
                            pos = text_lower.find(term)
                            if pos != -1 and (first_pos == -1 or pos < first_pos):
                                first_pos = pos

                        snippet_start = max(0, first_pos - 100) if first_pos != -1 else 0
                        snippet_end = min(len(text), snippet_start + 300)
                        snippet = text[snippet_start:snippet_end].replace("\n", " ").strip()

                        matches.append({
                            "filename": file_path.name,
                            "category": file_path.parent.name,
                            "path": str(file_path),
                            "match_count": total_hits,
                            "term_hits": term_hits,
                            "snippet": f"...{snippet}..." if snippet_start > 0 else f"{snippet}..."
                        })
                except Exception:
                    continue

        # Sort matches by match count descending
        matches.sort(key=lambda x: x["match_count"], reverse=True)
        trimmed_matches = matches[:max_results]

        return {
            "success": True,
            "query": query,
            "total_matches": len(matches),
            "returned_matches": len(trimmed_matches),
            "results": trimmed_matches
        }
    except Exception as exc:
        return {"success": False, "error": f"Search failed: {str(exc)}"}


@mcp_server.tool()
def extract_resume_metadata(file_path: str) -> Dict[str, Any]:
    """
    MCP Tool: extract_resume_metadata
    Extracts structured candidate profile data (name, skills, experience, education, contact info)
    from a specific resume file.

    Args:
        file_path: Path to the target resume file.

    Returns:
        Dict containing structured candidate profile metadata.
    """
    try:
        safe_path = validate_safe_path(file_path, must_exist=True)
        text = extract_text_safe(safe_path)
        meta = metadata_extractor.extract_metadata(text, filename=safe_path.name)

        return {
            "success": True,
            "filename": safe_path.name,
            "path": str(safe_path),
            "metadata": meta
        }
    except Exception as exc:
        return {"success": False, "error": f"Metadata extraction failed: {str(exc)}"}


@mcp_server.tool()
def watch_directory(
    action: str = "status",
    directory: Optional[str] = None,
    recursive: bool = True,
    auto_ingest: bool = False
) -> Dict[str, Any]:
    """
    MCP Tool: watch_directory
    Monitors a resume folder for newly added or modified resume files (.pdf, .docx, .txt).

    Actions:
      - 'start': Starts monitoring the target directory with background watchdog.Observer.
      - 'stop': Cleanly halts directory monitoring.
      - 'status': Returns active state, watched path, total events count, and recent events.
      - 'poll': Returns and drains newly detected file events since last poll.

    Args:
        action: Watcher action to execute ('start', 'stop', 'status', 'poll').
        directory: Target directory to monitor (must be inside allowed sandboxes).
        recursive: Whether to monitor subdirectories recursively (default True).
        auto_ingest: Whether to automatically extract text and metadata upon file creation.

    Returns:
        Dict with status, message, and event details.
    """
    action = action.lower().strip()
    if action == "start":
        target_dir = directory if directory else str(DEFAULT_RESUME_DIR)
        try:
            safe_dir = validate_safe_path(target_dir, must_exist=True)
            if not safe_dir.is_dir():
                return {"success": False, "error": f"Target '{target_dir}' is not a directory."}
            res = watcher_manager.start(safe_dir, recursive=recursive, auto_ingest=auto_ingest)
            return {"success": True, **res}
        except PermissionError as pe:
            return {"success": False, "error": f"Permission Denied: {pe}"}
        except Exception as exc:
            return {"success": False, "error": f"Failed to start watcher: {str(exc)}"}
    elif action == "stop":
        res = watcher_manager.stop()
        return {"success": True, **res}
    elif action == "status":
        res = watcher_manager.get_status()
        return {"success": True, "watcher_status": res}
    elif action == "poll":
        res = watcher_manager.poll_new_events()
        return {"success": True, **res}
    else:
        return {
            "success": False,
            "error": f"Invalid action '{action}'. Supported actions: ['start', 'stop', 'status', 'poll']"
        }


@mcp_server.tool()
def batch_process(
    directory: Optional[str] = None,
    file_paths: Optional[List[str]] = None,
    max_files: Optional[int] = None
) -> Dict[str, Any]:
    """
    MCP Tool: batch_process
    Performs high-throughput batch extraction and metadata indexing across multiple resumes.
    Provides structured progress tracking, per-file error isolation, and summary reporting.

    Args:
        directory: Optional directory of resumes to batch process (default RESUME_DIRECTORY).
        file_paths: Optional explicit list of resume paths to process.
        max_files: Optional cap on the number of files to process.

    Returns:
        Dict with batch_summary (total, successful, failed, duration) and detailed per-file results.
    """
    start_time = time.time()
    files_to_process: List[Path] = []

    try:
        if file_paths:
            for fp in file_paths:
                try:
                    safe_p = validate_safe_path(fp, must_exist=True)
                    if safe_p.suffix.lower() in ALLOWED_EXTENSIONS and safe_p.is_file():
                        files_to_process.append(safe_p)
                except Exception:
                    pass
        else:
            target_dir_str = directory if directory else str(DEFAULT_RESUME_DIR)
            safe_dir = validate_safe_path(target_dir_str, must_exist=True)
            for ext in ALLOWED_EXTENSIONS:
                for p in safe_dir.rglob(f"*{ext}"):
                    if p.is_file():
                        files_to_process.append(p)

        if max_files and max_files > 0:
            files_to_process = files_to_process[:max_files]

        total_files = len(files_to_process)
        if total_files == 0:
            return {
                "success": True,
                "message": "No matching resume documents found for batch processing.",
                "total_files": 0,
                "processed": 0,
                "failed": 0,
                "duration_seconds": round(time.time() - start_time, 3),
                "results": []
            }

        results = []
        successful_count = 0
        failed_count = 0
        all_skills_set = set()
        total_characters = 0

        for idx, file_path in enumerate(files_to_process, start=1):
            try:
                text = extract_text_safe(file_path)
                char_len = len(text)
                total_characters += char_len

                meta = metadata_extractor.extract_metadata(text, filename=file_path.name)
                skills = meta.get("skills", [])
                all_skills_set.update(skills)

                category = file_path.parent.name if file_path.parent != PROJECT_ROOT else "Uncategorized"

                results.append({
                    "index": idx,
                    "filename": file_path.name,
                    "category": category,
                    "path": str(file_path),
                    "character_count": char_len,
                    "candidate_name": meta.get("candidate_name", "Unknown"),
                    "skills_count": len(skills),
                    "skills_preview": skills[:5],
                    "status": "success",
                    "error": None
                })
                successful_count += 1
            except Exception as exc:
                failed_count += 1
                results.append({
                    "index": idx,
                    "filename": file_path.name,
                    "category": file_path.parent.name,
                    "path": str(file_path),
                    "status": "error",
                    "error": str(exc)
                })

        duration = round(time.time() - start_time, 3)

        return {
            "success": True,
            "batch_summary": {
                "total_files": total_files,
                "successful": successful_count,
                "failed": failed_count,
                "duration_seconds": duration,
                "avg_seconds_per_file": round(duration / max(total_files, 1), 4),
                "total_characters_extracted": total_characters,
                "unique_skills_detected": len(all_skills_set),
            },
            "results": results
        }
    except PermissionError as pe:
        return {"success": False, "error": f"Permission Denied: {pe}"}
    except Exception as exc:
        return {"success": False, "error": f"Batch processing failed: {str(exc)}"}


# -----------------------------------------------------------------------------
# MCP Resources
# -----------------------------------------------------------------------------

@mcp_server.resource("resume://catalog")
def get_resume_catalog() -> str:
    """
    MCP Resource: resume://catalog
    Returns a JSON catalog list of all discoverable resume resources.
    """
    res = list_resumes()
    return json.dumps(res, indent=2)


@mcp_server.resource("resume://{category}/{filename}")
def get_resume_content(category: str, filename: str) -> str:
    """
    MCP Resource: resume://{category}/{filename}
    Provides direct read access to a specific resume's text content via standard URI.

    Example URI:
        resume://ENGINEERING/10554234.pdf
    """
    # Locate the file across allowed directories
    target_file = None
    for allowed_dir in ALLOWED_DIRECTORIES:
        candidate_p = allowed_dir / category / filename
        if candidate_p.exists():
            target_file = candidate_p
            break
        # Also check without category subfolder
        candidate_flat = allowed_dir / filename
        if candidate_flat.exists():
            target_file = candidate_flat
            break

    if target_file is None:
        raise FileNotFoundError(f"Resume resource not found: category='{category}', filename='{filename}'")

    safe_path = validate_safe_path(str(target_file), must_exist=True)
    text = extract_text_safe(safe_path)
    return text


# -----------------------------------------------------------------------------
# Server Entrypoint
# -----------------------------------------------------------------------------

def run_server():
    """
    Runs the MCP Filesystem Server using stdio transport (JSON-RPC 2.0).
    """
    print(f"Starting Resume Filesystem MCP Server [{SDK_VERSION}]...", file=sys.stderr)
    print(f"Primary Resume Directory: {DEFAULT_RESUME_DIR}", file=sys.stderr)
    print(f"Allowed Sandboxes: {[str(d) for d in ALLOWED_DIRECTORIES]}", file=sys.stderr)
    
    # Run the server with stdio transport (default)
    mcp_server.run()


if __name__ == "__main__":
    run_server()
